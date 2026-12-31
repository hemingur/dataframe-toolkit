"""
dftk.common.io — core I/O module for the dftk toolkit.

Ported from df/src/df/dfio.py with the following changes:

  • -o/--output replaces --ofstream, with three modes:
      absent           → TSV written to stdout
      -o               → temp parquet in DFTK_TMPDIR, path printed to stdout
                         (auto-deleted by the next reader in the pipeline)
      -o FILE.parquet  → named parquet written to FILE, path printed to stdout
                         (NOT auto-deleted — reusable later in the same pipeline)
      -o FILE          → TSV written to FILE, nothing on stdout
      -o FILE.json / .jsonl / .md / .tex
                       → JSON, JSON Lines, Markdown or LaTeX table written to
                         FILE (common/docformats.py); --format sends the same
                         formats to stdout

  • Parquet pipes: when stdin (no DATAFILE, or -) or a pipe given as
    DATAFILE (<(...)) holds just the path of an existing .parquet file, that
    file is read; anything else is read as TSV. Temp files (inside
    DFTK_TMPDIR) are deleted after reading; named files are left intact so
    they can be referenced again downstream. The older ``...`` DATAFILE
    marker still works and requires a parquet path.

  • Removed --sqlout.  --latex became -o FILE.tex / --format tex.
  • Removed --experimental (unused).
  • parser_printdf kept as an alias for parser_output for compatibility.
"""

import argparse
import csv
import fnmatch
import gzip
import io as _io
import logging
import os
import re
import shutil
import sys
import tempfile

import numpy as np
import pandas as pd

from dftk.common import docformats

try:
    import duckdb
except ImportError:
    duckdb = None

logging.basicConfig(
    format="%(asctime)s %(module)s %(levelname)s at line %(lineno)d: %(message)s",
    level=logging.INFO,
)
logging.getLogger("matplotlib.font_manager").setLevel(logging.WARNING)

# ---------------------------------------------------------------------------
# Parquet-pipe temp directory
# ---------------------------------------------------------------------------

# --cast TYPE names → dtypes
_CAST_TYPES: dict[str, object] = {
    "object": object,
    "int64": "int64",
    "Int64": "Int64",
    "float64": "float64",
    "bool": "bool",
    "datetime64": "datetime64[ns]",
    "category": "category",
    "str": "string",
    "string": "string",
}


def _query(df: pd.DataFrame, query: str, option: str) -> pd.DataFrame:
    """df.query for --prequery / --postquery; a bad expression is an input
    error (pandas raises UndefinedVariableError, SyntaxError, ...)."""
    try:
        return df.query(query)
    except Exception as exc:
        raise ValueError(f"{option} {query!r}: {exc}") from None


def _round(df: pd.DataFrame, item: str) -> pd.DataFrame:
    """Apply one --round COL:N (a glob rounds the numeric columns it matches)
    or --round N (every float column).  A malformed item, a literal column that
    matches nothing or isn't numeric is an input error."""
    col, sep, n = item.rpartition(":")
    try:
        ndigits = int(n)
    except ValueError:
        raise ValueError(f"--round expects COL:N or N, got {item!r}") from None
    if not sep:
        columns = [c for c in df.columns if pd.api.types.is_float_dtype(df[c])]
    elif not col:
        raise ValueError(f"--round expects COL:N or N, got {item!r}")
    elif frozenset("*?[") & set(col):
        columns = [
            c
            for c in fnmatch.filter(df.columns, col)
            if pd.api.types.is_numeric_dtype(df[c])
            and not pd.api.types.is_bool_dtype(df[c])
        ]
    elif col not in df.columns:
        raise ValueError(
            f"--round {item!r}: no column {col!r} (available: {list(df.columns)})"
        )
    elif not pd.api.types.is_numeric_dtype(df[col]):
        raise ValueError(f"--round {item!r}: {col} is not numeric ({df[col].dtype})")
    else:
        columns = [col]
    for c in columns:
        df[c] = df[c].round(ndigits)
    return df


def _cast(df: pd.DataFrame, item: str) -> pd.DataFrame:
    """Apply one --cast COL:TYPE.  An unknown type, a literal column name that
    matches nothing or a failed conversion is an input error."""
    col, sep, coltype = item.rpartition(":")
    if not sep or not col or not coltype:
        raise ValueError(f"--cast expects COL:TYPE, got {item!r}")
    # Case-sensitive: "int" is int64, "Int" is the nullable Int64
    matches = [t for t in _CAST_TYPES if fnmatch.fnmatchcase(t, f"{coltype}*")]
    if not matches:
        raise ValueError(
            f"--cast {item!r}: unknown type {coltype!r} "
            f"(choose from {', '.join(_CAST_TYPES)})"
        )
    dtype = _CAST_TYPES[matches[0]]
    columns = fnmatch.filter(df.columns, col)
    if dtype in ("int64", "Int64"):
        for c in columns:
            if pd.api.types.is_float_dtype(df[c]):
                values = df[c].dropna()
                broken = values[values % 1 != 0]
                if len(broken):
                    raise ValueError(
                        f"--cast {c}:{coltype}: {c} has non-whole numbers "
                        f"(e.g. {broken.iloc[0]}); use --round {c}:0 first"
                    )
    if not columns and not (frozenset("*?[") & set(col)):
        raise ValueError(
            f"--cast {item!r}: no column {col!r} (available: {list(df.columns)})"
        )
    for c in columns:
        if dtype == "bool":
            df[c] = _to_bool(df[c], f"--cast {c}:{coltype}")
            continue
        try:
            df[c] = df[c].astype(dtype)
        except Exception as exc:
            try:  # e.g. "1.0" text to int: via float
                as_float = df[c].astype(float)
            except Exception:
                raise ValueError(f"--cast {c}:{coltype}: {exc}") from None
            if dtype in ("int64", "Int64"):
                values = as_float.dropna()
                broken = values[values % 1 != 0]
                if len(broken):
                    raise ValueError(
                        f"--cast {c}:{coltype}: {c} has non-whole numbers "
                        f"(e.g. {df[c][broken.index[0]]}); round them first: "
                        f"--cast {c}:float -o | dftk print --round {c}:0 "
                        f"--cast {c}:int"
                    ) from None
            try:
                df[c] = as_float.astype(dtype)
            except Exception:
                raise ValueError(f"--cast {c}:{coltype}: {exc}") from None
    return df


_TRUE_WORDS = frozenset({"true", "t", "yes", "y", "1", "1.0"})
_FALSE_WORDS = frozenset({"false", "f", "no", "n", "0", "0.0"})


def _to_bool(s: pd.Series, option: str) -> pd.Series:
    """--cast COL:bool.  Numbers: non-zero is True; text: true/false, yes/no,
    1/0.  A missing value or other text is an input error (pandas would make
    both True)."""
    if s.isna().any():
        raise ValueError(
            f"{option}: the column has missing values, which bool can't hold; "
            "fill them first (--na_rep COL:0) or drop them (--postquery 'COL.notna()')"
        )
    if pd.api.types.is_bool_dtype(s) or pd.api.types.is_numeric_dtype(s):
        return s.astype(bool)
    words = s.astype(str).str.strip().str.lower()
    unknown = words[~words.isin(_TRUE_WORDS | _FALSE_WORDS)]
    if len(unknown):
        raise ValueError(
            f"{option}: {s[unknown.index[0]]!r} is not true/false, yes/no or 1/0"
        )
    return words.isin(_TRUE_WORDS)


DFTK_TMPDIR: str = os.environ.get(
    "DFTK_TMPDIR",
    os.path.join(tempfile.gettempdir(), "dftk"),
)


def _is_pipe_path(path: str) -> bool:
    """Return True if *path* looks like a parquet pipe path arriving on stdin.

    Any existing .parquet file qualifies — both temp files in DFTK_TMPDIR
    and named files written by a previous ``-o FILE.parquet`` invocation.
    Only temp files (those inside DFTK_TMPDIR) are auto-deleted after reading.
    """
    return path.endswith(".parquet") and os.path.isfile(path)


def _is_temp_pipe_path(path: str) -> bool:
    """Return True if *path* is a dftk-created temp parquet that should be deleted."""
    return (
        path.endswith(".parquet")
        and os.path.isfile(path)
        and os.path.abspath(os.path.dirname(path)) == os.path.abspath(DFTK_TMPDIR)
    )


# Longest first line of stdin checked for a parquet path; a longer line is data
_MAX_PATH_LINE = 4096


def _warn_noheader_parquet(args: argparse.Namespace) -> None:
    if getattr(args, "noheader", False):
        logging.warning(
            "--noheader has no effect on parquet input; parquet always has column names"
        )


def _parquet_columns(path: str, columns) -> list[str] | None:
    """The columns to load from the parquet file *path*; None for all.

    *columns* is a list of names, or a function that gets the file's column
    names and returns the ones to load (or None for all).  Names the file
    doesn't have are dropped, so the command's own "column not found"
    error stays the same.
    """
    if columns is None:
        return None
    import pyarrow.parquet as pq

    names = pq.read_schema(path).names
    want = columns(names) if callable(columns) else columns
    if want is None:
        return None
    present = set(names)
    keep = [c for c in dict.fromkeys(want) if c in present]
    logging.debug("Reading %d of %d parquet columns: %s", len(keep), len(names), keep)
    return keep


def option_columns(args: argparse.Namespace, *more: str | None):
    """columns= for io.read: the columns some option of *args* names.

    Every string among the option values (and in lists of them) that is a
    column of the file, plus *more*.  A value that only happens to match a
    column name (a title, say) just loads one column more.
    """

    def strings(value):
        if isinstance(value, str):
            yield value
        elif isinstance(value, (list, tuple)):
            for item in value:
                yield from strings(item)

    said = {s for v in vars(args).values() for s in strings(v)}
    said.update(m for m in more if m is not None)
    return lambda names: [n for n in names if n in said]


def decode_bytes_columns(df: pd.DataFrame, cols=None) -> pd.DataFrame:
    """Turn columns of bytes (parquet BINARY, DuckDB BLOB) into text, in place.

    *cols*: the columns to look at; None for every object column whose
    first value is bytes.  A column that isn't valid UTF-8 is left as bytes
    with a warning (it would print as b'...').
    """
    if cols is None:
        cols = [
            c for c in df.columns
            if df[c].dtype == object
            and isinstance(df[c].dropna().iloc[0] if df[c].notna().any() else None,
                           (bytes, bytearray, memoryview))
        ]  # fmt: skip
    for col in cols:
        try:
            df[col] = df[col].map(
                lambda v: (
                    bytes(v).decode("utf-8")
                    if isinstance(v, (bytes, bytearray, memoryview))
                    else v
                )
            )
        except UnicodeDecodeError as exc:
            logging.warning(
                "Column %r holds bytes that aren't UTF-8 text (e.g. %r); left "
                "as bytes, which print as b'...'.  Write the column as text "
                "(a string type) where the file is made.",
                col,
                exc.object[max(exc.start - 10, 0) : exc.end + 10],
            )
    return df


def _read_parquet(path: str, columns=None) -> pd.DataFrame:
    """Read the parquet file *path* (the *columns* of it, see
    _parquet_columns), with its metadata in attrs and BINARY columns as text."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    df = pd.read_parquet(path, columns=_parquet_columns(path, columns))
    schema = pq.read_schema(path)
    binary = [
        f.name for f in schema
        if f.name in df.columns
        and (pa.types.is_binary(f.type) or pa.types.is_large_binary(f.type)
             or pa.types.is_binary_view(f.type))
    ]  # fmt: skip
    decode_bytes_columns(df, binary)
    df.attrs["_parquet_meta"] = _read_parquet_meta(path)
    return df


def _read_pipe_parquet(path: str, columns=None) -> pd.DataFrame:
    """Read the parquet file *path* named on stdin; delete it if it's dftk's temp."""
    df = _read_parquet(path, columns)
    if _is_temp_pipe_path(path):
        try:
            os.unlink(path)
        except OSError as exc:
            logging.warning(f"Could not remove pipe file {path!r}: {exc}")
    return df


def _read_parquet_meta(path: str) -> dict[str, str]:
    """Return custom (non-pandas) metadata from a parquet file's schema."""
    import pyarrow.parquet as pq

    schema = pq.read_schema(path)
    raw = schema.metadata or {}
    return {k.decode(): v.decode() for k, v in raw.items() if k != b"pandas"}


def _write_parquet(
    df: pd.DataFrame, path: str, meta: dict[str, str] | None = None
) -> None:
    """Write *df* to *path* as parquet, embedding custom *meta* annotations.

    Any metadata already carried in ``df.attrs["_parquet_meta"]`` is merged
    with *meta* (explicit *meta* values take precedence).
    """
    import pyarrow as pa
    import pyarrow.parquet as pq

    table = pa.Table.from_pandas(df, preserve_index=False)
    # Start from whatever the pandas→arrow conversion embedded
    existing: dict[bytes, bytes] = dict(table.schema.metadata or {})
    # Merge attrs-carried provenance then explicit --meta overrides
    carried: dict[str, str] = df.attrs.get("_parquet_meta", {})
    merged = {
        **existing,
        **{k.encode(): v.encode() for k, v in carried.items()},
        **{k.encode(): v.encode() for k, v in (meta or {}).items()},
    }
    table = table.replace_schema_metadata(merged)
    pq.write_table(table, path)


def _write_pipe_parquet(df: pd.DataFrame) -> str:
    """Write *df* to a temp parquet file in DFTK_TMPDIR and return the path."""
    os.makedirs(DFTK_TMPDIR, exist_ok=True)
    fd, path = tempfile.mkstemp(suffix=".parquet", dir=DFTK_TMPDIR)
    os.close(fd)
    _write_parquet(df, path)
    return path


def _warn_digits_exponent(df: pd.DataFrame, digits: int) -> None:
    """Warn if ``--digits`` would print whole numbers in exponent form.

    An integer column with empty cells is read as float, and ``%.Ng`` then
    writes e.g. 248956422 as 2.49e+08.  The output is left as it is; the
    warning suggests --cast COL:Int64 or --round instead.
    """
    import shlex

    cols: list[str] = []
    example = None
    for c in df.columns:
        if not pd.api.types.is_float_dtype(df[c]):
            continue
        s = df[c].dropna()
        s = s[np.isfinite(s)]
        hit = s[(s == s.round()) & (s.abs() >= 10**digits)]
        if len(hit):
            cols.append(str(c))
            if example is None:
                example = hit.iloc[0]
    if not cols:
        return

    shown = cols[:3]
    names = ", ".join(repr(c) for c in shown)
    if len(cols) > len(shown):
        names += f" and {len(cols) - len(shown)} more"
    casts = " ".join(shlex.quote(f"{c}:Int64") for c in shown)
    if len(cols) > len(shown):
        casts += " ..."
    logging.warning(
        f"--digits {digits} writes whole numbers in column(s) {names} in "
        f"exponent form (e.g. {int(example)} -> {example:.{digits}g}).\n"
        f"  If these columns hold integers:  --cast {casts}\n"
        f"  To round without exponent form: --round {digits} (decimal places) "
        f"instead of --digits {digits}"
    )


def _unique_column_names(names: list) -> list:
    """Name empty and duplicate headers as pandas' default reader does.

    The pyarrow reader keeps ``""`` and repeated names as they are, which
    breaks commands that look columns up by name.  An empty header becomes
    ``Unnamed: N`` (0-based position) and a repeat ``name.1``, ``name.2``, …
    """
    names = [f"Unnamed: {i}" if n == "" else n for i, n in enumerate(names)]
    if len(set(names)) == len(names):
        return names
    taken = set(names)  # a new name must not clash with any header, later ones too
    out: list = []
    for n in names:
        new, k = n, 0
        while new in out or (new != n and new in taken):
            k += 1
            new = f"{n}.{k}"
        out.append(new)
    return out


def _write_tsv(df: pd.DataFrame, dest, **to_csv_kwargs) -> None:
    """``df.to_csv(dest, ...)``, also for one column with empty cells.

    With quoting off, Python's csv module refuses to write a row that is a
    single empty field ("single empty field record must be quoted").  For a
    one-column table the row is written with a constant second column, which
    is then cut off, leaving an empty line: TSV for one missing value.
    """
    try:
        _write_tsv_unchecked(df, dest, **to_csv_kwargs)
    except csv.Error as exc:
        raise _tab_or_newline_error(df) or exc from None


def _tab_or_newline_error(df: pd.DataFrame) -> ValueError | None:
    """The input error for a text value TSV can't hold, if there is one."""
    for col in df.columns:
        s = df[col]
        if not (pd.api.types.is_object_dtype(s) or pd.api.types.is_string_dtype(s)):
            continue
        bad = s[s.astype(str).str.contains("[\t\n\r]", regex=True, na=False)]
        if len(bad):
            return ValueError(
                f"column {col!r} has a value with a tab or line break "
                f"({bad.iloc[0]!r}), which TSV can't hold; write parquet or "
                "JSON (-o FILE.parquet, --format jsonl) or replace them first"
            )
    return None


def _write_tsv_unchecked(df: pd.DataFrame, dest, **to_csv_kwargs) -> None:
    if len(df.columns) != 1:
        df.to_csv(dest, **to_csv_kwargs)
        return
    pad = "_pad" if df.columns[0] != "_pad" else "_pad2"
    text = df.assign(**{pad: "x"}).to_csv(None, lineterminator="\n", **to_csv_kwargs)
    # Values cannot contain a tab (unescaped, the csv module refuses them), so
    # the last tab on each line is the one before the padding column
    text = "".join(line.rsplit("\t", 1)[0] + "\n" for line in text.splitlines())
    if isinstance(dest, str):
        with open(dest, "w", encoding="utf-8", newline="") as fh:
            fh.write(text)
    else:
        dest.write(text)


# ---------------------------------------------------------------------------
# Utility helpers
# ---------------------------------------------------------------------------


def check_cols(
    df: pd.DataFrame,
    cols: list[str] | None,
    context: str = "",
) -> None:
    """Raise *ValueError* if any column in *cols* is absent from *df*.

    Parameters
    ----------
    df      : DataFrame to validate against.
    cols    : Column names to check.  None or empty → no-op.
    context : Short label shown in the error, e.g. ``"-c/--cols"``.
    """
    if not cols:
        return
    missing = [c for c in cols if c not in df.columns]
    if missing:
        label = f" ({context})" if context else ""
        available = list(df.columns)
        raise ValueError(
            f"Column(s) not found{label}: {missing}.  Available columns: {available}"
        )


def globnames(names: list[str], columns: list[str]) -> list[list[str]]:
    """Shell-style wildcard match of *names* against *columns*."""
    result = []
    for name in names:
        result.append(fnmatch.filter(columns, name))
    return list(dict.fromkeys(result))


# ---------------------------------------------------------------------------
# I/O class
# ---------------------------------------------------------------------------


def _arrow_csv_as_text(
    source, sep: str, noheader: bool, textcols: list[str], skip_blank: bool
) -> pd.DataFrame:
    """Read delimited text with pyarrow, the columns *textcols* (all: []) as text.

    pandas' pyarrow engine guesses every column's type first and applies
    dtype=object afterwards, so 001 came back as 1 (pandas < 3.1), and
    another integer column with an empty cell failed the cast.  Telling
    pyarrow the types up front avoids both; every other column is read just
    as pd.read_csv(engine="pyarrow") reads it.
    """
    import pyarrow as pa
    import pyarrow.csv as pacsv
    from pandas._libs.parsers import STR_NA_VALUES

    if isinstance(source, _io.BytesIO):
        source.seek(0)
    with pacsv.open_csv(
        source,
        read_options=pacsv.ReadOptions(autogenerate_column_names=noheader),
        parse_options=pacsv.ParseOptions(delimiter=sep),
    ) as reader:
        found = reader.schema.names
    if isinstance(source, _io.BytesIO):
        source.seek(0)
    if noheader:
        names = [f"V{i + 1}" for i in range(len(found))]
    else:
        names = _unique_column_names(found)
    text = names if not textcols else [c for c in names if c in set(textcols)]
    table = pacsv.read_csv(
        source,
        read_options=pacsv.ReadOptions(
            column_names=names, skip_rows=0 if noheader else 1
        ),
        parse_options=pacsv.ParseOptions(delimiter=sep, ignore_empty_lines=skip_blank),
        convert_options=pacsv.ConvertOptions(
            column_types={c: pa.string() for c in text},
            null_values=sorted(STR_NA_VALUES),
            strings_can_be_null=True,
        ),
    )
    df = table.to_pandas()
    for c, typ in zip(names, table.schema.types, strict=True):
        if pa.types.is_null(typ):  # a column with no values, as pandas reads it
            df[c] = df[c].astype("float64")
    for c in text:
        df[c] = df[c].astype(object)
    return df


def _empty_input() -> Exception:
    # Raised here because the error for empty input differs between the
    # backends, and between pandas versions
    return pd.errors.EmptyDataError("No columns to parse from file")


def _is_blank_file(path: str) -> bool:
    """True for a text file (or .gz) with nothing in it but line breaks."""
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rb") as fh:
        while chunk := fh.read(65536):
            if chunk.strip(b"\r\n"):
                return False
    return True


_GLOB_CHARS = frozenset("*?[")
_POSITIONAL_RANGE = re.compile(r"(-?\d+):(-?\d+)")


def _select_columns(df: pd.DataFrame, select: list[str]) -> list:
    """Columns ``--select`` keeps, in order (each column once).

    A literal name that is not a column is an error; a glob pattern may match
    nothing as long as something else matches.  A single ``FIRST:LAST``
    argument (1-based, both ends included) selects by position, unless a
    column has that exact name; LAST past the end is cut to the last column.
    """
    available = f"(available: {list(df.columns)})"
    if not select:
        raise ValueError(f"--select needs at least one column {available}")
    ncol = len(df.columns)
    if len(select) == 1 and select[0] not in df.columns:
        m = _POSITIONAL_RANGE.fullmatch(select[0])
        if m:
            first, last = int(m.group(1)), int(m.group(2))
            if first < 1 or last < first or first > ncol:
                raise ValueError(
                    f"--select {select[0]}: no columns in positions {first} to "
                    f"{last} (positions start at 1; the table has {ncol} "
                    f"columns: {', '.join(map(str, df.columns))})"
                )
            return list(df.columns[first - 1 : last])
    selcols: list = []
    missing: list[str] = []
    for item in select:
        if item == "+":
            continue
        matched = [c for c in df.columns if fnmatch.fnmatchcase(str(c), item)]
        if not matched and not (_GLOB_CHARS & set(item)):
            missing.append(item)
        selcols += [c for c in matched if c not in selcols]
    if missing:
        noun = "column" if len(missing) == 1 else "columns"
        names = ", ".join(repr(m) for m in missing)
        raise ValueError(f"--select: no {noun} {names} {available}")
    if select[-1] == "+":
        selcols += [c for c in df.columns if c not in selcols]
    if not selcols:
        raise ValueError(f"--select {' '.join(select)}: no column matches {available}")
    return selcols


class io:
    """Namespace for parser factories and read/write helpers."""

    # ------------------------------------------------------------------ #
    # Input                                                                #
    # ------------------------------------------------------------------ #

    @staticmethod
    def parser_read(
        parser: argparse.ArgumentParser | None = None,
    ) -> argparse.ArgumentParser:
        if parser is None:
            parser = argparse.ArgumentParser(description="Read data into a dataframe")

        g = parser.add_argument_group("data input")
        g.add_argument(
            "DATAFILE",
            help=(
                "Input file (tab-separated, or .parquet).  "
                "Omit or use - to read stdin: TSV, or the parquet path "
                "printed by a previous -o command."
            ),
            nargs="?",
            default=None,
        )
        g.add_argument(
            "--backend",
            help="Backend for reading data (default: pandas)",
            choices=["pandas", "duckdb"],
            default="pandas",
        )
        g.add_argument(
            "--noheader",
            help=(
                "Input has no header row; columns are named V1, V2, … "
                "(rename with --move V1:NAME).  Output still gets a header "
                "unless --removeheader."
            ),
            action="store_true",
        )
        g.add_argument(
            "--delimiter",
            help="Column delimiter (default: tab)",
            default=None,
        )
        g.add_argument(
            "--readasobject",
            help=(
                "Read named columns as object dtype.  "
                "Omit column names to apply to all columns."
            ),
            nargs="*",
            default=None,
            metavar="COL",
        )
        g.add_argument(
            "--prequery",
            help=(
                "Pandas query expression applied immediately after reading.  "
                "Repeatable."
            ),
            default=[],
            action="append",
            metavar="EXPR",
        )
        return parser

    @staticmethod
    def read(args: argparse.Namespace, columns=None) -> pd.DataFrame:
        """Read a dataframe from the source described in *args*.

        *columns*, for parquet input only: the columns to load, as a list or
        as a function of the file's column names (see option_columns).  The
        rest are never read.  Ignored with --prequery, whose expressions
        can use any column, and for text input, which is read whole anyway.
        """

        filename: str | None = getattr(args, "DATAFILE", None)
        backend: str = getattr(args, "backend", "pandas")
        sep: str = getattr(args, "delimiter", None) or "\t"
        noheader: bool = getattr(args, "noheader", False)
        header: int | None = None if noheader else 0
        readasobject = getattr(args, "readasobject", None)
        prequery: list[str] = getattr(args, "prequery", [])
        if prequery:
            columns = None

        dtype = object if readasobject is not None else None

        # -- helpers -------------------------------------------------------

        def _name_columns(df: pd.DataFrame) -> pd.DataFrame:
            if noheader:
                df.columns = [f"V{i + 1}" for i in range(len(df.columns))]
            else:
                df.columns = _unique_column_names(list(df.columns))
            return df

        def _pandas_csv(source, **extra) -> pd.DataFrame:
            if dtype is not None:
                skip_blank = extra.get("skip_blank_lines", True)
                return _arrow_csv_as_text(
                    source, sep, noheader, readasobject, skip_blank
                )
            return pd.read_csv(
                source, sep=sep, header=header, engine="pyarrow", **extra
            )

        def _with_blank_lines(df: pd.DataFrame, reread) -> pd.DataFrame:
            # In a one-column file an empty line is a missing value, not a
            # line to skip (dftk writes such files; DuckDB reads them this way)
            if len(df.columns) != 1:
                return df
            full = reread()
            return full if list(full.columns) == list(df.columns) else df

        def _csv_from_bytes(data: bytes) -> pd.DataFrame:
            if not data.strip(b"\r\n"):
                raise _empty_input()
            df = _pandas_csv(_io.BytesIO(data))
            df = _with_blank_lines(
                df, lambda: _pandas_csv(_io.BytesIO(data), skip_blank_lines=False)
            )
            return _name_columns(df)

        def _csv_with_duckdb(path: str) -> pd.DataFrame:
            # DuckDB keeps integer columns with blanks as Int64 (pandas: float64).
            # comment="" stops it guessing "#" as a comment character: after one
            # whole-line "#" comment it cuts every line at "#", headers included
            if _is_blank_file(path):  # DuckDB fails on it or makes up a column
                raise _empty_input()
            try:
                df = duckdb.read_csv(
                    path, sep=sep, header=not noheader, comment=""
                ).df()
            except Exception as exc:
                logging.error(f"DuckDB failed to read {path!r}: {exc}")
                raise
            return _name_columns(df)

        def _spooled_csv_with_duckdb(head: bytes, stream) -> pd.DataFrame:
            # DuckDB reads its input twice (type sniffing, then data), so a
            # stream must be copied to a temp file first
            os.makedirs(DFTK_TMPDIR, exist_ok=True)
            fd, path = tempfile.mkstemp(suffix=".tsv", dir=DFTK_TMPDIR)
            try:
                with os.fdopen(fd, "wb") as fh:
                    fh.write(head)
                    shutil.copyfileobj(stream, fh)
                return _csv_with_duckdb(path)
            finally:
                os.unlink(path)

        def _from_stream(stream) -> pd.DataFrame:
            # stdin or a pipe: the path printed by "dftk CMD -o", or TSV.
            # A pipe can't be rewound, so the first line is kept and read
            # again as the start of the TSV. Binary reads only: the text
            # layer (sys.stdin.readline) reads ahead and would lose rows.
            first = stream.readline(_MAX_PATH_LINE)
            path = os.fsdecode(first.strip())
            if _is_pipe_path(path):
                rest = stream.read()
                if not rest.strip():
                    _warn_noheader_parquet(args)
                    return _read_pipe_parquet(path, columns)
                stream = _io.BytesIO(rest)
            if backend == "duckdb" and duckdb is not None:
                return _spooled_csv_with_duckdb(first, stream)
            return _csv_from_bytes(first + stream.read())

        def _csv_from_file(path: str) -> pd.DataFrame:
            if _is_blank_file(path):
                raise _empty_input()
            df = _pandas_csv(path)
            df = _with_blank_lines(
                df, lambda: _pandas_csv(path, skip_blank_lines=False)
            )
            return _name_columns(df)

        # -- read ----------------------------------------------------------

        if filename == "...":
            # Parquet-pipe marker: stdin must hold a parquet path. Kept for
            # old scripts; stdin is now detected without it.
            pipe_path = sys.stdin.readline().rstrip("\r\n")
            if not _is_pipe_path(pipe_path):
                raise ValueError(
                    f"'...' expects a .parquet path on stdin, got {pipe_path!r}"
                )
            _warn_noheader_parquet(args)
            df = _read_pipe_parquet(pipe_path, columns)

        elif filename is not None and filename != "-":
            # Named file
            if os.path.isdir(filename):
                raise ValueError(
                    f"{filename!r} is a directory, not a data file. If you "
                    "typed ..., your shell turned it into a path (zsh with "
                    "Oh My Zsh does): use - or leave the file out to read "
                    "stdin."
                )
            if filename.endswith(".parquet"):
                _warn_noheader_parquet(args)
                df = _read_parquet(filename, columns)
            elif os.path.exists(filename) and not os.path.isfile(filename):
                # A pipe, e.g. <(grep -v '^#' file) or <(dftk CMD -o): it can
                # be read only once, and may hold a parquet path
                with open(filename, "rb") as fh:
                    df = _from_stream(fh)
            elif backend == "duckdb" and duckdb is not None:
                df = _csv_with_duckdb(filename)
            else:
                df = _csv_from_file(filename)

        else:
            # stdin: TSV, or the parquet path printed by "dftk CMD -o"
            df = _from_stream(sys.stdin.buffer)

        # -- prequery ------------------------------------------------------

        for query in prequery:
            df = _query(df, query, "--prequery")

        return df

    # ------------------------------------------------------------------ #
    # Output                                                               #
    # ------------------------------------------------------------------ #

    @staticmethod
    def parser_output(
        parser: argparse.ArgumentParser | None = None,
    ) -> argparse.ArgumentParser:
        """Add output options to *parser*.

        The key option is ``-o / --output`` with three modes:

        * absent        → TSV to stdout
        * ``-o``        → write temp parquet, print path to stdout  (pipe mode)
        * ``-o FILE``   → write to FILE (.parquet if extension matches, else TSV)
        """
        if parser is None:
            parser = argparse.ArgumentParser()

        g = parser.add_argument_group("data output")

        g.add_argument(
            "-o",
            "--output",
            nargs="?",
            const="",  # -o with no argument → pipe mode (empty string sentinel)
            default=None,  # absent → TSV to stdout
            metavar="FILE",
            help=(
                "Output destination.  "
                "Omit for TSV on stdout.  "
                "Use -o alone to write a temp parquet to DFTK_TMPDIR and print its "
                "path to stdout (auto-deleted by the next reader).  "
                "Use -o FILE.parquet to write a named parquet and print its path to "
                "stdout (not auto-deleted — reusable later in the same pipeline).  "
                "Use -o FILE (no .parquet) to write TSV to FILE with no stdout output; "
                "FILE.json, .jsonl, .md or .tex writes JSON, JSON Lines, a "
                "Markdown table or a LaTeX tabular instead."
            ),
        )
        g.add_argument(
            "--format",
            choices=docformats.FORMATS,
            default=None,
            help=(
                "Output format for stdout or -o FILE, instead of the format "
                "the file extension gives: tsv, json (array of records), "
                "jsonl (one record per line), md (Markdown table), tex "
                "(bare booktabs tabular: \\usepackage{booktabs} and [T1]{fontenc}, "
                "then \\input the file).  Not with parquet output."
            ),
        )
        g.add_argument(
            "--digits",
            help="Significant floating-point digits in TSV, JSON, Markdown and "
            "LaTeX output",
            type=int,
            default=None,
        )
        g.add_argument(
            "--drop",
            help="Columns to drop before output.  Glob patterns supported.",
            nargs="*",
            default=None,
            metavar="COL",
        )
        g.add_argument(
            "--move",
            help="Rename columns (OLD:NEW).  Applied before --select.",
            nargs="*",
            default=None,
            metavar="OLD:NEW",
        )
        g.add_argument(
            "--select",
            help=(
                "Select and reorder output columns.  Glob patterns supported.  "
                "Append + to include all remaining columns after the listed ones.  "
                "A single FIRST:LAST argument selects a positional range (1-based).  "
                "A name that is not a column is an error; a glob may match nothing."
            ),
            nargs="*",
            default=None,
            metavar="COL",
        )
        g.add_argument(
            "--cast",
            help=(
                "Cast column to dtype (COL:TYPE).  TYPE is one of object, int64, "
                "Int64, float64, bool, datetime64, category, str (a prefix is "
                "enough, e.g. int, Int, cat).  Int64 is an integer column that "
                "allows empty cells; str is text (written to parquet as a "
                "string column; empty cells stay empty).  Casts apply in "
                "order, so --cast c:Int64 c:str turns 1.0 into 1.  Glob "
                "patterns supported; a type that doesn't fit is an error."
            ),
            nargs="*",
            default=None,
            metavar="COL:TYPE",
        )
        g.add_argument(
            "--round",
            help=(
                "Round columns to N decimal places (COL:N; a glob rounds "
                "the numeric columns it matches).  A bare integer N rounds all "
                "float columns.  Done before --cast, so --round x:0 --cast "
                "x:int gives the nearest integer (halves go to the even "
                "number: 2.5 to 2, 3.5 to 4)."
            ),
            nargs="*",
            default=None,
            metavar="COL:N",
        )
        g.add_argument(
            "--removeheader",
            help="Leave out the header row in TSV output (parquet always "
            "keeps column names).",
            action="store_true",
        )
        g.add_argument(
            "--deduplicate",
            help="Remove duplicate rows, optionally limited to named columns.",
            nargs="*",
            default=None,
            metavar="COL",
        )
        g.add_argument(
            "--postquery",
            help="Pandas query expression applied after processing.  Repeatable.",
            default=[],
            action="append",
            metavar="EXPR",
        )
        g.add_argument(
            "--meta",
            help=(
                "Embed provenance metadata in parquet output (KEY=VALUE).  "
                "Repeatable.  Ignored for TSV output."
            ),
            default=[],
            action="append",
            metavar="KEY=VALUE",
        )
        g.add_argument(
            "--errortag",
            help="Tag included in error log messages (useful when pipelining).",
            default="-",
        )

        sort_group = g.add_mutually_exclusive_group()
        sort_group.add_argument(
            "--sortasc",
            help="Sort ascending by the named columns; without names, by "
            "every column, left to right.",
            nargs="*",
            default=None,
            metavar="COL",
        )
        sort_group.add_argument(
            "--sortdesc",
            help="Sort descending by the named columns; without names, by "
            "every column, left to right.",
            nargs="*",
            default=None,
            metavar="COL",
        )
        sort_group.add_argument(
            "--sort",
            help="Sort by multiple columns with mixed directions (COL:a or COL:d).",
            nargs="*",
            default=None,
            metavar="COL:DIR",
        )

        na_group = g.add_mutually_exclusive_group()
        na_group.add_argument(
            "--na_rep",
            help=(
                "Replace NA values in output.  "
                "A single value applies globally; COL:VAL targets a specific column."
            ),
            nargs="*",
            default=None,
            metavar="VAL",
        )
        na_group.add_argument(
            "--dropna",
            help=(
                "Drop rows containing any NA value from the output: only "
                "the columns written count (after --drop / --select).  "
                "Applied after the command has run, so it does not change "
                "what the command sees (use --prequery for that).  For one column: "
                "--postquery 'COL.notna()'; for 2 or missing: --postquery "
                "'b == 2 or b.isna()' (b == 2 alone drops the missing rows)."
            ),
            action="store_true",
        )

        return parser

    # Alias so existing code that calls io.parser_printdf() keeps working.
    parser_printdf = parser_output

    @staticmethod
    def printdf(df: pd.DataFrame, args: argparse.Namespace) -> None:
        """Apply output transformations from *args* and write *df*."""

        # ---------------------------------------------------------------- #
        # Pre-output transformations (order matches original dfio.py)       #
        # ---------------------------------------------------------------- #

        # Rename columns
        for item in getattr(args, "move", None) or []:
            try:
                old, new = item.split(":")
            except ValueError:
                logging.warning(f"--move: failed to rename from {item!r}")
                continue
            if new != old and new in df.columns and old in df.columns:
                raise ValueError(
                    f"--move {item}: there is already a column {new!r}; "
                    f"rename that one first (--move {new}:{new}_old {item}) or pick "
                    "another name"
                )
            try:
                df = df.rename(columns={old: new})
                docformats.rename_json_columns(df, {old: new})
            except Exception:
                logging.warning(f"--move: failed to rename from {item!r}")

        # Fill NA
        na_rep = getattr(args, "na_rep", None)
        if na_rep is not None:
            if len(na_rep) == 1 and ":" not in na_rep[0]:
                try:
                    val = np.float64(na_rep[0])
                except Exception:
                    val = na_rep[0]
                df = df.fillna(value=val)
            else:
                na_dict: dict = {}
                for item in na_rep:
                    col, raw = item.split(":")
                    try:
                        raw = np.float64(raw)
                    except Exception:
                        pass
                    na_dict[col] = raw
                df = df.fillna(value=na_dict)

        # Post-query filter
        for query in getattr(args, "postquery", []):
            df = _query(df, query, "--postquery")

        # Round decimal places; before --cast, so --round x:0 --cast x:int
        # gives the nearest integer
        for item in getattr(args, "round", None) or []:
            df = _round(df, item)

        # Cast columns
        for item in getattr(args, "cast", None) or []:
            df = _cast(df, item)

        # Sort; --sortasc or --sortdesc without names sorts by every column,
        # left to right
        sortcols: list[str] = []
        sortdirs: list[bool] = []
        for option, ascending in (("sortasc", True), ("sortdesc", False)):
            names = getattr(args, option, None)
            if names is not None:
                names = names or list(df.columns)
                sortcols += names
                sortdirs += [ascending] * len(names)
        for item in getattr(args, "sort", None) or []:
            col, sep, direction = item.rpartition(":")
            if not sep or direction.lower() not in ("a", "d"):
                raise ValueError(f"--sort expects COL:a or COL:d, got {item!r}")
            sortcols.append(col)
            sortdirs.append(direction.lower() == "a")
        if sortcols:
            missing = [c for c in sortcols if c not in df.columns]
            if missing:
                hint = ""
                if any(os.path.exists(c) for c in missing):
                    hint = (
                        "  A file name was read as a column: put the file "
                        "before --sortasc/--sortdesc, or end the list with --"
                    )
                raise ValueError(
                    f"--sort: column(s) not found: {missing}.  Available "
                    f"columns: {list(df.columns)}.{hint}"
                )
            try:
                df = df.sort_values(by=sortcols, ascending=sortdirs)
            except TypeError as exc:  # e.g. numbers and text in one column
                raise ValueError(f"--sort failed on {sortcols}: {exc}") from exc

        # Drop columns
        for pattern in getattr(args, "drop", None) or []:
            for col in fnmatch.filter(df.columns, pattern):
                try:
                    df = df.drop(columns=[col])
                except KeyError:
                    pass

        # Select / reorder columns.
        # IMPORTANT: this block intentionally runs against the *output* DataFrame
        # that was passed to printdf (i.e. after the command has generated any new
        # columns such as "mean" from stat or "y" from eval).  Never call
        # check_cols() on --select / --move arguments against the
        # *input* DataFrame inside a command, because those columns may not exist
        # there yet.
        select = getattr(args, "select", None)
        if select is not None:
            df = df[_select_columns(df, select)].reset_index(drop=True)

        # Drop rows with a gap: after --drop / --select, so only the columns
        # written out count
        if getattr(args, "dropna", False):
            df = df.dropna(axis=0, how="any").reset_index(drop=True)

        # Deduplicate
        dedup = getattr(args, "deduplicate", None)
        if dedup is not None:
            df = df.drop_duplicates(subset=dedup if dedup else None)

        # ---------------------------------------------------------------- #
        # Output routing                                                    #
        # ---------------------------------------------------------------- #

        output: str | None = getattr(args, "output", None)
        digits: int | None = getattr(args, "digits", None)
        float_format = f"%.{digits}g" if digits is not None else None

        # Parse --meta KEY=VALUE pairs
        meta: dict[str, str] = {}
        for item in getattr(args, "meta", []):
            try:
                k, v = item.split("=", 1)
                meta[k.strip()] = v.strip()
            except ValueError:
                logging.warning(f"--meta: expected KEY=VALUE, got {item!r}")

        # Header: written unless --removeheader (--noheader is about the input)
        header = not getattr(args, "removeheader", False)
        to_parquet = output == "" or str(output).endswith(".parquet")
        if not header and to_parquet:
            logging.warning(
                "--removeheader has no effect on parquet output (-o); parquet "
                "always keeps column names"
            )

        fmt: str | None = getattr(args, "format", None)
        if fmt is not None and to_parquet:
            raise ValueError(
                f"--format {fmt} can't be combined with parquet output (-o, "
                "-o FILE.parquet): give -o FILE or leave -o out"
            )
        if fmt is None and output:
            fmt = docformats.EXTENSIONS.get(os.path.splitext(output)[1].lower())

        if output == "":
            # Pipe mode — write temp parquet, print path
            os.makedirs(DFTK_TMPDIR, exist_ok=True)
            fd, path = tempfile.mkstemp(suffix=".parquet", dir=DFTK_TMPDIR)
            os.close(fd)
            _write_parquet(df, path, meta=meta or None)
            print(path)

        elif output is not None and output.endswith(".parquet"):
            # Named parquet — write file and print path so the pipe continues.
            # The file is NOT auto-deleted by downstream readers (only DFTK_TMPDIR
            # temp files are deleted), so it can be referenced later in a pipeline.
            _write_parquet(df, output, meta=meta or None)
            print(output)

        elif fmt in ("json", "jsonl"):
            dest = output if output is not None else sys.stdout
            docformats.write_json(df, dest, lines=fmt == "jsonl", digits=digits)

        elif fmt in ("md", "tex"):
            dest = output if output is not None else sys.stdout
            write = docformats.write_markdown if fmt == "md" else docformats.write_latex
            write(df, dest, float_format=float_format, header=header)

        else:
            # TSV — stdout or named file
            if digits is not None:
                _warn_digits_exponent(df, digits)
            dest = output if output is not None else sys.stdout
            _write_tsv(
                docformats.nested_as_text(df),
                dest,
                sep="\t",
                index=False,
                float_format=float_format,
                header=header,
                quoting=csv.QUOTE_NONE,
                doublequote=False,
            )
