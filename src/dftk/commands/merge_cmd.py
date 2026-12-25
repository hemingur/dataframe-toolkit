"""
dftk.commands.merge_cmd — dftk merge subcommand.

Port of dfmerg.py, adapted for the BaseCommand pattern and the dftk
common.io module.

Key features
------------
* Inner, left, right, outer, and cross joins (pandas merge under the hood).
* Common-key merge (-k) or mapped-key merge (-lo / -ro).
* Duplicate column names automatically receive a ``_r`` suffix on the right
  side (or ``_l`` on the left when --only right is active).
* --only left/right  performs an outer join and returns only rows that appear
  exclusively on the specified side (anti-join).
* --select [:left:]  expands to all left-file columns, suppressing the ``_r``
  suffix on any duplicates.
* --select [:right:]  expands to all right-file columns, suppressing ``_l``.
* Both input files can be TSV or Parquet (.parquet extension auto-detected).
  Either side can come from stdin (TSV or a parquet path from -o).
* Integer columns that a left, right or outer join leaves gaps in become
  nullable (Int64) instead of float64.
* --validate 1:1 / 1:m / m:1 stops with an error naming the repeated keys;
  without it, keys repeated on both sides (rows multiplied) give a warning.
"""

import argparse
import logging
import sys
import uuid

import pandas as pd

from dftk.commands.base import BaseCommand
from dftk.common import docformats
from dftk.common.io import check_cols, io

logger = logging.getLogger(__name__)

# DATAFILE values that mean stdin ("..." is the old parquet-pipe marker)
_STDIN = (None, "-", "...")


# --validate values: which sides must have each key only once (left, right)
_VALIDATE = {
    "1:1": (True, True),
    "1:m": (True, False),
    "m:1": (False, True),
    "m:m": (False, False),
}
_VALIDATE_ALIASES = {
    "one_to_one": "1:1",
    "one_to_many": "1:m",
    "many_to_one": "m:1",
    "many_to_many": "m:m",
}
_EXAMPLES = 5  # repeated keys named in a message


# ---------------------------------------------------------------------------
# Core helpers
# ---------------------------------------------------------------------------


def _key_counts(df: pd.DataFrame, cols: list[str], names: list[str]) -> pd.Series:
    """Rows per key value; empty keys count too, as pandas matches them."""
    counts = df.groupby(cols, dropna=False, sort=False).size()
    counts.index.names = names
    return counts


def _key_text(key, names: list[str]) -> str:
    values = key if isinstance(key, tuple) else (key,)
    return ", ".join(
        f"{n}={'' if pd.isna(v) else v}" for n, v in zip(names, values, strict=True)
    )


def _values(n: int) -> str:
    return "1 key value repeats" if n == 1 else f"{n} key values repeat"


def _examples(texts: list[str], total: int) -> str:
    """The first few of *total* examples (only those are formatted)."""
    more = f"; and {total - len(texts)} more" if total > len(texts) else ""
    return "; ".join(texts) + more


def _check_keys(
    df_left: pd.DataFrame,
    df_right: pd.DataFrame,
    left_cols: list[str],
    right_cols: list[str],
    args: argparse.Namespace,
) -> None:
    """--validate: stop on keys repeated where they must be unique.  Without
    it, warn about keys repeated on both sides, whose rows are multiplied."""
    validate = getattr(args, "validate", None)
    if validate == "m:m":
        return
    names = list(left_cols)
    left = _key_counts(df_left, left_cols, names)
    right = _key_counts(df_right, right_cols, names)

    if validate is not None:
        need_left, need_right = _VALIDATE[validate]
        problems = []
        for need, counts, side in (
            (need_left, left, "left"),
            (need_right, right, "right"),
        ):
            repeated = counts[counts > 1]
            if need and len(repeated):
                texts = [
                    f"{_key_text(k, names)}: {n} rows"
                    for k, n in repeated.iloc[:_EXAMPLES].items()
                ]
                shown = _examples(texts, len(repeated))
                problems.append(
                    f"{_values(len(repeated))} in the {side} file ({shown})"
                )
        if problems:
            where = "each file" if validate == "1:1" else "that file"
            raise ValueError(
                f"--validate {validate}: {'; '.join(problems)}, but {validate} "
                f"needs each key once in {where}."
            )
        return

    if getattr(args, "only", None) is not None:  # an anti-join keeps no matches
        return
    both = left[left > 1].index.intersection(right[right > 1].index)
    if len(both):
        lc, rc = left.loc[both], right.loc[both]
        rows = int((lc * rc).sum())
        texts = [
            f"{_key_text(k, names)}: {lc[k]} x {rc[k]} rows" for k in both[:_EXAMPLES]
        ]
        shown = _examples(texts, len(both))
        logger.warning(
            f"merge: {_values(len(both))} in both files, so their rows "
            f"are multiplied ({rows} output rows from them: {shown}).  "
            "Add --validate 1:1, 1:m or m:1 to make this an error, or "
            "--validate m:m if it is what you want."
        )


def _set_suffixes(args: argparse.Namespace) -> None:
    """Configure merge suffix and indicator settings on *args*."""
    args.suffixes = ("", "_r")
    args.indicator = False

    if args.type == "cross":
        args.only = None  # cross join does not support --only

    if args.only is not None:
        args.type = "outer"
        args.indicator = True
        args.filtertag = f"{args.only}_only"
        if args.only == "right":
            args.suffixes = ("_l", "")


def _expand_select(
    left_cols: list[str],
    right_cols: list[str],
    args: argparse.Namespace,
) -> tuple[str, str]:
    """Expand ``[:left:]`` / ``[:right:]`` tokens in ``args.select``.

    Mutates ``args.select`` in-place, replacing the token with the actual
    column names from that side.  Returns the ``(left_suffix, right_suffix)``
    tuple to use for the merge so that the expanded column names never carry
    an unwanted suffix.

    If no token is present, returns ``args.suffixes`` unchanged.
    """
    select: list[str] | None = getattr(args, "select", None)
    if select is None:
        return args.suffixes

    if "[:left:]" in select and "[:right:]" in select:
        raise ValueError("Cannot use both [:left:] and [:right:] in --select")

    try:
        idx = select.index("[:left:]")
        select[idx : idx + 1] = list(left_cols)
        return ("", "_r")
    except ValueError:
        pass

    try:
        idx = select.index("[:right:]")
        select[idx : idx + 1] = list(right_cols)
        return ("_l", "")
    except ValueError:
        pass

    return args.suffixes


def _add_cross_col(
    df_left: pd.DataFrame,
    df_right: pd.DataFrame,
    args: argparse.Namespace,
) -> None:
    """Add a temporary UUID key column to both frames for a cross join."""
    colname = uuid.uuid1().hex
    df_left[colname] = 1
    df_right[colname] = 1
    args.type = "inner"
    args.keys = [colname]
    # Schedule the helper column for removal via io.printdf --drop
    drop = list(getattr(args, "drop", None) or [])
    drop.append(colname)
    args.drop = drop


def _carry_json_columns(
    merged: pd.DataFrame,
    left: pd.DataFrame,
    right: pd.DataFrame,
    suffixes: tuple[str, str],
) -> None:
    """Mark the JSON-text columns of both inputs in *merged* (see docformats)."""
    names = []
    for side, other, suffix in ((left, right, suffixes[0]), (right, left, suffixes[1])):
        for col in docformats.json_columns(side):
            name = col
            if col in other.columns and f"{col}{suffix}" in merged.columns:
                name = f"{col}{suffix}"
            if name in merged.columns and name not in names:
                names.append(name)
    docformats.mark_json_columns(merged, names)


def _gap_sides(args: argparse.Namespace) -> tuple[bool, bool]:
    """Return (left, right): which side's columns can get missing values.

    --only runs an outer join before filtering, so both sides count.
    """
    return args.type in ("right", "outer"), args.type in ("left", "outer")


def _nullable_ints(df: pd.DataFrame, keep: list[str]) -> pd.DataFrame:
    """Return *df* with numpy integer columns (except *keep*) as Int64 etc.

    A plain int64 column cannot hold a missing value, so pandas turns it into
    float64 when a join leaves rows unmatched; the nullable type keeps the
    integers.
    """
    cols = [
        c
        for c in df.columns
        if c not in keep
        and pd.api.types.is_integer_dtype(df[c])
        and not isinstance(df[c].dtype, pd.api.extensions.ExtensionDtype)
    ]
    if not cols:
        return df
    # int32 -> Int32, uint8 -> UInt8, ...
    dtypes = {c: df[c].dtype.name.capitalize().replace("Uint", "UInt") for c in cols}
    return df.astype(dtypes)


def _filter_only(
    df: pd.DataFrame,
    df_left: pd.DataFrame,
    df_right: pd.DataFrame,
    args: argparse.Namespace,
) -> pd.DataFrame:
    """For ``--only`` mode: filter to rows exclusive to one side.

    The pandas ``_merge`` indicator column is removed.  If ``--select`` was
    not provided, the output is restricted to columns from the chosen side.
    """
    if args.only is None:
        return df

    df = df[df["_merge"] == args.filtertag].copy()
    df = df.drop(columns=["_merge"])

    # Default column selection: columns that came from the chosen side
    if getattr(args, "select", None) is None:
        if args.only == "left":
            args.select = [c for c in df_left.columns if c in df.columns]
        else:
            args.select = [c for c in df_right.columns if c in df.columns]

    return df


def _do_merge(
    df_left: pd.DataFrame,
    df_right: pd.DataFrame,
    args: argparse.Namespace,
) -> pd.DataFrame:
    """Perform the merge and return the combined DataFrame."""
    is_cross = args.type == "cross"
    if is_cross:
        if getattr(args, "validate", None) is not None:
            raise ValueError("--validate needs keys; a cross join has none.")
        _add_cross_col(df_left, df_right, args)
    elif args.keys is not None:
        check_cols(df_left, args.keys, "-k (left file)")
        check_cols(df_right, args.keys, "-k (right file)")
        _check_keys(df_left, df_right, args.keys, args.keys, args)
    elif args.left_on is not None or args.right_on is not None:
        check_cols(df_left, args.left_on, "-lo/--left_on")
        check_cols(df_right, args.right_on, "-ro/--right_on")
        if args.left_on is not None and args.right_on is not None:
            if len(args.left_on) != len(args.right_on):
                raise ValueError("-lo and -ro need the same number of columns.")
            _check_keys(df_left, df_right, args.left_on, args.right_on, args)

    suffixes = _expand_select(list(df_left.columns), list(df_right.columns), args)

    # Keep integer columns integers when the join leaves gaps in them.  The
    # -k keys are filled from both sides, so they never get gaps.
    keys = args.keys or []
    left_gaps, right_gaps = _gap_sides(args)
    if left_gaps:
        df_left = _nullable_ints(df_left, keys)
    if right_gaps:
        df_right = _nullable_ints(df_right, keys)

    if args.keys is not None:
        df_merged = pd.merge(
            df_left,
            df_right,
            on=args.keys,
            how=args.type,
            indicator=args.indicator,
            suffixes=suffixes,
        )
    elif args.left_on is not None and args.right_on is not None:
        df_merged = pd.merge(
            df_left,
            df_right,
            left_on=args.left_on,
            right_on=args.right_on,
            how=args.type,
            indicator=args.indicator,
            suffixes=suffixes,
        )
    else:
        raise ValueError(
            "Specify -k/--keys for common columns, "
            "or both -lo and -ro for mapped columns."
        )

    df_merged = _filter_only(df_merged, df_left, df_right, args)

    # Safety: drop _merge indicator if somehow still present
    if "_merge" in df_merged.columns:
        df_merged = df_merged.drop(columns=["_merge"])

    _carry_json_columns(df_merged, df_left, df_right, suffixes)
    return df_merged


# ---------------------------------------------------------------------------
# Command class
# ---------------------------------------------------------------------------

_EPILOG = """\
MERGE MODES
-----------
Common-key merge  (key column has the same name in both files):

  dftk merge left.tsv -r right.tsv -k id
  dftk dataset penguins -o penguins.tsv
  dftk query penguins.tsv --sql \\
    "SELECT species, avg(body_mass_g) AS species_mass FROM data GROUP BY 1" \\
    -o species_mass.tsv
  dftk merge penguins.tsv -r species_mass.tsv -k species
  cat penguins.tsv | dftk merge -r species_mass.tsv -k species -o \\
    | dftk stat -c species_mass

Mapped-key merge  (key columns have different names):

  dftk query species_mass.tsv --sql \\
    "SELECT species AS species_name, species_mass FROM data" -o named.tsv
  dftk merge penguins.tsv -r named.tsv -lo species -ro species_name


JOIN TYPES  (-t / --type)
--------------------------
  inner   (default) Only rows with matching keys in both files.
  left    All left rows; NaN where right has no match.
  right   All right rows; NaN where left has no match.
  outer   All rows from both files; NaN where no match.
  cross   Cartesian product (no keys required or allowed).


ANTI-JOIN  (--only)
--------------------
Return rows that appear exclusively in one file. Here the right file is a
species-filtered subset of the left, so --only left recovers exactly the
excluded species and --only right is empty (every right row has a match):

  dftk query penguins.tsv -q "species == 'Adelie'" -o penguins_adelie.tsv
  dftk merge penguins.tsv -r penguins_adelie.tsv -k species --only left
  dftk merge penguins.tsv -r penguins_adelie.tsv -k species --only right

Internally this runs an outer join and filters rows where the pandas
_merge indicator equals "left_only" or "right_only".


COLUMN SELECTION FROM ONE SIDE  (--select)
------------------------------------------
When both files share column names beyond the key, the right-side copy
receives a ``_r`` suffix by default.  To output only one side's columns
without any suffix pollution, use the special tokens:

  --select [:left:]   All left-file columns (no _r suffix needed).
  --select [:right:]  All right-file columns (no _l suffix needed).

Tokens can be mixed with explicit names:

  --select id score [:left:]

These tokens are expanded before the merge, so the resulting column list
is what you see in the output.  Here the penguins are numbered (func -t
rownum) to give each row a key, and the Adelie rows come back without the
_r copies of their columns:

  dftk func penguins.tsv -t rownum -d n -o penguins_n.tsv
  dftk query penguins_n.tsv -q "species == 'Adelie'" -o adelie_n.tsv
  dftk merge penguins_n.tsv -r adelie_n.tsv -k n --select "[:left:]"


PARQUET INPUT AND SELF-MERGE
-----------------------------
Both files accept .parquet paths; the extension is detected automatically.
Either side can come from stdin, as TSV or as the parquet path printed by
a previous -o:

  stdin on the left:   dftk CMD -o | dftk merge -l - -r right.tsv -k id
  stdin on the right:  dftk CMD -o | dftk merge -l left.tsv -r - -k id
                       (or leave -r out: -l left.tsv -k id)

With stdin on the left (-l -, or no -l and no DATAFILE), -r - joins it with
itself: stdin is read once and the right side is a copy.  Here every pair
of penguins of the same species, which repeats each species on both sides
on purpose (--validate m:m):

  dftk dataset penguins -o | dftk merge -l - -r - -k species --validate m:m

Named-file self-merge (no stdin required):

  dftk merge penguins.tsv -r penguins_adelie.tsv -k species --only left

REPEATED KEYS  (--validate)
---------------------------
A key value that repeats in both files gives every combination of its rows:
2 rows on the left and 3 on the right make 6, and sums or counts done
after the join count them several times.  merge warns when that happens
and names the keys.  --validate says what the join should be, and stops
with an error naming the repeated keys if the data isn't:

  1:1   each key once in each file
  m:1   keys may repeat on the left, once on the right (a lookup table)
  1:m   once on the left, may repeat on the right
  m:m   anything; also silences the warning

(one_to_one, many_to_one, one_to_many and many_to_many work too.)  Rows
with an empty key are checked as well: they match each other.

  dftk dataset penguins -o penguins.tsv
  dftk query penguins.tsv --sql "SELECT DISTINCT species, island FROM data" \\
    -o islands.tsv
  dftk merge penguins.tsv -r islands.tsv -k species --validate m:1
  dftk merge penguins.tsv -r islands.tsv -k species island --validate m:1

The first stops: Adelie lives on three islands, so islands.tsv has Adelie
three times.  The second, keyed on species and island, works.

INTEGER COLUMNS
---------------
A left, right or outer join leaves the other side's columns empty in
unmatched rows.  Integer columns there are made nullable (Int64), so they
stay integers (100, not 100.0); the -k key columns are not changed.  Read
TSV input with --backend duckdb to keep integer columns that already have
empty cells as integers too.
"""


def _validate_value(text: str) -> str:
    value = _VALIDATE_ALIASES.get(text.lower(), text.lower())
    if value not in _VALIDATE:
        raise argparse.ArgumentTypeError(
            f"{text!r}: use 1:1, 1:m, m:1 or m:m (or one_to_one, ...)"
        )
    return value


class MergeCommand(BaseCommand):
    name = "merge"
    help = "Join two dataframes on common or mapped keys."

    def add_arguments(self, parser: argparse.ArgumentParser) -> None:
        parser.formatter_class = argparse.RawDescriptionHelpFormatter
        parser.epilog = _EPILOG

        # Left file via the standard DATAFILE positional (stdin-friendly).
        io.parser_read(parser)
        io.parser_output(parser)

        g = parser.add_argument_group("merge options")
        g.add_argument(
            "-l",
            "--leftfile",
            default=None,
            metavar="FILE",
            help=(
                "Left-hand input file (TSV or .parquet), or - for stdin.  "
                "Overrides the positional DATAFILE argument when provided."
            ),
        )
        g.add_argument(
            "-r",
            "--rightfile",
            default=None,
            metavar="FILE",
            help=(
                "Right-hand input file (TSV or .parquet), or - for stdin "
                "(the default when -l names a file).  When the left side is "
                "also stdin, - joins it with itself (self-merge)."
            ),
        )
        g.add_argument(
            "-k",
            "--keys",
            nargs="+",
            default=None,
            metavar="COL",
            help="Column name(s) shared by both files on which to merge.",
        )
        g.add_argument(
            "-lo",
            "--left_on",
            nargs="+",
            default=None,
            metavar="COL",
            help="Left-file key column(s) when names differ from the right file.",
        )
        g.add_argument(
            "-ro",
            "--right_on",
            nargs="+",
            default=None,
            metavar="COL",
            help="Right-file key column(s) when names differ from the left file.",
        )
        g.add_argument(
            "-t",
            "--type",
            choices=["inner", "left", "right", "outer", "cross"],
            default="inner",
            help="Join type (default: inner).",
        )
        g.add_argument(
            "--validate",
            type=_validate_value,
            default=None,
            metavar="{1:1,1:m,m:1,m:m}",
            help=(
                "Stop with an error unless the keys are unique on the sides "
                "this says (1:1 both, m:1 the right file, 1:m the left); m:m "
                "allows anything and silences the warning about keys "
                "repeated in both files."
            ),
        )
        g.add_argument(
            "--only",
            choices=["left", "right"],
            default=None,
            help=(
                "Return rows exclusive to one side (anti-join).  Implies --type outer."
            ),
        )

    def execute(self, args: argparse.Namespace) -> None:
        # -l overrides the positional DATAFILE when provided
        if args.leftfile is not None:
            args.DATAFILE = args.leftfile
        left_is_stdin = args.DATAFILE in _STDIN
        rightfile = args.rightfile

        # One side may come from stdin; with -l FILE and no -r it's the right
        if rightfile is None:
            if left_is_stdin or sys.stdin.isatty():
                raise ValueError(
                    "Specify -r FILE, or give -l FILE and pipe the right "
                    "side in (-r - with stdin on the left joins it with itself)."
                )
            rightfile = "-"

        try:
            df_left = io.read(args)
        except Exception:
            logger.error("Failed to read left (primary) input file")
            raise

        _set_suffixes(args)

        if left_is_stdin and rightfile in _STDIN:
            # Self-join: stdin is read once, the right side is a copy
            df_right = df_left.copy()
        else:
            args.DATAFILE = rightfile
            try:
                df_right = io.read(args)
            except Exception:
                logger.error(f"Failed to read right file: {rightfile!r}")
                raise

        df_merged = _do_merge(df_left, df_right, args)
        io.printdf(df_merged, args)
