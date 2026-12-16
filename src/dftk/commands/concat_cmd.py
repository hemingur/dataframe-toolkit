"""
dftk.commands.concat_cmd — dftk concat subcommand.

Concatenate two or more input files (TSV or parquet) row-wise into a single
DataFrame.  Column alignment follows pandas outer-join semantics: columns
present in some but not all files are filled with NaN (or --fill value).

Examples
--------
    dftk concat a.tsv b.tsv c.tsv
    dftk dataset penguins -o penguins.tsv
    dftk concat penguins.tsv penguins.tsv --sourcecol source
    dftk dataset penguins -o penguins.parquet
    dftk concat penguins.parquet penguins.parquet -o
    dftk dataset penguins -o | dftk eval -f "x=1" -o | dftk concat - penguins.tsv
    ls results/*.tsv | dftk concat --filelist -
"""

import argparse
import copy
import io as _io
import logging
import os
import sys

import pandas as pd

from dftk.commands.base import BaseCommand
from dftk.common.io import _is_pipe_path, _read_pipe_parquet, check_cols, io

_STDIN = ("-", "...")


def _filelist_table(source: str, data: bytes) -> pd.DataFrame:
    if source.endswith(".parquet"):
        return io.read(argparse.Namespace(DATAFILE=source))
    pipe_path = os.fsdecode(data.strip())
    if _is_pipe_path(pipe_path):  # from "dftk CMD -o"
        return _read_pipe_parquet(pipe_path)
    if not data.strip():
        raise ValueError(f"--filelist {source}: no files listed")
    # Every value as text, so that files called 001 or NA keep their names
    return pd.read_csv(
        _io.BytesIO(data),
        sep="\t",
        dtype=str,
        keep_default_na=False,
        encoding="utf-8-sig",
    )


def _read_filelist(source: str, filecol: str | None) -> list[str]:
    """The paths listed in *source* ("-": stdin).

    Without *filecol* every line is a path; with it the list is a table with
    a header (TSV or parquet) and the paths are in that column.
    """
    if source == "-":
        data = sys.stdin.buffer.read()
    elif source.endswith(".parquet"):
        data = b""
    else:
        with open(source, "rb") as fh:
            data = fh.read()

    if filecol is None:
        if source.endswith(".parquet"):
            raise ValueError("a parquet --filelist needs --filecol")
        lines = data.decode("utf-8-sig").splitlines()
        paths = [line.strip() for line in lines if line.strip()]
    else:
        table = _filelist_table(source, data)
        check_cols(table, [filecol], "--filecol")
        column = table[filecol]
        paths = [str(p).strip() for p in column if pd.notna(p) and str(p).strip()]
        if len(paths) < len(column):
            logging.warning(
                f"concat: {len(column) - len(paths)} rows of {source!r} have no "
                f"path in column {filecol!r}"
            )
    if not paths:
        raise ValueError(f"--filelist {source}: no files listed")

    missing = [p for p in paths if p not in _STDIN and not os.path.exists(p)]
    if missing:
        more = f" (and {len(missing) - 1} more)" if len(missing) > 1 else ""
        hint = ""
        if filecol is None and missing[0] == paths[0]:
            hint = (
                ".  If the first line is a header, name the column that holds "
                "the paths with --filecol"
            )
        raise ValueError(
            f"--filelist {source}: no such file: {missing[0]!r}{more}{hint}"
        )
    return paths


class ConcatCommand(BaseCommand):
    @property
    def name(self) -> str:
        return "concat"

    @property
    def help(self) -> str:
        return "Concatenate multiple input files row-wise"

    def add_arguments(self, parser: argparse.ArgumentParser) -> None:
        parser.formatter_class = argparse.RawDescriptionHelpFormatter
        parser.epilog = """\
COLUMN ALIGNMENT
----------------
  Columns present in all files are aligned by name.
  Columns missing from some files are filled with NaN (or --fill value).
  --fill applies only to those missing columns: a cell that is empty within
  a file stays empty.
  Use --select to enforce a fixed output column set.

LIST OF FILES
-------------
  --filelist reads the file names from a file (- for stdin) instead of the
  command line, so a long list needs no xargs (which may split it into
  several runs).  Without --filecol the list has no header: one path per
  line.  With --filecol COL it is a table with a header and the paths are in
  column COL.  Relative paths start from the current directory, blank lines
  are skipped, and a file that doesn't exist is an error.  Files also given
  on the command line come first.

EMPTY FILES
-----------
  A file with nothing in it is skipped with a warning.  A file with a header
  but no rows adds its columns and no rows.

EXAMPLES
--------
  dftk concat a.tsv b.tsv
  dftk dataset penguins -o penguins.tsv
  dftk concat penguins.tsv penguins.tsv --sourcecol source
  dftk dataset penguins -o penguins.parquet
  dftk concat penguins.parquet penguins.parquet -o result.parquet
  dftk dataset penguins -o | dftk eval -f "x=1" -o | dftk concat - penguins.tsv

File names from a list, without and with a header:

  ls penguins.tsv penguins.parquet | dftk concat --filelist -
  dftk append -c path=penguins.tsv -c batch=A -o samples.tsv
  dftk concat --filelist samples.tsv --filecol path --sourcecol path

Mismatched columns are outer-joined and filled (NaN by default, or --fill):

  dftk dataset iris -o iris.tsv
  dftk concat iris.tsv penguins.tsv --fill 0
"""
        g = parser.add_argument_group("concat options")
        g.add_argument(
            "DATAFILES",
            nargs="*",
            metavar="FILE",
            help=(
                "Input files to concatenate (TSV or .parquet).  "
                "Use - for stdin (TSV, or a parquet path from -o).  "
                "At most one stdin source is allowed."
            ),
        )
        g.add_argument(
            "--filelist",
            default=None,
            metavar="FILE",
            help=(
                "Read the names of the input files from FILE (- for stdin), "
                "one per line, or from a column with --filecol."
            ),
        )
        g.add_argument(
            "--filecol",
            default=None,
            metavar="COL",
            help="The --filelist has a header; the paths are in column COL.",
        )
        g.add_argument(
            "--sourcecol",
            default=None,
            metavar="COL",
            help="Add a column with this name containing the source filename.",
        )
        g.add_argument(
            "--fill",
            default=None,
            metavar="VALUE",
            help=(
                "Fill value for columns absent in some files "
                "(default: NaN).  Use 0 or '' for numeric/string defaults.  "
                "Cells that are empty within a file stay empty."
            ),
        )

        r = parser.add_argument_group("data input")
        r.add_argument(
            "--backend",
            help="Backend for reading data (default: pandas)",
            choices=["pandas", "duckdb"],
            default="pandas",
        )
        r.add_argument(
            "--noheader",
            help="Input files have no header row; columns are named V1, V2, …",
            action="store_true",
        )
        r.add_argument(
            "--delimiter",
            help="Column delimiter for TSV inputs (default: tab)",
            default=None,
        )
        r.add_argument(
            "--readasobject",
            help=(
                "Read named columns as object dtype.  "
                "Omit column names to apply to all columns."
            ),
            nargs="*",
            default=None,
            metavar="COL",
        )
        r.add_argument(
            "--prequery",
            help="Pandas query expression after reading each file.  Repeatable.",
            default=[],
            action="append",
            metavar="EXPR",
        )

        io.parser_output(parser)

    def execute(self, args: argparse.Namespace) -> None:
        if args.filecol is not None and args.filelist is None:
            raise ValueError("--filecol needs --filelist")
        paths = list(args.DATAFILES)
        if args.filelist is not None:
            if args.filelist == "-" and any(p in _STDIN for p in paths):
                raise ValueError("stdin can't be both --filelist and an input file")
            paths += _read_filelist(args.filelist, args.filecol)
        if not paths:
            raise ValueError("concat: no input files; name them or use --filelist")

        stdin_used = args.filelist == "-"
        dfs: list[pd.DataFrame] = []

        for path in paths:
            if path in _STDIN:
                if stdin_used:
                    raise ValueError(
                        "stdin (-/...) can only appear once in a concat file list"
                    )
                stdin_used = True

            # Build a per-file args with DATAFILE set to this path.
            file_args = copy.copy(args)
            file_args.DATAFILE = path

            try:
                df = io.read(file_args)
            except pd.errors.EmptyDataError:
                logging.warning(f"concat: skipping empty file {path!r}")
                continue

            if args.sourcecol:
                df[args.sourcecol] = path

            dfs.append(df)

        if not dfs:
            raise ValueError("concat: no data read from any input file")

        columns = list(dict.fromkeys(c for df in dfs for c in df.columns))

        if args.fill is not None:
            fill: int | float | str
            try:
                fill = int(args.fill)
            except ValueError:
                try:
                    fill = float(args.fill)
                except ValueError:
                    fill = args.fill
            # Add each file's missing columns before stacking, so --fill
            # touches only those, not cells that were already empty in a file.
            dfs = [
                df.assign(**{c: fill for c in columns if c not in df.columns})[columns]
                for df in dfs
            ]

        # A table without rows has no values to tell its column types, so it
        # must not decide them: it would turn the integers of the others into
        # floats.  It still adds its columns.
        result = pd.concat([df for df in dfs if len(df)] or dfs, ignore_index=True)
        if len(result.columns) < len(columns):
            result = result.reindex(columns=columns)
        elif list(result.columns) != columns:
            result = result[columns]

        io.printdf(result, args)
