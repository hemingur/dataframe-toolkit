"""
The plots read only the parquet columns they use (issue #39).  Each test
writes a parquet file with columns the plot doesn't need and checks the
columns pd.read_parquet was asked for.
"""

import argparse

import matplotlib

matplotlib.use("Agg")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402

from dftk.commands.bar_cmd import BarCommand  # noqa: E402
from dftk.commands.box_cmd import BoxCommand  # noqa: E402
from dftk.commands.chi_cmd import ChiCommand  # noqa: E402
from dftk.commands.forest_cmd import ForestCommand  # noqa: E402
from dftk.commands.hist_cmd import HistCommand  # noqa: E402
from dftk.commands.line_cmd import LineCommand  # noqa: E402
from dftk.commands.locus_cmd import LocusCommand  # noqa: E402
from dftk.commands.manhattan_cmd import ManhattanCommand  # noqa: E402
from dftk.commands.phewas_cmd import PhewasCommand  # noqa: E402
from dftk.commands.qq_cmd import QqCommand  # noqa: E402
from dftk.commands.scat_cmd import ScatCommand  # noqa: E402


@pytest.fixture
def parquet_reads(monkeypatch):
    calls = []
    orig = pd.read_parquet

    def _spy(path, *a, columns=None, **kw):
        calls.append(columns)
        return orig(path, *a, columns=columns, **kw)

    monkeypatch.setattr(pd, "read_parquet", _spy)
    return calls


@pytest.fixture
def table(tmp_path):
    rng = np.random.default_rng(0)
    n = 60
    df = pd.DataFrame(
        {
            "CHR": np.repeat(["1", "2", "3"], n // 3),
            "BP": np.tile(np.arange(1, n // 3 + 1) * 1000, 3),
            "P": rng.uniform(size=n),
            "CHISQ": rng.chisquare(1, size=n),
            "k": 1,
            "a": rng.normal(size=n),
            "b": rng.normal(size=n),
            "c": rng.normal(size=n),
            "study": np.tile(["s1", "s2"], n // 2),
            "unused": "x",
            "unused2": 0.0,
            "lo": -10.0,
            "hi": 10.0,
        }
    )
    path = tmp_path / "t.parquet"
    df.to_parquet(path)
    return str(path)


def _run(command, path, tmp_path, *argv):
    parser = argparse.ArgumentParser()
    command.add_arguments(parser)
    args = parser.parse_args([path, *argv, "-f", str(tmp_path / "out.png")])
    command.execute(args)


@pytest.mark.parametrize(
    "command, argv, expected",
    [
        (ScatCommand(), ["-x", "a", "-y", "b", "--colorcol", "c"], {"a", "b", "c"}),
        (
            ScatCommand(),
            ["-x", "a", "-y", "b", "--xerr", "k", "--yerr", "hi", "--fit", "-w", "k"],
            {"a", "b", "k", "hi"},
        ),
        (LineCommand(), ["-x", "a", "-y", "b", "-g", "study"], {"a", "b", "study"}),
        # --yci names two columns in one string (lost before 0.22.1)
        (
            LineCommand(),
            ["-x", "a", "-y", "b", "--yci", "lo, hi"],
            {"a", "b", "lo", "hi"},
        ),
        (HistCommand(), ["-x", "a", "--subgraphcol", "study"], {"a", "study"}),
        (ChiCommand(), ["-x", "a", "-y", "b"], {"a", "b"}),
        (BoxCommand(), ["-x", "study", "-y", "a", "-g", "CHR"], {"study", "a", "CHR"}),
        (
            BarCommand(),
            ["-x", "BP", "-y", "a", "-g", "CHR", "--yci", "lo,hi"],
            {"BP", "a", "CHR", "lo", "hi"},
        ),
        (ManhattanCommand(), [], {"CHR", "BP", "P"}),
        (
            ManhattanCommand(),
            ["--chi2col", "CHISQ", "--chi2df", "k", "--miami", "study"],
            {"CHR", "BP", "CHISQ", "k", "study"},
        ),
        (ManhattanCommand(), ["--labelcol", "unused"], {"CHR", "BP", "P", "unused"}),
        (QqCommand(), [], {"P"}),
        (QqCommand(), ["--mlogpcol", "a", "-g", "study"], {"a", "study"}),
        (
            PhewasCommand(),
            ["-c", "study", "-l", "CHR", "--betacol", "a"],
            {"P", "study", "CHR", "a"},
        ),
        # --ci names two columns in one string
        (
            ForestCommand(),
            ["-y", "study", "-x", "a", "--ci", "lo,hi", "--textcol", "k"],
            {"study", "a", "lo", "hi", "k"},
        ),
        (
            ForestCommand(),
            ["-y", "study", "-x", "a", "--se", "k", "-g", "CHR", "--section", "BP"],
            {"study", "a", "k", "CHR", "BP"},
        ),
    ],
)
def test_only_used_columns_read(
    command, argv, expected, table, tmp_path, parquet_reads
):
    if "--mlogpcol" in argv:  # needs -log10(p) >= 0
        pd.read_parquet(table).assign(a=lambda d: d["a"].abs()).to_parquet(table)
        parquet_reads.clear()
    _run(command, table, tmp_path, *argv)
    (cols,) = parquet_reads
    assert set(cols) == expected


def test_prequery_reads_everything(table, tmp_path, parquet_reads):
    _run(ScatCommand(), table, tmp_path, "-x", "a", "-y", "b", "--prequery", "c > 0")
    assert parquet_reads == [None]


def test_unresolved_gwas_columns_read_everything(table, tmp_path, parquet_reads):
    """Without a position column the read is whole, and the error names them all."""
    df = pd.read_parquet(table).drop(columns="BP")
    df.to_parquet(table)
    parquet_reads.clear()
    with pytest.raises(ValueError, match="'unused'"):
        _run(ManhattanCommand(), table, tmp_path)
    assert parquet_reads == [None]


def test_missing_named_column_error_unchanged(table, tmp_path):
    with pytest.raises(ValueError, match="nosuch"):
        _run(ScatCommand(), table, tmp_path, "-x", "a", "-y", "nosuch")


@pytest.mark.parametrize(
    "argv, expected",
    [
        ([], {"CHR", "BP", "P", "rsid"}),  # ID column found by alias
        (["--ldcol", "c", "--idcol", "study"], {"CHR", "BP", "P", "c", "study"}),
    ],
)
def test_locus_reads_only_used_columns(argv, expected, table, tmp_path, parquet_reads):
    df = pd.read_parquet(table).query("CHR == '1'").assign(rsid="rs")
    df.to_parquet(table)
    parquet_reads.clear()
    _run(LocusCommand(), table, tmp_path, *argv)
    (cols,) = parquet_reads
    assert set(cols) == expected
