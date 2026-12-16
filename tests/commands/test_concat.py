"""Tests for dftk.commands.concat_cmd."""

import io as _io
import os
import sys

import pandas as pd
import pytest

from dftk.commands.concat_cmd import ConcatCommand
from tests.conftest import make_args


def _make_args(**kwargs):
    defaults = dict(sourcecol=None, fill=None, filelist=None, filecol=None)
    defaults.update(kwargs)
    return make_args(**defaults)


def _run(dataframes: dict, file_list: list[str], **kwargs) -> pd.DataFrame:
    """Run ConcatCommand with a mapping of filename→DataFrame."""
    import dftk.commands.concat_cmd as mod

    original_read = mod.io.read

    def _fake_read(args):
        path = args.DATAFILE
        if path not in dataframes:
            raise FileNotFoundError(path)
        return dataframes[path].copy()

    mod.io.read = _fake_read
    buf = _io.StringIO()
    old_stdout = sys.stdout
    sys.stdout = buf
    try:
        args = _make_args(DATAFILES=file_list, **kwargs)
        ConcatCommand().execute(args)
    finally:
        sys.stdout = old_stdout
        mod.io.read = original_read

    return pd.read_csv(_io.StringIO(buf.getvalue()), sep="\t")


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestConcatBasic:
    def test_two_identical_schema(self):
        a = pd.DataFrame({"x": [1, 2], "y": [3, 4]})
        b = pd.DataFrame({"x": [5, 6], "y": [7, 8]})
        result = _run({"a.tsv": a, "b.tsv": b}, ["a.tsv", "b.tsv"])
        assert len(result) == 4
        assert list(result["x"]) == [1, 2, 5, 6]

    def test_three_files(self):
        dfs = {f"{i}.tsv": pd.DataFrame({"v": [i]}) for i in range(3)}
        result = _run(dfs, ["0.tsv", "1.tsv", "2.tsv"])
        assert len(result) == 3
        assert list(result["v"]) == [0, 1, 2]

    def test_column_order_follows_first_file(self):
        a = pd.DataFrame({"x": [1], "y": [2]})
        b = pd.DataFrame({"x": [3], "y": [4]})
        result = _run({"a.tsv": a, "b.tsv": b}, ["a.tsv", "b.tsv"])
        assert list(result.columns[:2]) == ["x", "y"]

    def test_index_reset(self):
        a = pd.DataFrame({"x": [1, 2]})
        b = pd.DataFrame({"x": [3, 4]})
        result = _run({"a.tsv": a, "b.tsv": b}, ["a.tsv", "b.tsv"])
        assert list(result.index) == [0, 1, 2, 3]


class TestConcatMismatchedColumns:
    def test_outer_join_fills_nan(self):
        a = pd.DataFrame({"x": [1], "y": [2]})
        b = pd.DataFrame({"x": [3], "z": [4]})
        result = _run({"a.tsv": a, "b.tsv": b}, ["a.tsv", "b.tsv"])
        assert "y" in result.columns
        assert "z" in result.columns
        assert pd.isna(result.loc[0, "z"])

    def test_fill_value_replaces_nan(self):
        a = pd.DataFrame({"x": [1], "y": [2]})
        b = pd.DataFrame({"x": [3]})
        result = _run({"a.tsv": a, "b.tsv": b}, ["a.tsv", "b.tsv"], fill="0")
        assert float(result.loc[1, "y"]) == 0.0

    def test_fill_string_value(self):
        a = pd.DataFrame({"x": ["a"], "tag": ["yes"]})
        b = pd.DataFrame({"x": ["b"]})
        result = _run({"a.tsv": a, "b.tsv": b}, ["a.tsv", "b.tsv"], fill="none")
        assert result.loc[1, "tag"] == "none"


class TestConcatSourceCol:
    def test_sourcecol_added(self):
        a = pd.DataFrame({"x": [1]})
        b = pd.DataFrame({"x": [2]})
        result = _run({"a.tsv": a, "b.tsv": b}, ["a.tsv", "b.tsv"], sourcecol="source")
        assert "source" in result.columns
        assert result.loc[0, "source"] == "a.tsv"
        assert result.loc[1, "source"] == "b.tsv"

    def test_sourcecol_custom_name(self):
        a = pd.DataFrame({"x": [1]})
        result = _run({"a.tsv": a}, ["a.tsv"], sourcecol="file")
        assert "file" in result.columns

    def test_no_sourcecol_by_default(self):
        a = pd.DataFrame({"x": [1]})
        b = pd.DataFrame({"x": [2]})
        result = _run({"a.tsv": a, "b.tsv": b}, ["a.tsv", "b.tsv"])
        assert "source" not in result.columns


class TestConcatEdgeCases:
    def test_single_file(self):
        a = pd.DataFrame({"x": [1, 2, 3]})
        result = _run({"a.tsv": a}, ["a.tsv"])
        assert len(result) == 3

    def test_empty_file_skipped(self, tmp_path):
        import dftk.commands.concat_cmd as mod

        original_read = mod.io.read
        calls = []

        def _fake_read(args):
            calls.append(args.DATAFILE)
            if args.DATAFILE == "empty.tsv":
                raise pd.errors.EmptyDataError
            return pd.DataFrame({"x": [1]})

        mod.io.read = _fake_read
        buf = _io.StringIO()
        old_stdout = sys.stdout
        sys.stdout = buf
        try:
            args = _make_args(DATAFILES=["empty.tsv", "good.tsv"])
            ConcatCommand().execute(args)
        finally:
            sys.stdout = old_stdout
            mod.io.read = original_read

        result = pd.read_csv(_io.StringIO(buf.getvalue()), sep="\t")
        assert len(result) == 1

    def test_all_empty_raises(self):
        import dftk.commands.concat_cmd as mod

        original_read = mod.io.read
        mod.io.read = lambda args: (_ for _ in ()).throw(pd.errors.EmptyDataError)
        try:
            with pytest.raises(ValueError, match="no data"):
                args = _make_args(DATAFILES=["empty.tsv"])
                ConcatCommand().execute(args)
        finally:
            mod.io.read = original_read

    def test_duplicate_stdin_raises(self):
        with pytest.raises(ValueError, match="stdin"):
            args = _make_args(DATAFILES=["-", "..."])
            # Don't need to run fully — the check is in execute before any read
            import dftk.commands.concat_cmd as mod

            original_read = mod.io.read
            mod.io.read = lambda args: pd.DataFrame({"x": [1]})
            try:
                ConcatCommand().execute(args)
            finally:
                mod.io.read = original_read

    def test_duplicate_stdin_reversed_order_raises(self):
        """... then - should also be rejected (two stdin sources)."""
        import dftk.commands.concat_cmd as mod

        original_read = mod.io.read
        mod.io.read = lambda args: pd.DataFrame({"x": [1]})
        try:
            with pytest.raises(ValueError, match="stdin"):
                args = _make_args(DATAFILES=["...", "-"])
                ConcatCommand().execute(args)
        finally:
            mod.io.read = original_read


class TestConcatFill:
    def test_fill_float_value(self):
        """fill='0.5' should be parsed as float and applied to NaN cells."""
        a = pd.DataFrame({"x": [1.0], "y": [2.0]})
        b = pd.DataFrame({"x": [3.0]})
        result = _run({"a.tsv": a, "b.tsv": b}, ["a.tsv", "b.tsv"], fill="0.5")
        assert float(result.loc[1, "y"]) == pytest.approx(0.5)

    def test_fill_integer_coercion(self):
        """fill='1' should coerce to int 1, not the string '1'."""
        a = pd.DataFrame({"x": [1], "y": [10]})
        b = pd.DataFrame({"x": [2]})
        result = _run({"a.tsv": a, "b.tsv": b}, ["a.tsv", "b.tsv"], fill="1")
        assert float(result.loc[1, "y"]) == pytest.approx(1.0)

    def test_fill_and_sourcecol_together(self):
        """--fill and --sourcecol can be used simultaneously."""
        a = pd.DataFrame({"x": [1], "extra": [99]})
        b = pd.DataFrame({"x": [2]})
        result = _run(
            {"a.tsv": a, "b.tsv": b},
            ["a.tsv", "b.tsv"],
            fill="0",
            sourcecol="src",
        )
        assert "src" in result.columns
        # b had no 'extra' column — fill should have replaced the NaN
        assert float(result.loc[1, "extra"]) == pytest.approx(0.0)
        assert result.loc[1, "src"] == "b.tsv"

    def test_no_fill_preserves_nan(self):
        """Without --fill, missing columns stay as NaN."""
        a = pd.DataFrame({"x": [1], "y": [2]})
        b = pd.DataFrame({"x": [3]})
        result = _run({"a.tsv": a, "b.tsv": b}, ["a.tsv", "b.tsv"])
        assert pd.isna(result.loc[1, "y"])

    def test_fill_leaves_empty_cells_within_a_file(self):
        """--fill is for columns a file lacks, not for NaN already in a file."""
        a = pd.DataFrame({"x": [1, 2], "y": [float("nan"), 5.0]})
        b = pd.DataFrame({"x": [3]})
        result = _run({"a.tsv": a, "b.tsv": b}, ["a.tsv", "b.tsv"], fill="0")
        assert pd.isna(result.loc[0, "y"])
        assert result.loc[2, "y"] == 0

    def test_fill_keeps_integer_columns_integer(self):
        a = pd.DataFrame({"x": [1], "y": [10]})
        b = pd.DataFrame({"x": [2]})
        result = _run({"a.tsv": a, "b.tsv": b}, ["a.tsv", "b.tsv"], fill="0")
        assert result["y"].tolist() == [10, 0]
        assert pd.api.types.is_integer_dtype(result["y"])

    def test_fill_keeps_column_order(self):
        a = pd.DataFrame({"x": [1], "y": [2]})
        b = pd.DataFrame({"z": [3], "x": [4]})
        files = {"a.tsv": a, "b.tsv": b}
        filled = _run(files, ["a.tsv", "b.tsv"], fill="0")
        unfilled = _run(files, ["a.tsv", "b.tsv"])
        assert list(filled.columns) == list(unfilled.columns) == ["x", "y", "z"]


def _cli(capsys, monkeypatch, *argv, stdin=b""):
    """Run `dftk concat ARGV` and return stdout."""
    from dftk import cli

    monkeypatch.setattr(sys, "argv", ["dftk", "concat", *map(str, argv)])
    monkeypatch.setattr(sys, "stdin", _io.TextIOWrapper(_io.BytesIO(stdin)))
    cli.main()
    return capsys.readouterr().out


@pytest.fixture
def files(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "x.tsv").write_text("a\tb\n1\t2\n")
    (tmp_path / "y z.tsv").write_text("a\tb\n3\t4\n")
    (tmp_path / "zero.tsv").write_text("")
    (tmp_path / "blank.tsv").write_text("\n")
    (tmp_path / "header.tsv").write_text("a\tb\tc\n")
    (tmp_path / "plain.txt").write_text("x.tsv\n\ny z.tsv\n")
    (tmp_path / "table.tsv").write_text("batch\tpath\nA\tx.tsv\nB\ty z.tsv\n")
    return tmp_path


class TestConcatFileList:
    BOTH = "a\tb\n1\t2\n3\t4\n"

    def test_one_path_per_line(self, files, capsys, monkeypatch):
        assert _cli(capsys, monkeypatch, "--filelist", "plain.txt") == self.BOTH

    def test_windows_line_ends_and_bom(self, files, capsys, monkeypatch):
        (files / "win.txt").write_bytes(b"\xef\xbb\xbfx.tsv\r\ny z.tsv\r\n")
        assert _cli(capsys, monkeypatch, "--filelist", "win.txt") == self.BOTH

    def test_column_of_a_table(self, files, capsys, monkeypatch):
        out = _cli(
            capsys, monkeypatch,
            "--filelist", "table.tsv", "--filecol", "path", "--sourcecol", "src",
        )  # fmt: skip
        assert out == "a\tb\tsrc\n1\t2\tx.tsv\n3\t4\ty z.tsv\n"

    def test_parquet_list(self, files, capsys, monkeypatch):
        pd.DataFrame({"path": ["x.tsv", "y z.tsv"]}).to_parquet("list.parquet")
        args = ("--filelist", "list.parquet", "--filecol", "path")
        assert _cli(capsys, monkeypatch, *args) == self.BOTH

    def test_numeric_file_name_keeps_its_zeros(self, files, capsys, monkeypatch):
        (files / "001").write_text("a\n7\n")
        (files / "n.tsv").write_text("path\n001\n")
        args = ("--filelist", "n.tsv", "--filecol", "path")
        assert _cli(capsys, monkeypatch, *args) == "a\n7\n"

    def test_list_from_a_dftk_pipe(self, files, capsys, monkeypatch):
        from dftk.common.io import DFTK_TMPDIR

        os.makedirs(DFTK_TMPDIR, exist_ok=True)
        path = os.path.join(DFTK_TMPDIR, "test_concat_filelist.parquet")
        pd.DataFrame({"path": ["x.tsv", "y z.tsv"]}).to_parquet(path)
        args = ("--filelist", "-", "--filecol", "path")
        out = _cli(capsys, monkeypatch, *args, stdin=path.encode() + b"\n")
        assert out == self.BOTH
        assert not os.path.exists(path)  # like every pipe file, read once

    def test_data_options_do_not_apply_to_the_list(self, files, capsys, monkeypatch):
        (files / "c.csv").write_text("1,2\n")
        (files / "l.tsv").write_text("batch\tpath\nA\tc.csv\n")
        out = _cli(
            capsys, monkeypatch,
            "--filelist", "l.tsv", "--filecol", "path",
            "--delimiter", ",", "--noheader", "--prequery", "V1 == 1",
        )  # fmt: skip
        assert out == "V1\tV2\n1\t2\n"

    @pytest.mark.parametrize("extra", [[], ["--filecol", "path"]])
    def test_list_from_stdin(self, files, capsys, monkeypatch, extra):
        stdin = (files / ("table.tsv" if extra else "plain.txt")).read_bytes()
        out = _cli(capsys, monkeypatch, "--filelist", "-", *extra, stdin=stdin)
        assert out == self.BOTH

    def test_command_line_files_come_first(self, files, capsys, monkeypatch):
        (files / "one.txt").write_text("x.tsv\n")
        out = _cli(capsys, monkeypatch, "y z.tsv", "--filelist", "one.txt")
        assert out == "a\tb\n3\t4\n1\t2\n"

    def test_row_without_path_warns(self, files, capsys, monkeypatch, caplog):
        (files / "gap.tsv").write_text("batch\tpath\nA\tx.tsv\nB\t\n")
        out = _cli(capsys, monkeypatch, "--filelist", "gap.tsv", "--filecol", "path")
        assert out == "a\tb\n1\t2\n"
        assert "1 rows of 'gap.tsv' have no path" in caplog.text

    @pytest.mark.parametrize(
        "argv, stdin, message",
        [
            (["--filelist", "table.tsv"], b"", "--filecol"),
            (["--filelist", "table.tsv", "--filecol", "nope"], b"", "nope"),
            (["--filelist", "-"], b"x.tsv\ngone.tsv\n", "no such file: 'gone.tsv'"),
            (["--filelist", "-"], b"\n", "no files listed"),
            (["--filelist", "-", "-"], b"x.tsv\n", "stdin"),
            (["--filelist", "-"], b"x.tsv\n-\n", "stdin"),
            (["--filecol", "path", "x.tsv"], b"", "--filecol needs --filelist"),
            ([], b"", "no input files"),
        ],
    )
    def test_errors(self, files, capsys, monkeypatch, argv, stdin, message):
        with pytest.raises(SystemExit):
            _cli(capsys, monkeypatch, *argv, stdin=stdin)
        assert message in capsys.readouterr().err


class TestConcatEmptyFiles:
    @pytest.mark.parametrize(
        "order", [["x.tsv", "header.tsv"], ["header.tsv", "x.tsv"]]
    )
    def test_header_only_file_keeps_integers(self, files, capsys, monkeypatch, order):
        assert _cli(capsys, monkeypatch, *order) == "a\tb\tc\n1\t2\t\n"

    def test_header_only_file_with_fill(self, files, capsys, monkeypatch):
        out = _cli(capsys, monkeypatch, "x.tsv", "header.tsv", "--fill", "0")
        assert out == "a\tb\tc\n1\t2\t0\n"

    def test_column_order_follows_header_only_first_file(
        self, files, capsys, monkeypatch
    ):
        (files / "ba.tsv").write_text("b\ta\n")
        assert _cli(capsys, monkeypatch, "ba.tsv", "x.tsv") == "b\ta\n2\t1\n"

    def test_only_headers(self, files, capsys, monkeypatch):
        assert _cli(capsys, monkeypatch, "header.tsv", "header.tsv") == "a\tb\tc\n"

    @pytest.mark.parametrize("backend", ["pandas", "duckdb"])
    @pytest.mark.parametrize("empty", ["zero.tsv", "blank.tsv", "zero.tsv.gz"])
    @pytest.mark.parametrize("header", [[], ["--noheader"]])
    def test_blank_file_is_skipped(
        self, files, capsys, monkeypatch, caplog, backend, empty, header
    ):
        import gzip

        (files / "zero.tsv.gz").write_bytes(gzip.compress(b""))
        (files / "d.tsv").write_text("1\t2\n" if header else "V1\tV2\n1\t2\n")
        out = _cli(capsys, monkeypatch, "d.tsv", empty, "--backend", backend, *header)
        assert out == "V1\tV2\n1\t2\n"
        assert f"skipping empty file '{empty}'" in caplog.text
