"""
Tests for dftk.common.io: read and printdf.
"""

import io as _io
import os
import threading
import time
from types import SimpleNamespace

import pandas as pd
import pytest

from dftk.common.io import io
from tests.conftest import make_args

duckdb = pytest.importorskip("duckdb", reason="duckdb not installed")


class TestReadDuckdbBackend:
    def test_reads_named_tsv(self, tmp_path):
        path = tmp_path / "data.tsv"
        path.write_text("id\tx\na\t1.5\nb\t2.5\n")
        df = io.read(make_args(DATAFILE=str(path), backend="duckdb"))
        assert list(df.columns) == ["id", "x"]
        assert df["id"].tolist() == ["a", "b"]
        assert df["x"].tolist() == [1.5, 2.5]

    def test_custom_delimiter(self, tmp_path):
        path = tmp_path / "data.csv"
        path.write_text("id,x\na,1\nb,2\n")
        df = io.read(make_args(DATAFILE=str(path), backend="duckdb", delimiter=","))
        assert list(df.columns) == ["id", "x"]
        assert df["x"].tolist() == [1, 2]

    def test_noheader_names_columns_v1_v2(self, tmp_path):
        path = tmp_path / "data.tsv"
        path.write_text("a\t1\nb\t2\n")
        df = io.read(make_args(DATAFILE=str(path), backend="duckdb", noheader=True))
        assert list(df.columns) == ["V1", "V2"]
        assert df["V1"].tolist() == ["a", "b"]

    def test_integer_column_with_blank_stays_integer(self, tmp_path):
        path = tmp_path / "data.tsv"
        path.write_text("id\tn\n007\t10\n008\t\n")
        df = io.read(make_args(DATAFILE=str(path), backend="duckdb"))
        assert str(df["n"].dtype) == "Int64"
        assert df["n"].iloc[0] == 10
        assert df["id"].tolist() == ["007", "008"]

    def test_reads_stdin(self, monkeypatch):
        stdin = SimpleNamespace(buffer=_io.BytesIO(b"id\tn\n007\t10\n008\t\n"))
        monkeypatch.setattr("sys.stdin", stdin)
        df = io.read(make_args(DATAFILE="-", backend="duckdb"))
        assert str(df["n"].dtype) == "Int64"
        assert df["id"].tolist() == ["007", "008"]

    def test_stdin_temp_file_is_removed(self, monkeypatch, tmp_path):
        monkeypatch.setattr("dftk.common.io.DFTK_TMPDIR", str(tmp_path))
        monkeypatch.setattr("sys.stdin", SimpleNamespace(buffer=_io.BytesIO(b"x\n1\n")))
        io.read(make_args(DATAFILE="-", backend="duckdb"))
        assert list(tmp_path.iterdir()) == []

    @staticmethod
    def _fifo(tmp_path, text):
        # A named pipe stands in for <(...): DuckDB's second read of it is empty
        path = tmp_path / "pipe"
        os.mkfifo(path)

        def write():
            with open(path, "w") as fh:
                fh.write(text)
            # Give any later reader an EOF so a regression fails, not hangs
            deadline = time.monotonic() + 2
            while time.monotonic() < deadline:
                try:
                    os.close(os.open(path, os.O_WRONLY | os.O_NONBLOCK))
                except OSError:
                    time.sleep(0.01)

        threading.Thread(target=write, daemon=True).start()
        return path

    @pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="needs named pipes")
    def test_reads_named_pipe(self, tmp_path):
        path = self._fifo(tmp_path, "id\tn\na\t10\nb\t20\n")
        df = io.read(make_args(DATAFILE=str(path), backend="duckdb"))
        assert df["id"].tolist() == ["a", "b"]
        assert df["n"].tolist() == [10, 20]

    @pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="needs named pipes")
    def test_named_pipe_temp_file_is_removed(self, monkeypatch, tmp_path):
        spool = tmp_path / "spool"
        monkeypatch.setattr("dftk.common.io.DFTK_TMPDIR", str(spool))
        path = self._fifo(tmp_path, "x\n1\n")
        io.read(make_args(DATAFILE=str(path), backend="duckdb"))
        assert list(spool.iterdir()) == []

    def test_hash_in_header_and_values_is_data(self, tmp_path):
        path = tmp_path / "data.tsv"
        path.write_text("id\tCount #\tname\n1\t10\tA #1\n2\t20\tB\n")
        df = io.read(make_args(DATAFILE=str(path), backend="duckdb"))
        assert list(df.columns) == ["id", "Count #", "name"]
        assert df["name"].tolist() == ["A #1", "B"]

    def test_comment_line_in_data_raises(self, tmp_path):
        # DuckDB's comment guessing used to cut "Count #" to "Count" here,
        # or drop the header altogether
        path = tmp_path / "data.tsv"
        path.write_text("id\tCount #\tname\n1\t10\tA #1\n# note\n2\t20\tB\n")
        with pytest.raises(duckdb.Error):
            io.read(make_args(DATAFILE=str(path), backend="duckdb"))

    def test_comment_lines_above_header_are_skipped(self, tmp_path):
        path = tmp_path / "data.tsv"
        path.write_text("# made by x\n# date y\nid\tn\na\t10\nb\t20\n")
        df = io.read(make_args(DATAFILE=str(path), backend="duckdb"))
        assert list(df.columns) == ["id", "n"]
        assert df["n"].tolist() == [10, 20]


def _printdf(df, capsys, **overrides):
    """Run io.printdf on *df* and return its TSV output."""
    io.printdf(df, make_args(**overrides))
    return capsys.readouterr().out


class TestCast:
    def test_int64_keeps_empty_cells(self, capsys):
        df = pd.DataFrame({"k": ["a", "b"], "pos": [248956422.0, None]})
        out = _printdf(df, capsys, cast=["pos:Int64"])
        assert out == "k\tpos\na\t248956422\nb\t\n"

    @pytest.mark.parametrize(
        "spec, dtype",
        [
            ("int", "int64"),
            ("Int", "Int64"),
            ("float", "float64"),
            ("object", "object"),
            ("category", "category"),
            ("datetime64", "datetime64[ns]"),
        ],
    )
    def test_type_names(self, spec, dtype, monkeypatch):
        seen = {}
        monkeypatch.setattr(
            "dftk.common.io._write_tsv", lambda df, *a, **k: seen.update(df=df)
        )
        io.printdf(pd.DataFrame({"a": [1, 2]}), make_args(cast=[f"a:{spec}"]))
        assert str(seen["df"]["a"].dtype) == dtype

    def test_non_whole_float_to_int64_is_an_error(self, capsys):
        df = pd.DataFrame({"k": ["a", "b"], "v": [2.5, None]})
        with pytest.raises(ValueError, match="--cast v:Int64: .*non-whole"):
            _printdf(df, capsys, cast=["v:Int64"])

    @pytest.mark.parametrize("spec", ["str", "string", "s"])
    def test_str_names(self, spec, capsys):
        df = pd.DataFrame({"a": [1, 2]})
        out = _printdf(df, capsys, cast=[f"a:{spec}"], format="jsonl")
        assert out.splitlines() == ['{"a": "1"}', '{"a": "2"}']

    @pytest.mark.parametrize(
        "values, expected",
        [
            ([1, 2], ["1", "2"]),
            ([2.2, None], ["2.2", None]),
            ([True, False], ["True", "False"]),
        ],
    )
    def test_str_makes_text_and_keeps_missing(self, values, expected, tmp_path):
        path = tmp_path / "out.parquet"
        df = pd.DataFrame({"a": values})
        io.printdf(df, make_args(cast=["a:str"], output=str(path)))
        back = pd.read_parquet(path)
        assert str(back["a"].dtype) in ("string", "object", "str")
        assert [None if pd.isna(v) else v for v in back["a"]] == expected
        import pyarrow.parquet as pq

        assert "string" in str(pq.read_schema(path).field("a").type)

    def test_casts_apply_in_order(self, capsys):
        df = pd.DataFrame({"a": [1.0, 20.0]})
        out = _printdf(df, capsys, cast=["a:Int64", "a:str"], format="jsonl")
        assert out.splitlines() == ['{"a": "1"}', '{"a": "20"}']

    @pytest.mark.parametrize("spec", ["int", "Int64"])
    def test_non_whole_to_int_says_round_first(self, spec, capsys):
        df = pd.DataFrame({"v": [3.0, 2.6]})
        with pytest.raises(ValueError, match=r"e\.g\. 2\.6.*--round v:0 first"):
            _printdf(df, capsys, cast=[f"v:{spec}"])

    def test_whole_floats_to_int(self, capsys):
        out = _printdf(pd.DataFrame({"v": [3.0, -2.0]}), capsys, cast=["v:int"])
        assert out == "v\n3\n-2\n"

    def test_unknown_type_is_an_error(self, capsys):
        with pytest.raises(ValueError, match="unknown type 'flt'.*str"):
            _printdf(pd.DataFrame({"a": [1]}), capsys, cast=["a:flt"])

    @pytest.mark.parametrize("item", ["a", "a:", ":int"])
    def test_malformed_is_an_error(self, item, capsys):
        with pytest.raises(ValueError, match="COL:TYPE"):
            _printdf(pd.DataFrame({"a": [1]}), capsys, cast=[item])

    def test_missing_column_is_an_error(self, capsys):
        with pytest.raises(ValueError, match="no column 'b'"):
            _printdf(pd.DataFrame({"a": [1]}), capsys, cast=["b:str"])

    def test_glob_matching_nothing_is_fine(self, capsys):
        out = _printdf(pd.DataFrame({"a": [1]}), capsys, cast=["x*:str"])
        assert out == "a\n1\n"


class TestRound:
    def test_round_then_cast_gives_nearest_integer(self, capsys):
        df = pd.DataFrame({"v": [2.6, -1.7, 3.2]})
        for spec in ("int", "Int64"):
            out = _printdf(df.copy(), capsys, round=["v:0"], cast=[f"v:{spec}"])
            assert out == "v\n3\n-2\n3\n"

    def test_round_then_str(self, capsys):
        df = pd.DataFrame({"v": [2.64, None]})
        out = _printdf(df, capsys, round=["v:1"], cast=["v:str"], format="jsonl")
        assert out.splitlines() == ['{"v": "2.6"}', '{"v": null}']

    def test_bare_n_rounds_float_columns(self, capsys):
        df = pd.DataFrame({"k": ["a"], "i": [7], "x": [1.26]})
        assert _printdf(df, capsys, round=["1"]) == "k\ti\tx\na\t7\t1.3\n"

    def test_glob_skips_non_numeric(self, capsys):
        df = pd.DataFrame({"x1": [1.26], "x2": ["t"]})
        assert _printdf(df, capsys, round=["x*:1"]) == "x1\tx2\n1.3\tt\n"

    @pytest.mark.parametrize(
        "item, message",
        [
            ("v:x", "COL:N or N"),
            (":1", "COL:N or N"),
            ("two", "COL:N or N"),
            ("w:0", "no column 'w'"),
            ("k:0", "k is not numeric"),
        ],
    )
    def test_bad_round_is_an_error(self, item, message, capsys):
        df = pd.DataFrame({"k": ["a"], "v": [1.5]})
        with pytest.raises(ValueError, match=message):
            _printdf(df, capsys, round=[item])


class TestDropna:
    @pytest.fixture
    def df(self):
        return pd.DataFrame({"a": [1, 3, 5], "b": [2, None, 6], "c": [None, 4.0, 7.0]})

    def test_every_column_without_select(self, df, capsys):
        assert _printdf(df, capsys, dropna=True) == "a\tb\tc\n5\t6.0\t7.0\n"

    def test_only_selected_columns_count(self, df, capsys):
        out = _printdf(df, capsys, dropna=True, select=["a", "b"])
        assert out == "a\tb\n1\t2.0\n5\t6.0\n"

    def test_dropped_columns_do_not_count(self, df, capsys):
        out = _printdf(df, capsys, dropna=True, drop=["c"])
        assert out == "a\tb\n1\t2.0\n5\t6.0\n"

    def test_parquet_index_is_reset(self, df, tmp_path):
        path = tmp_path / "out.parquet"
        io.printdf(df, make_args(dropna=True, select=["a", "c"], output=str(path)))
        back = pd.read_parquet(path)
        assert back["a"].tolist() == [3, 5]
        assert back.index.tolist() == [0, 1]


class TestQueries:
    @pytest.mark.parametrize(
        "query, reason",
        [("nope > 1", "name 'nope' is not defined"), ("a >", "invalid syntax")],
    )
    def test_bad_postquery_is_an_error(self, query, reason, capsys):
        with pytest.raises(ValueError, match=f"--postquery '{query}': {reason}"):
            _printdf(pd.DataFrame({"a": [1]}), capsys, postquery=[query])

    def test_bad_prequery_is_an_error(self, tmp_path):
        path = tmp_path / "t.tsv"
        path.write_text("a\n1\n")
        args = make_args(DATAFILE=str(path), prequery=["nope > 1"])
        with pytest.raises(ValueError, match="--prequery 'nope > 1': name 'nope'"):
            io.read(args)


class TestSort:
    @pytest.fixture
    def df(self):
        return pd.DataFrame({"a": [2, 1, 1], "b": ["x", "z", "y"]})

    def test_named_column(self, df, capsys):
        out = _printdf(df, capsys, sortasc=["b"])
        assert out.splitlines()[1:] == ["2\tx", "1\ty", "1\tz"]

    def test_empty_sortasc_sorts_by_every_column(self, df, capsys):
        out = _printdf(df, capsys, sortasc=[])
        assert out.splitlines()[1:] == ["1\ty", "1\tz", "2\tx"]

    def test_empty_sortdesc(self, df, capsys):
        out = _printdf(df, capsys, sortdesc=[])
        assert out.splitlines()[1:] == ["2\tx", "1\tz", "1\ty"]

    def test_single_column_file(self, capsys):
        out = _printdf(pd.DataFrame({"col1": ["c", "a", "b"]}), capsys, sortasc=[])
        assert out == "col1\na\nb\nc\n"

    def test_mixed_directions(self, df, capsys):
        out = _printdf(df, capsys, sort=["a:a", "b:d"])
        assert out.splitlines()[1:] == ["1\tz", "1\ty", "2\tx"]

    def test_missing_column_is_an_error(self, df):
        with pytest.raises(ValueError, match=r"not found: \['c'\]"):
            io.printdf(df, make_args(sortasc=["c"]))

    def test_file_name_read_as_column_gets_a_hint(self, df, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        (tmp_path / "data.tsv").write_text("a\n1\n")
        with pytest.raises(ValueError, match="put the file before --sortasc"):
            io.printdf(df, make_args(sortasc=["data.tsv"]))

    @pytest.mark.parametrize("item", ["a", "a:x", "a:asc"])
    def test_bad_sort_direction(self, df, item):
        with pytest.raises(ValueError, match="COL:a or COL:d"):
            io.printdf(df, make_args(sort=[item]))

    def test_colon_in_column_name(self, capsys):
        df = pd.DataFrame({"chr:pos": [2, 1]})
        assert _printdf(df, capsys, sort=["chr:pos:a"]) == "chr:pos\n1\n2\n"


class TestDigitsWarning:
    def test_warns_and_suggests_cast(self, capsys, caplog):
        df = pd.DataFrame({"pos": [248956422.0, None], "my start": [1000001.0, None]})
        out = _printdf(df, capsys, digits=4)
        assert "column(s) 'pos', 'my start'" in caplog.text
        assert "248956422 -> 2.49e+08" in caplog.text
        assert "--cast pos:Int64 'my start:Int64'" in caplog.text
        assert "--round 4" in caplog.text
        # the warning does not change the output
        assert out.splitlines()[1] == "2.49e+08\t1e+06"

    def test_suggested_cast_avoids_exponent_form(self, capsys, caplog):
        df = pd.DataFrame({"k": ["a", "b"], "pos": [248956422.0, None]})
        out = _printdf(df, capsys, digits=4, cast=["pos:Int64"])
        assert out.splitlines()[1] == "a\t248956422"
        assert "--digits" not in caplog.text

    @pytest.mark.parametrize(
        "values",
        [[9999.0, None], [123456789.5, 1.5], [float("inf"), 1.0]],
        ids=["fits", "not-whole", "inf"],
    )
    def test_no_warning(self, values, capsys, caplog):
        _printdf(pd.DataFrame({"k": ["a", "b"], "x": values}), capsys, digits=4)
        assert "--digits" not in caplog.text

    def test_lists_three_columns_then_count(self, capsys, caplog):
        df = pd.DataFrame({f"c{i}": [1e6, None] for i in range(5)})
        _printdf(df, capsys, digits=2)
        assert "'c0', 'c1', 'c2' and 2 more" in caplog.text
        assert "--cast c0:Int64 c1:Int64 c2:Int64 ..." in caplog.text

    def test_no_warning_for_parquet_output(self, tmp_path, capsys, caplog):
        df = pd.DataFrame({"pos": [248956422.0, None]})
        _printdf(df, capsys, digits=4, output=str(tmp_path / "out.parquet"))
        assert "--digits" not in caplog.text


class TestSingleColumnTsv:
    """One column: a missing value is an empty line, both written and read."""

    def test_writes_empty_line_for_missing_value(self, capsys):
        out = _printdf(pd.DataFrame({"y": [10.0, None, 30.0]}), capsys)
        assert out == "y\n10.0\n\n30.0\n"

    def test_writes_named_file(self, tmp_path):
        path = tmp_path / "out.tsv"
        io.printdf(pd.DataFrame({"y": ["a", ""]}), make_args(output=str(path)))
        assert path.read_text() == "y\na\n\n"

    def test_options_still_apply(self, capsys):
        df = pd.DataFrame({"y": [1 / 3, None]})
        assert _printdf(df, capsys, digits=2, removeheader=True) == "0.33\n\n"

    def test_quote_characters_unchanged(self, capsys):
        assert _printdf(pd.DataFrame({"v": ['x"y', None]}), capsys) == 'v\nx"y\n\n'

    def test_padding_name_does_not_clash(self, capsys):
        assert _printdf(pd.DataFrame({"_pad": [1.0, None]}), capsys) == "_pad\n1.0\n\n"

    def test_reads_empty_line_as_missing(self, tmp_path):
        path = tmp_path / "data.tsv"
        path.write_text("y\n10\n\n30\n")
        df = io.read(make_args(DATAFILE=str(path)))
        assert df["y"].tolist()[::2] == [10, 30]
        assert pd.isna(df["y"].iloc[1])

    def test_reads_stdin(self, monkeypatch):
        monkeypatch.setattr(
            "sys.stdin", SimpleNamespace(buffer=_io.BytesIO(b"y\na\n\nb\n"))
        )
        df = io.read(make_args(DATAFILE="-"))
        assert len(df) == 3

    def test_multi_column_file_still_skips_empty_lines(self, tmp_path):
        path = tmp_path / "data.tsv"
        path.write_text("a\tb\n1\t2\n\n3\t4\n")
        assert len(io.read(make_args(DATAFILE=str(path)))) == 2

    def test_round_trip(self, tmp_path):
        path = tmp_path / "out.tsv"
        df = pd.DataFrame({"y": [10.0, None, None, 30.0]})
        io.printdf(df, make_args(output=str(path)))
        back = io.read(make_args(DATAFILE=str(path)))
        assert back["y"].tolist() == pytest.approx(df["y"].tolist(), nan_ok=True)


class TestEmptyAndDuplicateHeaders:
    """The default reader names them like pandas' C reader (pyarrow keeps them)."""

    @pytest.mark.parametrize(
        "header, expected",
        [
            ("a\t\ta\tb\ta", ["a", "Unnamed: 1", "a.1", "b", "a.2"]),
            ("a\ta\ta.1", ["a", "a.2", "a.1"]),
            ("a\ta.1\ta", ["a", "a.1", "a.2"]),
        ],
    )
    def test_names_match_pandas(self, tmp_path, header, expected):
        path = tmp_path / "data.tsv"
        ncols = len(header.split("\t"))
        path.write_text(header + "\n" + "\t".join(["1"] * ncols) + "\n")
        df = io.read(make_args(DATAFILE=str(path)))
        assert list(df.columns) == expected
        c_reader = pd.read_csv(path, sep="\t", engine="c")
        assert list(c_reader.columns) == expected

    def test_stdin(self, monkeypatch):
        monkeypatch.setattr(
            "sys.stdin", SimpleNamespace(buffer=_io.BytesIO(b"x\tx\n1\t2\n"))
        )
        assert list(io.read(make_args(DATAFILE="-")).columns) == ["x", "x.1"]

    def test_noheader_unaffected(self, tmp_path):
        path = tmp_path / "data.tsv"
        path.write_text("a\ta\n1\t2\n")
        df = io.read(make_args(DATAFILE=str(path), noheader=True))
        assert list(df.columns) == ["V1", "V2"]


class TestStdinDetection:
    """stdin (or a pipe) holds either TSV or the parquet path printed by -o."""

    BACKENDS = ["pandas", "duckdb"]

    @staticmethod
    def _stdin(monkeypatch, data: bytes):
        monkeypatch.setattr("sys.stdin", SimpleNamespace(buffer=_io.BytesIO(data)))

    @staticmethod
    def _parquet(path, df=None):
        from dftk.common.io import _write_parquet

        df = pd.DataFrame({"id": ["a", "b"], "n": [1, 2]}) if df is None else df
        _write_parquet(df, str(path))
        return path

    @pytest.mark.parametrize("backend", BACKENDS)
    @pytest.mark.parametrize("datafile", [None, "-"])
    def test_parquet_path_on_stdin(self, monkeypatch, tmp_path, backend, datafile):
        path = self._parquet(tmp_path / "x.parquet")
        self._stdin(monkeypatch, f"{path}\n".encode())
        df = io.read(make_args(DATAFILE=datafile, backend=backend))
        assert df.to_dict("list") == {"id": ["a", "b"], "n": [1, 2]}

    @pytest.mark.parametrize("ending", ["", "\r\n", "  \n\n"])
    def test_path_line_endings(self, monkeypatch, tmp_path, ending):
        path = self._parquet(tmp_path / "x.parquet")
        self._stdin(monkeypatch, f"{path}{ending}".encode())
        assert len(io.read(make_args(DATAFILE="-"))) == 2

    def test_temp_parquet_is_deleted(self, monkeypatch, tmp_path):
        monkeypatch.setattr("dftk.common.io.DFTK_TMPDIR", str(tmp_path))
        path = self._parquet(tmp_path / "tmpabc.parquet")
        self._stdin(monkeypatch, f"{path}\n".encode())
        io.read(make_args(DATAFILE=None))
        assert not path.exists()

    def test_named_parquet_is_kept(self, monkeypatch, tmp_path):
        monkeypatch.setattr("dftk.common.io.DFTK_TMPDIR", str(tmp_path / "tmp"))
        path = self._parquet(tmp_path / "keep.parquet")
        self._stdin(monkeypatch, f"{path}\n".encode())
        io.read(make_args(DATAFILE=None))
        assert path.exists()

    def test_metadata_is_carried(self, monkeypatch, tmp_path):
        from dftk.common.io import _write_parquet

        path = tmp_path / "x.parquet"
        _write_parquet(pd.DataFrame({"a": [1]}), str(path), meta={"step": "qc"})
        self._stdin(monkeypatch, f"{path}\n".encode())
        df = io.read(make_args(DATAFILE=None))
        assert df.attrs["_parquet_meta"]["step"] == "qc"

    @pytest.mark.parametrize("backend", BACKENDS)
    def test_tsv_on_stdin_is_unchanged(self, monkeypatch, backend):
        self._stdin(monkeypatch, b"id\tn\na\t1\nb\t2\n")
        df = io.read(make_args(DATAFILE=None, backend=backend))
        assert df.to_dict("list") == {"id": ["a", "b"], "n": [1, 2]}

    @pytest.mark.parametrize("backend", BACKENDS)
    def test_header_only_tsv(self, monkeypatch, backend):
        self._stdin(monkeypatch, b"id\tn\n")
        df = io.read(make_args(DATAFILE="-", backend=backend))
        assert list(df.columns) == ["id", "n"]
        assert len(df) == 0

    @pytest.mark.parametrize("backend", BACKENDS)
    def test_path_followed_by_data_is_tsv(self, monkeypatch, tmp_path, backend):
        # A one-column TSV whose header happens to name an existing file
        path = self._parquet(tmp_path / "x.parquet")
        self._stdin(monkeypatch, f"{path}\nv1\nv2\n".encode())
        df = io.read(make_args(DATAFILE="-", backend=backend))
        assert list(df.columns) == [str(path)]
        assert df.iloc[:, 0].tolist() == ["v1", "v2"]

    def test_missing_parquet_path_is_tsv(self, monkeypatch, tmp_path):
        self._stdin(monkeypatch, f"{tmp_path / 'gone.parquet'}\n".encode())
        df = io.read(make_args(DATAFILE="-"))
        assert len(df) == 0

    @pytest.mark.parametrize("backend", BACKENDS)
    def test_first_line_longer_than_path_limit(self, monkeypatch, backend):
        from dftk.common.io import _MAX_PATH_LINE

        cols = [f"c{i:05d}" for i in range(_MAX_PATH_LINE // 6 + 10)]
        data = "\t".join(cols) + "\n" + "\t".join("1" for _ in cols) + "\n"
        assert len(data.split("\n")[0]) > _MAX_PATH_LINE
        self._stdin(monkeypatch, data.encode())
        df = io.read(make_args(DATAFILE="-", backend=backend))
        assert list(df.columns) == cols
        assert df.iloc[0].tolist() == [1] * len(cols)

    @pytest.mark.parametrize("backend", BACKENDS)
    def test_crlf_tsv(self, monkeypatch, backend):
        self._stdin(monkeypatch, b"id\tn\r\na\t1\r\nb\t2\r\n")
        df = io.read(make_args(DATAFILE="-", backend=backend))
        assert df["n"].tolist() == [1, 2]

    @pytest.mark.parametrize("backend", BACKENDS)
    def test_slow_pipe_loses_nothing(self, monkeypatch, backend):
        # Rows written in pieces with pauses must all arrive, first line too
        rows = [f"r{i}\t{i}\n" for i in range(5000)]
        data = ("id\tn\n" + "".join(rows)).encode()
        read_fd, write_fd = os.pipe()

        def write():
            with os.fdopen(write_fd, "wb") as fh:
                for start in range(0, len(data), 7000):
                    fh.write(data[start : start + 7000])
                    fh.flush()
                    time.sleep(0.005)

        threading.Thread(target=write, daemon=True).start()
        with os.fdopen(read_fd, "rb") as reader:
            monkeypatch.setattr("sys.stdin", SimpleNamespace(buffer=reader))
            df = io.read(make_args(DATAFILE="-", backend=backend))
        assert len(df) == 5000
        assert df["id"].iloc[0] == "r0"
        assert df["n"].iloc[-1] == 4999

    def test_ellipsis_still_requires_a_parquet_path(self, monkeypatch):
        monkeypatch.setattr("sys.stdin", _io.StringIO("id\tn\n"))
        with pytest.raises(ValueError, match="expects a .parquet path"):
            io.read(make_args(DATAFILE="..."))

    @pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="needs named pipes")
    @pytest.mark.parametrize("backend", BACKENDS)
    def test_named_pipe_with_parquet_path(self, tmp_path, backend):
        # <(dftk ... -o): the pipe holds a path, not data
        path = self._parquet(tmp_path / "x.parquet")
        pipe = TestReadDuckdbBackend._fifo(tmp_path, f"{path}\n")
        df = io.read(make_args(DATAFILE=str(pipe), backend=backend))
        assert df.to_dict("list") == {"id": ["a", "b"], "n": [1, 2]}

    @pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="needs named pipes")
    def test_named_pipe_one_column_keeps_empty_lines(self, tmp_path):
        # The pandas reader used to read a pipe twice for one-column files
        pipe = TestReadDuckdbBackend._fifo(tmp_path, "y\na\n\nb\n")
        df = io.read(make_args(DATAFILE=str(pipe)))
        assert len(df) == 3

    def test_directory_is_an_error_naming_the_shell(self, tmp_path):
        with pytest.raises(ValueError, match=r"directory.*\.\.\..*stdin"):
            io.read(make_args(DATAFILE=str(tmp_path)))


class TestHeaderOptions:
    """--noheader describes the input only; --removeheader drops the TSV header."""

    @pytest.fixture
    def headerless(self, tmp_path):
        path = tmp_path / "data.txt"
        path.write_text("chr1\t100\t200\nchr2\t50\t80\n")
        return path

    def test_headerless_input_gets_v_header_on_output(self, headerless, capsys):
        args = make_args(DATAFILE=str(headerless), noheader=True)
        io.printdf(io.read(args), args)
        assert capsys.readouterr().out.splitlines()[0] == "V1\tV2\tV3"

    def test_move_names_a_headerless_file(self, headerless, capsys):
        args = make_args(
            DATAFILE=str(headerless),
            noheader=True,
            move=["V1:chr", "V2:begin", "V3:end"],
        )
        io.printdf(io.read(args), args)
        assert capsys.readouterr().out.splitlines() == [
            "chr\tbegin\tend",
            "chr1\t100\t200",
            "chr2\t50\t80",
        ]

    def test_removeheader_drops_the_header(self, headerless, capsys):
        args = make_args(DATAFILE=str(headerless), noheader=True, removeheader=True)
        io.printdf(io.read(args), args)
        assert capsys.readouterr().out.splitlines() == [
            "chr1\t100\t200",
            "chr2\t50\t80",
        ]

    def test_removeheader_on_named_tsv(self, tmp_path):
        out = tmp_path / "out.tsv"
        io.printdf(
            pd.DataFrame({"a": [1]}), make_args(output=str(out), removeheader=True)
        )
        assert out.read_text() == "1\n"

    @pytest.mark.parametrize("output", ["", "x.parquet"])
    def test_removeheader_with_parquet_output_warns(
        self, tmp_path, monkeypatch, capsys, caplog, output
    ):
        monkeypatch.setattr("dftk.common.io.DFTK_TMPDIR", str(tmp_path))
        monkeypatch.chdir(tmp_path)
        io.printdf(
            pd.DataFrame({"a": [1]}), make_args(output=output, removeheader=True)
        )
        path = capsys.readouterr().out.strip()
        assert "no effect on parquet output" in caplog.text
        assert list(pd.read_parquet(path).columns) == ["a"]

    def test_removeheader_with_tsv_output_does_not_warn(self, capsys, caplog):
        _printdf(pd.DataFrame({"a": [1]}), capsys, removeheader=True)
        assert "no effect" not in caplog.text

    def test_noheader_with_named_parquet_warns(self, tmp_path, caplog):
        path = tmp_path / "x.parquet"
        pd.DataFrame({"a": [1]}).to_parquet(path)
        df = io.read(make_args(DATAFILE=str(path), noheader=True))
        assert list(df.columns) == ["a"]
        assert "--noheader has no effect on parquet input" in caplog.text

    def test_noheader_with_parquet_path_on_stdin_warns(
        self, tmp_path, monkeypatch, caplog
    ):
        path = tmp_path / "x.parquet"
        pd.DataFrame({"a": [1]}).to_parquet(path)
        monkeypatch.setattr(
            "sys.stdin", SimpleNamespace(buffer=_io.BytesIO(f"{path}\n".encode()))
        )
        io.read(make_args(DATAFILE=None, noheader=True))
        assert "--noheader has no effect on parquet input" in caplog.text

    def test_noheader_with_tsv_does_not_warn(self, headerless, caplog):
        io.read(make_args(DATAFILE=str(headerless), noheader=True))
        assert "no effect" not in caplog.text


# ---------------------------------------------------------------------------
# columns=: load only some parquet columns
# ---------------------------------------------------------------------------


@pytest.fixture
def parquet_reads(monkeypatch):
    """Record the columns= of every pd.read_parquet call."""
    calls = []
    orig = pd.read_parquet

    def _spy(path, *a, columns=None, **kw):
        calls.append(columns)
        return orig(path, *a, columns=columns, **kw)

    monkeypatch.setattr(pd, "read_parquet", _spy)
    return calls


@pytest.fixture
def wide(tmp_path):
    path = tmp_path / "wide.parquet"
    pd.DataFrame({"a": [1, 2], "b": [3.0, 4.0], "c": ["x", "y"]}).to_parquet(path)
    return str(path)


class TestReadColumns:
    def test_named_file(self, wide, parquet_reads):
        df = io.read(make_args(DATAFILE=wide), columns=["c", "a"])
        assert list(df.columns) == ["c", "a"]
        assert parquet_reads == [["c", "a"]]

    def test_pipe_file(self, wide, monkeypatch, parquet_reads):
        stdin = SimpleNamespace(buffer=_io.BytesIO(f"{wide}\n".encode()))
        monkeypatch.setattr("sys.stdin", stdin)
        df = io.read(make_args(), columns=["b"])
        assert list(df.columns) == ["b"] and df["b"].tolist() == [3.0, 4.0]

    def test_function_of_the_names(self, wide, parquet_reads):
        seen = []
        df = io.read(
            make_args(DATAFILE=wide),
            columns=lambda names: seen.append(names) or names[1:],
        )
        assert seen == [["a", "b", "c"]]
        assert list(df.columns) == ["b", "c"]

    def test_function_returning_none_reads_all(self, wide):
        df = io.read(make_args(DATAFILE=wide), columns=lambda names: None)
        assert list(df.columns) == ["a", "b", "c"]

    def test_unknown_names_dropped(self, wide, parquet_reads):
        df = io.read(make_args(DATAFILE=wide), columns=["nosuch", "a", "a"])
        assert list(df.columns) == ["a"]

    def test_prequery_reads_all(self, wide, parquet_reads):
        df = io.read(make_args(DATAFILE=wide, prequery=["b > 3"]), columns=["a"])
        assert list(df.columns) == ["a", "b", "c"] and len(df) == 1
        assert parquet_reads == [None]

    def test_metadata_kept(self, tmp_path):
        from dftk.common.io import _write_parquet

        path = str(tmp_path / "m.parquet")
        _write_parquet(pd.DataFrame({"a": [1], "b": [2]}), path, {"k": "v"})
        df = io.read(make_args(DATAFILE=path), columns=["b"])
        assert df.attrs["_parquet_meta"] == {"k": "v"}

    def test_tsv_ignores_columns(self, tmp_path):
        path = tmp_path / "t.tsv"
        path.write_text("a\tb\n1\t2\n")
        df = io.read(make_args(DATAFILE=str(path)), columns=["a"])
        assert list(df.columns) == ["a", "b"]


class TestOptionColumns:
    def test_strings_and_lists(self):
        from argparse import Namespace

        from dftk.common.io import option_columns

        args = Namespace(xcol="x", groupcol=["g", "h"], title="T", n=3, ylim=None)
        pick = option_columns(args, "extra", None)
        assert pick(["x", "y", "g", "h", "extra", "T"]) == ["x", "g", "h", "extra", "T"]


class TestReviewFixes:
    """Silent wrong output found in the 2026-11-28 review, now errors or right."""

    def test_cast_numeric_text_to_int_refuses_fractions(self, capsys):
        df = pd.DataFrame({"o": ["1.7", "2"]})
        with pytest.raises(ValueError, match=r"non-whole numbers \(e.g. 1.7\)"):
            _printdf(df, capsys, cast=["o:int"])

    def test_cast_whole_numeric_text_to_int(self, capsys):
        df = pd.DataFrame({"o": ["1.0", "2"]})
        assert _printdf(df, capsys, cast=["o:int"]) == "o\n1\n2\n"

    def test_cast_bool_with_missing_values_is_an_error(self, capsys):
        df = pd.DataFrame({"n": [1.0, None]})
        with pytest.raises(ValueError, match="missing values"):
            _printdf(df, capsys, cast=["n:bool"])

    def test_cast_bool_words(self, capsys):
        df = pd.DataFrame({"b": ["yes", "No", "TRUE", "0"], "n": [0, 2, 1, 0]})
        out = _printdf(df, capsys, cast=["b:bool", "n:bool"])
        assert out.splitlines()[1:] == [
            "True\tFalse", "False\tTrue", "True\tTrue", "False\tFalse"
        ]  # fmt: skip

    def test_cast_bool_other_text_is_an_error(self, capsys):
        with pytest.raises(ValueError, match="'1.7' is not true/false"):
            _printdf(pd.DataFrame({"o": ["1.7", "2"]}), capsys, cast=["o:bool"])

    def test_bare_round_covers_every_float_type(self, monkeypatch):
        seen = {}
        monkeypatch.setattr(
            "dftk.common.io._write_tsv", lambda df, *a, **k: seen.update(df=df)
        )
        df = pd.DataFrame(
            {
                "f32": pd.Series([1.23456], dtype="float32"),
                "F": pd.array([1.23456], dtype="Float64"),
            }
        )
        io.printdf(df, make_args(round=["2"]))
        assert seen["df"]["f32"][0] == pytest.approx(1.23, abs=1e-6)
        assert seen["df"]["F"][0] == 1.23

    def test_select_matching_nothing_is_an_error(self, capsys):
        df = pd.DataFrame({"a": [1], "b": [2]})
        with pytest.raises(ValueError, match="--select: no column 'zz'"):
            _printdf(df, capsys, select=["zz"])
        with pytest.raises(ValueError, match="--select z\\*: no column matches"):
            _printdf(df, capsys, select=["z*"])

    def test_move_onto_existing_column_is_an_error(self, capsys):
        df = pd.DataFrame({"a": [1], "b": [2]})
        with pytest.raises(ValueError, match="already a column 'b'"):
            _printdf(df, capsys, move=["a:b"])

    def test_move_other_one_first(self, capsys):
        df = pd.DataFrame({"a": [1], "b": [2]})
        assert _printdf(df, capsys, move=["b:b_old", "a:b"]) == "b\tb_old\n1\t2\n"

    @pytest.mark.parametrize("value", ["a\tb", "a\nb"])
    def test_tab_or_newline_in_tsv_is_an_input_error(self, capsys, value):
        df = pd.DataFrame({"id": [1], "note": [value]})
        with pytest.raises(ValueError, match="column 'note' has a value with a tab"):
            _printdf(df, capsys)


class TestBinaryParquetColumns:
    """Text stored as parquet BINARY (some writers do) is read as text, not
    bytes that print as b'...'."""

    @staticmethod
    def _write(path, **cols):
        import pyarrow as pa
        import pyarrow.parquet as pq

        pq.write_table(
            pa.table({k: pa.array(v, pa.binary()) for k, v in cols.items()}),
            str(path),
        )
        return str(path)

    def test_utf8_bytes_become_text(self, tmp_path, capsys):
        path = self._write(tmp_path / "b.parquet", name=["Jón".encode(), None])
        df = io.read(make_args(DATAFILE=path))
        assert df["name"].tolist()[0] == "Jón" and pd.isna(df["name"].iloc[1])
        io.printdf(df, make_args())
        assert capsys.readouterr().out.splitlines()[1] == "Jón"

    def test_pipe_file_too(self, tmp_path, monkeypatch):
        path = self._write(tmp_path / "b.parquet", name=["Þóra".encode()])
        stdin = SimpleNamespace(buffer=_io.BytesIO(f"{path}\n".encode()))
        monkeypatch.setattr("sys.stdin", stdin)
        assert io.read(make_args())["name"].tolist() == ["Þóra"]

    def test_not_utf8_left_with_warning(self, tmp_path, caplog):
        path = self._write(tmp_path / "b.parquet", name=["Þóra".encode("latin-1")])
        df = io.read(make_args(DATAFILE=path))
        assert df["name"].tolist() == ["Þóra".encode("latin-1")]
        assert "aren't UTF-8 text" in caplog.text and "'name'" in caplog.text

    def test_only_columns_read(self, tmp_path):
        import pyarrow as pa
        import pyarrow.parquet as pq

        path = str(tmp_path / "b.parquet")
        pq.write_table(
            pa.table({"a": [1], "name": pa.array([b"x"], pa.binary())}), path
        )
        df = io.read(make_args(DATAFILE=path), columns=["a"])
        assert list(df.columns) == ["a"]


class TestReadAsObject:
    """--readasobject reads the named columns as text and leaves the rest
    exactly as a plain read gives them."""

    TEXT = (
        "id\tname\tcode\twhen\tstamp\tf\tflag\tempty\n"
        "1\tx\t001\t2024-01-02\t2024-01-02 10:00:00\t1.5\ttrue\t\n"
        "\ty\t\t2024-01-03\t2024-01-03 11:00:00\t\tfalse\t\n"
        "3\tNA\t007\t\t\tNA\ttrue\t\n"
    )

    def _read(self, tmp_path, readasobject, text=None, name="t.tsv", **kw):
        path = tmp_path / name
        path.write_text(text or self.TEXT)
        return io.read(make_args(DATAFILE=str(path), readasobject=readasobject, **kw))

    @pytest.mark.parametrize("cols", [["code"], ["name"], ["code", "id"]])
    def test_named_columns_text_others_unchanged(self, tmp_path, cols):
        plain = self._read(tmp_path, None)
        df = self._read(tmp_path, cols)
        assert list(df.columns) == list(plain.columns)
        for c in df.columns:
            if c in cols:
                assert df[c].dtype == object
            else:
                pd.testing.assert_series_equal(df[c], plain[c])

    def test_leading_zeros_kept(self, tmp_path):
        df = self._read(tmp_path, ["code"])
        assert df["code"].tolist()[0::2] == ["001", "007"]
        assert pd.isna(df["code"][1])

    def test_other_integer_column_with_empty_cell(self, tmp_path):
        # used to fail: "cannot convert NA to integer ... column 'id'"
        df = self._read(tmp_path, ["name"])
        assert df["id"].tolist()[0::2] == [1.0, 3.0]
        assert df["name"].tolist()[:2] == ["x", "y"]

    def test_all_columns(self, tmp_path):
        df = self._read(tmp_path, [])
        assert (df.dtypes.astype(str) == "object").all()
        assert df["code"][0] == "001" and df["id"][0] == "1"
        assert pd.isna(df["id"][1]) and pd.isna(df["f"][2])

    def test_unknown_column_is_ignored(self, tmp_path):
        plain = self._read(tmp_path, None)
        pd.testing.assert_frame_equal(self._read(tmp_path, ["nope"]), plain)

    def test_noheader_names(self, tmp_path):
        df = self._read(tmp_path, ["V2"], text="7\t001\n8\t002\n", noheader=True)
        assert list(df.columns) == ["V1", "V2"]
        assert df["V2"].tolist() == ["001", "002"] and df["V1"].tolist() == [7, 8]

    def test_duplicate_and_empty_headers(self, tmp_path):
        df = self._read(tmp_path, ["a.1"], text="a\ta\t\n1\t01\t2\n")
        assert list(df.columns) == ["a", "a.1", "Unnamed: 2"]
        assert df["a.1"].tolist() == ["01"] and df["a"].tolist() == [1]

    def test_gzip_and_delimiter(self, tmp_path):
        import gzip

        path = tmp_path / "t.csv.gz"
        path.write_bytes(gzip.compress(b"id,code\n1,001\n"))
        df = io.read(
            make_args(DATAFILE=str(path), readasobject=["code"], delimiter=",")
        )
        assert df["code"].tolist() == ["001"] and df["id"].tolist() == [1]

    def test_stdin(self, monkeypatch):
        import sys

        monkeypatch.setattr(
            sys, "stdin", _io.TextIOWrapper(_io.BytesIO(b"id\tcode\n1\t001\n"))
        )
        df = io.read(make_args(DATAFILE=None, readasobject=["code"]))
        assert df["code"].tolist() == ["001"]

    def test_one_column_with_blank_line(self, tmp_path):
        df = self._read(tmp_path, ["code"], text="code\n001\n\n007\n")
        assert df["code"].tolist()[0] == "001" and len(df) == 3
