"""
Tests for dftk.common.plot infrastructure.
"""

import argparse

import matplotlib
import pytest

matplotlib.use("Agg")  # non-interactive for all tests in this file

from dftk.common.plot import (
    WONG_PALETTE,
    apply_limits,
    apply_style,
    figure_size,
    make_figure,
    make_grouplabel,
    parse_figsize,
    subgraph_layout,
)


def _args(**kwargs):
    defaults = dict(fontsize="screen", size="5x3.5", styles=None, usetex=False)
    defaults.update(kwargs)
    return argparse.Namespace(**defaults)


class TestParseFigsize:
    def test_single_preset(self):
        w, h = parse_figsize("single")
        assert w == pytest.approx(3.5)

    def test_double_preset(self):
        w, h = parse_figsize("double")
        assert w == pytest.approx(7.2)

    def test_full_alias(self):
        assert parse_figsize("full") == parse_figsize("double")

    def test_explicit_wxh(self):
        w, h = parse_figsize("6x4")
        assert w == pytest.approx(6.0)
        assert h == pytest.approx(4.0)

    def test_bad_string_returns_default(self):
        w, h = parse_figsize("nonsense")
        assert w == 5.0
        assert h == 3.5


class TestApplyStyle:
    def test_publication_preset(self):
        import matplotlib as mpl

        apply_style(_args(fontsize="publication"))
        assert mpl.rcParams["xtick.labelsize"] == 6
        assert mpl.rcParams["axes.labelsize"] == 8
        assert mpl.rcParams["axes.titlesize"] == 9

    def test_screen_preset(self):
        import matplotlib as mpl

        apply_style(_args(fontsize="screen"))
        assert mpl.rcParams["xtick.labelsize"] == 9
        assert mpl.rcParams["axes.labelsize"] == 11

    def test_presentation_preset(self):
        import matplotlib as mpl

        apply_style(_args(fontsize="presentation"))
        assert mpl.rcParams["xtick.labelsize"] == 12

    def test_unknown_preset_falls_back_to_screen(self):
        import matplotlib as mpl

        apply_style(_args(fontsize="bogus"))
        assert mpl.rcParams["xtick.labelsize"] == 9


class TestMakeFigure:
    def test_returns_fig_and_2d_axes(self):
        import matplotlib.pyplot as plt

        fig, axes = make_figure(_args())
        assert axes.shape == (1, 1)
        plt.close(fig)

    def test_grid_shape(self):
        import matplotlib.pyplot as plt

        fig, axes = make_figure(_args(), nrows=2, ncols=3)
        assert axes.shape == (2, 3)
        plt.close(fig)


class TestFigureSize:
    """--size is the whole figure; without it, a size per panel, capped."""

    @pytest.mark.parametrize("grid", [(1, 1), (2, 4), (4, 1)])
    @pytest.mark.parametrize(
        "size, expected",
        [("double", (7.2, parse_figsize("double")[1])), ("20x12", (20.0, 12.0))],
    )
    def test_given_size_is_the_whole_figure(self, grid, size, expected):
        assert figure_size(_args(size=size), *grid) == pytest.approx(expected)

    @pytest.mark.parametrize(
        "grid, expected",
        [((1, 1), (10.0, 6.0)), ((1, 2), (16.0, 6.0)), ((4, 1), (10.0, 10.0))],
    )
    def test_default_grows_per_panel_up_to_the_cap(self, grid, expected):
        assert figure_size(_args(size=None), *grid) == expected

    def test_command_default_per_panel(self):
        args = _args(size=None, default_size="8x4.5")
        assert figure_size(args, 2, 1) == (8.0, 9.0)
        assert figure_size(args, 3, 1) == (8.0, 10.0)

    def test_make_figure_uses_it(self):
        import matplotlib.pyplot as plt

        fig, _ = make_figure(_args(size="double"), nrows=2, ncols=4)
        assert tuple(fig.get_size_inches()) == pytest.approx(parse_figsize("double"))
        plt.close(fig)


class TestSubgraphLayout:
    def test_single_group(self):
        assert subgraph_layout(1) == (1, 1)

    def test_three_groups_default_cols(self):
        nrows, ncols = subgraph_layout(3)
        assert ncols <= 3
        assert nrows * ncols >= 3

    def test_explicit_ncols(self):
        nrows, ncols = subgraph_layout(6, ncols_hint=2)
        assert ncols == 2
        assert nrows == 3

    def test_more_groups_than_default_cols(self):
        nrows, ncols = subgraph_layout(7)
        assert nrows * ncols >= 7


class TestMakeGrouplabel:
    def test_scalar(self):
        assert make_grouplabel("A") == "A"

    def test_tuple_no_cols(self):
        assert make_grouplabel(("A", "B")) == "A  B"

    def test_tuple_with_cols(self):
        assert make_grouplabel(("A", "1"), groupcols=["group", "rep"]) == "A  1"

    def test_tuple_with_format(self):
        label = make_grouplabel(
            ("A", "1"), groupcols=["group", "rep"], fmt="{group}={rep}"
        )
        assert label == "A=1"

    def test_single_col_tuple_with_format(self):
        label = make_grouplabel(("Jan",), groupcols=["month"], fmt="Month: {month}")
        assert label == "Month: Jan"

    def test_numeric(self):
        assert make_grouplabel(42) == "42"


def _limit_args(**kwargs):
    defaults = dict(
        xlim=None, ylim=None, logx=False, logy=False, xmargin=False, ymargin=False
    )
    defaults.update(kwargs)
    return argparse.Namespace(**defaults)


class TestApplyLimitsRescalesY:
    """--xlim (-xm) should recompute y-limits from only the now-visible data,
    not leave them fixed to the pre-restriction autoscale."""

    def test_scatter_ylim_recomputed_to_visible_range(self):
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots()
        ax.scatter([0, 1, 2, 3, 4], [1, 2, 3, 1000, 5])
        apply_limits(ax, _limit_args(xlim=["0", "2"]))
        ymin, ymax = ax.get_ylim()
        assert ymax < 100  # the outlier at x=3 must not be included
        assert ymin < 1 and ymax > 3
        plt.close(fig)

    def test_line_ylim_recomputed_to_visible_range(self):
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots()
        ax.plot([0, 1, 2, 3, 4], [1, 2, 3, 1000, 5])
        apply_limits(ax, _limit_args(xlim=["0", "2"]))
        ymin, ymax = ax.get_ylim()
        assert ymax < 100
        plt.close(fig)

    def test_hist_ylim_recomputed_to_visible_bars(self):
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots()
        ax.bar([0, 1, 2, 3], [5, 5, 5, 500], width=1, align="edge")
        apply_limits(ax, _limit_args(xlim=["0", "2"]))
        ymin, ymax = ax.get_ylim()
        assert ymax < 100
        plt.close(fig)

    def test_explicit_ylim_is_not_overridden(self):
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots()
        ax.scatter([0, 1, 2, 3, 4], [1, 2, 3, 1000, 5])
        apply_limits(ax, _limit_args(xlim=["0", "2"], ylim=["-10", "10"]))
        assert ax.get_ylim() == (-10.0, 10.0)
        plt.close(fig)

    def test_no_xlim_leaves_full_autoscale(self):
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots()
        ax.scatter([0, 1, 2, 3, 4], [1, 2, 3, 1000, 5])
        full_ylim = ax.get_ylim()
        apply_limits(ax, _limit_args())
        assert ax.get_ylim() == full_ylim
        plt.close(fig)


class TestWongPalette:
    def test_has_eight_colours(self):
        assert len(WONG_PALETTE) == 8

    def test_all_hex(self):
        for c in WONG_PALETTE:
            assert c.startswith("#")
            assert len(c) == 7


class TestPointLabels:
    """place_point_labels: flip at the right edge, spread, leader lines."""

    @staticmethod
    def _fig():
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(4, 3))
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 10)
        return fig, ax

    def test_moved_far_gets_a_line_others_not(self):
        from dftk.common.plot import place_point_labels, point_label

        fig, ax = self._fig()
        # three labels on almost the same spot: the 2nd and 3rd move down
        for name in ("first", "second", "third"):
            point_label(ax, name, (2, 5))
        point_label(ax, "alone", (6, 2))
        place_point_labels(fig, ax)
        lines = {t.get_text(): t.arrow_patch is not None for t in ax.texts}
        assert lines == {"first": False, "second": False, "third": True, "alone": False}

    def test_long_label_at_right_edge_flips(self):
        from dftk.common.plot import place_point_labels, point_label

        fig, ax = self._fig()
        point_label(ax, "a rather long label at the edge", (9.5, 5))
        place_point_labels(fig, ax)
        (text,) = ax.texts
        assert text.get_ha() == "right" and text.xyann[0] < 0
