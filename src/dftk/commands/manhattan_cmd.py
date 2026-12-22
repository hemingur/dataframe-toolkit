"""
dftk.commands.manhattan_cmd — dftk manhattan subcommand.

Genome-wide association plot: -log10(p) of every variant against its
position, chromosomes laid end to end in genome order.  Column lookup,
-log10(p), chromosome order and thinning live in common/gwas.py, shared
with the locus plot.
"""

from __future__ import annotations

import argparse
import logging

import numpy as np
import pandas as pd

from dftk.commands.base import BaseCommand
from dftk.common import gwas
from dftk.common.io import check_cols, io, option_columns
from dftk.common.plot import (
    WONG_PALETTE,
    add_figure_arguments,
    add_group_arguments,
    add_legend_arguments,
    apply_style,
    make_figure,
    make_grouplabel,
    place_point_labels,
    point_label,
    save_or_show,
    subgraph_groups,
    subgraph_layout,
)

logger = logging.getLogger(__name__)

_CHROM_COLOURS = ("#1F4E79", "#7FA7CF")  # dark / light blue, alternating
_SIG_COLOUR = "#D55E00"  # vermilion (Wong)
_SUGGESTIVE_COLOUR = "#0072B2"  # blue (Wong)
_BAND_COLOUR = "#EDEDED"  # alternate chromosomes' background with -g

_EPILOG = """\
Input: one row per variant with a chromosome, a position and a p-value.
The columns are Chr, pos and Pval unless named; a missing default is looked
for under common spellings, ignoring case (CHR, #CHROM, BP, POS, P, …), and
the column used is logged.  Instead of a p-value, give -log10(p) with
--mlogpcol (regenie's LOG10P) or a chi-squared statistic with --chi2col
(--chi2df, default 1): p-values below about 1e-308 are stored as 0, and a
chi-squared column still gives their true -log10(p).

Chromosomes are drawn in genome order (1-22, X, Y, XY, MT, then others; a
"chr" prefix is ignored), each spanning its first to last variant.  Points
with p > 0.01 are thinned to one per cell of a grid finer than the figure
can show (--no-thin to draw all): a scan of ten million variants draws a
few hundred thousand points and looks the same.  Points are rasterized, so
a PDF stays small.  Rows without a chromosome, position or p-value are
left out.

--labelcol COL labels the variants with text in COL; leave it empty (or
missing) for the rest.  A text is drawn once per chromosome and scan, at
its strongest variant, so a gene name on every variant of the gene gives
one label.  Labels too long for the room on the right go to the left of
their point, and labels that would overlap are moved down, with a thin
line to the point when moved far from it.  The labelled variants are
written to stdout as TSV (chromosome, position, label, Pval, and the
panel, group and --miami values), left to right.  --labelnumbers
draws numbers, 1, 2, ... left to right, instead of the text, and adds
them to that table as the key for a caption.

EXAMPLES
--------
Basic Manhattan plot (columns Chr, pos, Pval):

  dftk manhattan data.tsv -f manhattan.png
  dftk dataset gwas -o | dftk manhattan -f manhattan.png

From a chi-squared column (exact even where Pval underflows to 0):

  dftk dataset gwas -o | dftk manhattan --chi2col Chisq -f manhattan.png

Other thresholds; no suggestive line:

  dftk dataset gwas -o | dftk manhattan --sig 1e-6 --suggestive none -f m.png

Cap the y axis at 40 so the smaller peaks show; points above it are drawn
as triangles on the top edge:

  dftk dataset gwas -o | dftk manhattan --ylim 0 40 -f manhattan.png

Or log-scale it above -log10(p) = 10 (linear below), so a peak at 380
and one at 8 both show:

  dftk dataset gwas -o | dftk manhattan --chi2col Chisq --logy -f manhattan.png

Several scans in one table (a study column): one panel each, or one colour
each with -g:

  dftk manhattan all_studies.tsv --subgraphcol study -f manhattan.png
  dftk manhattan all_studies.tsv -g study -f manhattan.png

Two scans face to face (a Miami plot): the first value of the study column
on top, the second upside down below it, the chromosome numbers between
them; points past --sig in red.
Here the second scan is the example scan with every chi-squared halved,
and melt stacks the two columns into one, with a study column:

  dftk dataset gwas -o \\
      | dftk eval -f "half = Chisq / 2" --select Chr pos Chisq half -o \\
      | dftk melt -i Chr pos -d study -v chi2 -o \\
      | dftk manhattan --chi2col chi2 --miami study --sigcolor red -f miami.png

With more than two scans in the column, name the two: --miami study a b.

Label the strongest variant of each chromosome with a hit: rank the
p-values within each chromosome, and put the SNP name in a label column
where the rank is 1 and p < 5e-8; the table of labels is saved:

  dftk dataset gwas -o | dftk func -t rank -c Pval -g Chr -o \\
      | dftk eval -f 'lbl = where((Pval_rank == 1) & (Pval < 5e-8), SNP, "")' -o \\
      | dftk manhattan --labelcol lbl -f manhattan.png > labels.tsv

The same labels in a Miami plot, as numbers, with the key for a caption:

  dftk dataset gwas -o | dftk func -t rank -c Pval -g Chr -o \\
      | dftk eval -f 'lbl = where((Pval_rank == 1) & (Pval < 5e-8), SNP, "")' \\
          -f "half = Chisq / 2" --select Chr pos lbl Chisq half -o \\
      | dftk melt -i Chr pos lbl -d study -v chi2 -o \\
      | dftk manhattan --chi2col chi2 --miami study --labelcol lbl \\
          --labelnumbers -f miami.png > key.tsv

Publication figure (Nature double column, PDF):

  dftk dataset gwas -o | dftk manhattan --size 7.2x2.6 --fontsize publication \\
      -f manhattan.pdf
"""


def _threshold(value: str) -> float | None:
    """--sig / --suggestive: a p-value, or 'none' for no line."""
    if value.lower() == "none":
        return None
    try:
        p = float(value)
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"expected a p-value or 'none', not {value!r}"
        ) from None
    if not 0 < p < 1:
        raise argparse.ArgumentTypeError(f"p-value must be in (0, 1), not {value!r}")
    return p


def add_gwas_column_arguments(
    parser: argparse.ArgumentParser, position: bool = True
) -> argparse._ArgumentGroup:
    """Column options shared by manhattan, qq (position=False) and locus;
    returns the group, for more column options."""
    g = parser.add_argument_group("columns")
    if position:
        g.add_argument(
            "--chrcol",
            metavar="COL",
            help=f"Chromosome column (default: {gwas.DEFAULT_CHR}).",
        )
        g.add_argument(
            "--poscol",
            metavar="COL",
            help=f"Position column (default: {gwas.DEFAULT_POS}).",
        )
    p = g.add_mutually_exclusive_group()
    p.add_argument(
        "--pcol",
        metavar="COL",
        help=f"P-value column (default: {gwas.DEFAULT_P}).",
    )
    p.add_argument(
        "--mlogpcol",
        metavar="COL",
        help="Column that already holds -log10(p), instead of a p-value.",
    )
    p.add_argument(
        "--chi2col",
        metavar="COL",
        help="Chi-squared column, instead of a p-value; exact for p below 1e-308.",
    )
    g.add_argument(
        "--chi2df",
        default="1",
        metavar="N|COL",
        help="Degrees of freedom of --chi2col: a number or a column (default: 1).",
    )
    return g


def gwas_columns(args: argparse.Namespace, position: bool = True):
    """columns= for io.read: the chromosome, position and p-value columns
    (found as gwas_table will find them) and the ones options name."""
    named = option_columns(args)

    def pick(names: list[str]) -> list[str] | None:
        found = gwas.needed_columns(names, args, position)
        return None if found is None else found + named(names)

    return pick


def gwas_table(df: pd.DataFrame, args: argparse.Namespace) -> pd.DataFrame:
    """Return df with _chrom (label), _pos and _y (-log10 p); rows lacking any dropped.

    The other columns are kept (for -g / --subgraphcol).
    """
    chrcol = gwas.find_column(
        df, args.chrcol, gwas.DEFAULT_CHR, gwas.CHR_ALIASES, "--chrcol"
    )
    poscol = gwas.find_column(
        df, args.poscol, gwas.DEFAULT_POS, gwas.POS_ALIASES, "--poscol"
    )
    y, _ = gwas.resolve_neglogp(df, args.pcol, args.mlogpcol, args.chi2col, args.chi2df)
    out = df.copy()
    out.attrs["gwas_columns"] = (chrcol, poscol)
    out["_chrom"] = df[chrcol]
    out["_pos"] = pd.to_numeric(df[poscol], errors="coerce")
    out["_y"] = y
    keep = out["_chrom"].notna() & out["_pos"].notna() & np.isfinite(out["_y"])
    if not keep.all():
        logger.info(
            "Left out %d of %d rows without a chromosome, position or p-value",
            int((~keep).sum()),
            len(out),
        )
    out = out[keep]
    if out.empty:
        raise ValueError("No rows with a chromosome, a position and a p-value.")
    return out


# ---------------------------------------------------------------------------
# Labels
# ---------------------------------------------------------------------------

_MANY_LABELS = 50


def label_texts(values: pd.Series) -> pd.Series:
    """--labelcol as text, "" where there is no label (missing or blank)."""
    text = values.astype("string").str.strip().fillna("")
    return text.astype(object)


def pick_labels(data: pd.DataFrame, args) -> np.ndarray:
    """Rows to label: one per label text, chromosome and scan (panel, -g
    group, Miami half), at its strongest variant, so a gene name on every
    variant of a gene is drawn once."""
    text = data["_text"]
    has = (text != "").to_numpy()
    if not has.any():
        logger.info("--labelcol %s: no labels", args.labelcol)
        return has
    scan = [*(args.subgraphcol or []), *(args.groupcol or [])]
    if args.miami:
        scan.append("_half")
    rows = data[has].sort_values("_y", ascending=False, kind="stable")
    best = rows.drop_duplicates([*scan, "_chrom", "_text"])
    if len(best) < len(rows):
        logger.info(
            "--labelcol %s: %d labels, each at its strongest variant (%d more "
            "variants share a label)",
            args.labelcol, len(best), len(rows) - len(best),
        )  # fmt: skip
    if len(best) > _MANY_LABELS:
        logger.warning(
            "--labelcol %s: %d labels will crowd the plot; leave the column "
            "empty for the variants not to label",
            args.labelcol, len(best),
        )  # fmt: skip
    return data.index.isin(best.index)


def write_labels(data: pd.DataFrame, args) -> None:
    """The labelled variants on stdout as TSV, left to right: number (with
    --labelnumbers), panel, group and --miami columns, chromosome,
    position, label and Pval."""
    import sys

    rows = data[data["_labelled"]].sort_values(["_x", "_y"], ascending=[True, False])
    if rows.empty:
        return
    chrcol, poscol = data.attrs["gwas_columns"]
    key = pd.DataFrame(index=rows.index)
    if args.labelnumbers:
        key["number"] = rows["_number"]
    for col in [*(args.subgraphcol or []), *(args.groupcol or [])]:
        key[col] = rows[col]
    if args.miami:
        key[args.miami[0]] = rows[args.miami[0]]
    key[chrcol] = rows["_chrom"]
    key[poscol] = rows["_pos"].astype("int64")
    key[args.labelcol] = rows["_text"]
    key["Pval"] = [gwas.format_p(y) for y in rows["_y"]]
    key = key.loc[:, ~key.columns.duplicated()]
    key.to_csv(sys.stdout, sep="\t", index=False)


# ---------------------------------------------------------------------------
# Drawing
# ---------------------------------------------------------------------------


def _peak(y: np.ndarray, lines: list[float]) -> float:
    """Default top of the y axis: the highest point or line, plus 5 %."""
    return max([float(np.max(y)) if y.size else 1.0, *lines, 1.0]) * 1.05


def _ylimits(y: np.ndarray, lines: list[float], args) -> tuple[float, float]:
    lo, hi = 0.0, _peak(y, lines)
    if args.ylim is not None:
        lo = float_or(args.ylim[0], lo)
        hi = float_or(args.ylim[1], hi)
    return lo, hi


def float_or(s, fallback: float) -> float:
    try:
        return float(s)
    except (TypeError, ValueError):
        return fallback


def scatter_capped(ax, x, y, hi, args, colours=None, capmarker="^", **kw):
    """Points below *hi*, and triangles on the edge for those above it.

    *colours*: one colour per point (alternating chromosomes), or None to
    use kw["color"].  *capmarker*: "v" on a Miami plot's lower half, whose
    y axis points down.
    """
    over = y > hi
    size = args.markersize
    common = dict(alpha=args.alpha, linewidths=0, **kw)
    ax.scatter(
        x[~over], y[~over], s=size, rasterized=True,
        c=None if colours is None else colours[~over], **common,
    )  # fmt: skip
    if over.any():
        common.pop("label", None)
        common.pop("marker", None)  # the cap has its own: capmarker
        ax.scatter(
            x[over], np.full(over.sum(), hi), s=size * 4, marker=capmarker,
            clip_on=False, c=None if colours is None else colours[over], **common,
        )  # fmt: skip


def thin_points(x, y, args, groups=None) -> np.ndarray:
    """gwas.thin_mask on the y axis as drawn: with --logy, the grid is
    even on the symmetric-log scale, so a stretched linear part (a small T)
    is not left sparse.  Every point with p <= 0.01 is still kept."""
    if not args.thin:
        return np.ones(len(x), dtype=bool)
    keep_above = 2.0
    if args.logy is not None:
        from matplotlib.scale import SymmetricalLogTransform

        tf = SymmetricalLogTransform(10, args.logy, 1.0)
        y = tf.transform(np.asarray(y, dtype=float))
        keep_above = float(tf.transform(np.array([keep_above]))[0])
    return gwas.thin_mask(x, y, keep_above=keep_above, groups=groups)


def log_yaxis(ax, linthresh: float, lo: float, hi: float) -> None:
    """Symmetric-log y axis: linear up to *linthresh*, log10 above it.

    Ticks: a few on the linear part, then 1, 2, 5 times each power of ten
    (only the powers when that would crowd the axis).
    Labels as plain numbers.
    """
    from matplotlib.ticker import FuncFormatter, MaxNLocator, NullLocator

    ax.set_yscale("symlog", linthresh=linthresh, linscale=1.0)
    top = hi
    lin = MaxNLocator(nbins=3, steps=[1, 2, 2.5, 5, 10]).tick_values(0, linthresh)
    pos = {float(t) for t in lin if 0 <= t <= linthresh}
    k0 = int(np.floor(np.log10(linthresh)))
    k1 = int(np.ceil(np.log10(max(top, linthresh))))
    for mults in ((1, 2, 5), (1,)):
        log = {
            m * 10.0**k
            for k in range(k0, k1 + 1)
            for m in mults
            if linthresh < m * 10.0**k <= top
        }
        if len(log) <= 6:
            break
    pos |= log
    ax.set_yticks([t for t in sorted(pos) if lo <= t <= hi])
    ax.yaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))


def _draw(
    ax, data: pd.DataFrame, layout, args, groupcols=None, ylim=None, capmarker="^"
):
    """Draw one scan (or -g groups) on *ax*; return the axes for the title.

    With --miami, *ax* is split in two (_draw_miami).  *ylim*: (lo, hi)
    instead of the limits from the data and --ylim.
    """
    if args.miami and ylim is None:
        return _draw_miami(ax, data, layout, args)
    centres, labels, bounds = layout
    x = data["_x"].to_numpy()
    y = data["_y"].to_numpy()
    lines = [-np.log10(p) for p in (args.sig, args.suggestive) if p is not None]
    lo, hi = ylim if ylim is not None else _ylimits(y, lines, args)

    groups = None
    if groupcols:
        groups = data[groupcols].astype(str).agg("\t".join, axis=1).to_numpy()
    labelled = data["_labelled"].to_numpy()
    keep = thin_points(x, y, args, groups) | labelled
    if args.thin and (~keep).any():
        logger.info("Thinned %d of %d points (p > 0.01)", int((~keep).sum()), len(x))

    if groupcols:
        # with colours used for groups, grey bands tell the chromosomes apart
        pad = _gap(bounds)
        for i, (start, end) in enumerate(bounds):
            if i % 2:
                ax.axvspan(start - pad, end + pad, color=_BAND_COLOUR, lw=0, zorder=0)
        for n, (name, gdf) in enumerate(
            subgraph_groups(data[keep], groupcols, args.groupcolorder)
        ):
            label = make_grouplabel(name, groupcols, args.groupcolformat)
            colour = WONG_PALETTE[n % len(WONG_PALETTE)]
            scatter_capped(
                ax, gdf["_x"].to_numpy(), gdf["_y"].to_numpy(), hi, args,
                color=colour, label=label, zorder=2,
            )  # fmt: skip
        ax.legend(
            loc=tuple(args.legendloc) if args.legendloc else "best",
            title=args.legendtitle,
            markerscale=3,
        )
    else:
        colours = np.array(args.colors, dtype=object)[
            data["_cidx"].to_numpy() % len(args.colors)
        ]
        if args.sigcolor and args.sig is not None:
            colours[y >= -np.log10(args.sig)] = args.sigcolor
        scatter_capped(
            ax, x[keep], y[keep], hi, args, colours=colours[keep],
            capmarker=capmarker, zorder=2, label=args.legend,
        )  # fmt: skip
        if args.legend:
            ax.legend(loc=tuple(args.legendloc) if args.legendloc else "best")

    order = np.flatnonzero(labelled)
    for i in order[np.argsort(-y[order], kind="stable")]:  # strongest first
        text = data["_number"].iloc[i] if args.labelnumbers else data["_text"].iloc[i]
        point_label(
            ax, text, (x[i], min(y[i], hi)), below=capmarker == "v",
            bold=args.labelnumbers,
        )  # fmt: skip

    if args.sig is not None:
        ax.axhline(-np.log10(args.sig), color=_SIG_COLOUR, lw=0.8, ls="--", zorder=3)
    if args.suggestive is not None:
        ax.axhline(
            -np.log10(args.suggestive), color=_SUGGESTIVE_COLOUR, lw=0.8, ls=":",
            zorder=3,
        )  # fmt: skip

    ax.set_ylim(lo, hi)
    if args.logy is not None:
        log_yaxis(ax, args.logy, lo, hi)
    pad = _gap(bounds)
    ax.set_xlim(bounds[0][0] - pad, bounds[-1][1] + pad)
    ax.set_xticks(centres)
    ax.set_xticklabels(_tick_labels(labels, ax))
    ax.tick_params(axis="x", length=0)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_xlabel(args.xlabel if args.xlabel is not None else "Chromosome")
    ax.set_ylabel(args.ylabel if args.ylabel is not None else r"$-\log_{10}(p)$")
    return ax


# Space between a Miami plot's halves, for the chromosome numbers: in
# multiples of the tick-label font size
_MIAMI_GAP_EM = 2.2


def _draw_miami(ax, data: pd.DataFrame, layout, args):
    """Split *ax* into two scans, the lower one upside down, with the
    chromosome numbers in the gap between them; return the upper axes."""
    import matplotlib.pyplot as plt
    from matplotlib.scale import SymmetricalLogTransform

    upper_name, lower_name = args.miami_names
    halves = [data[data["_half"] == h] for h in (0, 1)]
    lines = [-np.log10(p) for p in (args.sig, args.suggestive) if p is not None]
    tops = [_peak(h["_y"].to_numpy(), lines) for h in halves]
    if args.ylim is not None:
        # signed: --ylim -20 40 caps the lower half at 20, the upper at 40
        tops[0] = float_or(args.ylim[1], tops[0])
        low = float_or(args.ylim[0], 0.0)
        if low > 0:
            raise ValueError(
                f"--ylim {args.ylim[0]} {args.ylim[1]} with --miami: the first "
                "value caps the lower half and must be negative (or 0 / "
                f"'none'), e.g. --ylim -{low:g} {args.ylim[1]}"
            )
        if low:
            tops[1] = abs(low)

    # heights in proportion, so both halves have the same scale
    if args.logy is not None:
        tf = SymmetricalLogTransform(10, args.logy, 1.0)
        ratios = [float(tf.transform(np.array([t]))[0]) for t in tops]
    else:
        ratios = tops

    fig = ax.figure
    spec = ax.get_subplotspec()
    ax.remove()
    panel_in = spec.get_position(fig).height * fig.get_figheight()
    font_pt = _font_pt(plt.rcParams["xtick.labelsize"])
    gap_in = _MIAMI_GAP_EM * font_pt / 72
    # hspace is in units of the mean axes height
    hspace = 2 * gap_in / max(panel_in - gap_in, 0.1)
    grid = spec.subgridspec(2, 1, height_ratios=ratios, hspace=hspace)
    upper = fig.add_subplot(grid[0])
    lower = fig.add_subplot(grid[1], sharex=upper)

    _draw(upper, halves[0], layout, args, ylim=(0.0, tops[0]))
    _draw(lower, halves[1], layout, args, ylim=(0.0, tops[1]), capmarker="v")

    # lower half upside down: 0 at the top, by the upper half's 0
    lower.set_ylim(tops[1], 0.0)
    lower.spines[["bottom", "right"]].set_visible(False)
    lower.spines["top"].set_visible(True)
    lower.tick_params(axis="x", labelbottom=False)
    # chromosome numbers in the middle of the gap.  The gap is hspace mean
    # axes heights, and the upper half 2 r0 / (r0 + r1) of one, whatever
    # size the layout gives them, so its middle is a fixed upper-axes y
    from matplotlib.transforms import blended_transform_factory

    middle = -hspace * sum(ratios) / (4 * ratios[0])
    upper.tick_params(axis="x", labelbottom=False)
    to_gap = blended_transform_factory(upper.transData, upper.transAxes)
    for x, label in zip(layout[0], _tick_labels(layout[1], upper), strict=True):
        upper.text(
            x, middle, label, transform=to_gap, ha="center", va="center_baseline",
            fontsize=font_pt, clip_on=False,
        )  # fmt: skip
    upper.set_xlabel("")
    lower.set_xlabel(args.xlabel or "")
    for half, name, (y, va) in (
        (upper, upper_name, (0.98, "top")),
        (lower, lower_name, (0.02, "bottom")),
    ):
        half.text(0.01, y, name, transform=half.transAxes, ha="left", va=va)
    return upper


def _font_pt(size) -> float:
    """A matplotlib font size (points or a name like "medium") in points."""
    from matplotlib.font_manager import FontProperties

    return FontProperties(size=size).get_size_in_points()


def miami_halves(data: pd.DataFrame, spec: list[str]) -> tuple[pd.DataFrame, list]:
    """Add _half (0 for the upper scan, 1 for the lower) from --miami COL [UPPER LOWER].

    With COL alone it must hold exactly two values, the first one in the
    table drawn above; with UPPER and LOWER, rows with other values are
    left out.
    """
    col, *names = spec
    check_cols(data, [col], "--miami")
    if len(names) not in (0, 2):
        raise ValueError(
            "--miami takes a column, or a column and the two values to draw "
            f"(above, below), not {len(spec)} arguments."
        )
    values = data[col].astype(str)
    if names:
        found = set(values)
        missing = [n for n in names if n not in found]
        if missing:
            raise ValueError(
                f"--miami: {missing} not in column {col!r}; it holds "
                f"{sorted(found)[:10]}"
            )
        if names[0] == names[1]:
            raise ValueError("--miami: the two values must differ.")
    else:
        names = list(pd.unique(values))
        if len(names) != 2:
            raise ValueError(
                f"--miami: column {col!r} holds {len(names)} values, not 2; "
                f"name the two to draw: --miami {col} UPPER LOWER"
            )
    keep = values.isin(names).to_numpy()
    if not keep.all():
        logger.info("--miami: left out %d rows of other values", int((~keep).sum()))
    out = data[keep].copy()
    out["_half"] = (values[keep] == names[1]).astype(int).to_numpy()
    return out, names


def _gap(bounds) -> float:
    """Half the space between two chromosomes (or 0.5 % of the axis)."""
    if len(bounds) > 1:
        return (bounds[1][0] - bounds[0][1]) / 2
    return max(bounds[0][1] - bounds[0][0], 1.0) * 0.005


def _tick_labels(labels: list[str], ax) -> list[str]:
    """Every chromosome, or every other one when they'd crowd a narrow axes."""
    width_in = ax.get_position().width * ax.figure.get_figwidth()
    if len(labels) <= 1.5 * width_in * 2:
        return labels
    return [c if i % 2 == 0 or not c.isdigit() else "" for i, c in enumerate(labels)]


# ---------------------------------------------------------------------------
# Command
# ---------------------------------------------------------------------------


class ManhattanCommand(BaseCommand):
    name = "manhattan"
    help = "Manhattan plot: -log10(p) along the genome (Chr, pos, Pval)."

    def add_arguments(self, parser: argparse.ArgumentParser) -> None:
        parser.formatter_class = argparse.RawDescriptionHelpFormatter
        parser.epilog = _EPILOG

        self.add_read_arguments(parser)
        add_gwas_column_arguments(parser)

        g = parser.add_argument_group("manhattan")
        g.add_argument(
            "--sig",
            type=_threshold,
            default=5e-8,
            metavar="P|none",
            help="Genome-wide significance line, as a p-value (default: 5e-8).",
        )
        g.add_argument(
            "--suggestive",
            type=_threshold,
            default=1e-5,
            metavar="P|none",
            help="Suggestive line, as a p-value (default: 1e-5).",
        )
        g.add_argument(
            "--miami",
            nargs="+",
            metavar="COL",
            help="Two scans in one plot, the second upside down under the first "
            "(a Miami plot): --miami COL [UPPER LOWER].  COL alone must hold two "
            "values, the first drawn above; or name the two to draw.",
        )
        g.add_argument(
            "--logy",
            nargs="?",
            type=float,
            const=10.0,
            metavar="T",
            help="Log scale above -log10(p) = T, linear below it (default T: 10), "
            "so a peak of 300 and one of 10 both show.",
        )
        g.add_argument(
            "--no-thin",
            dest="thin",
            action="store_false",
            help="Draw every point (default: thin points with p > 0.01).",
        )
        g.add_argument(
            "--sigcolor",
            metavar="COLOUR",
            help="Colour for points past the --sig line (default: the "
            "chromosome colours; not with -g).",
        )
        g.add_argument(
            "--colors",
            nargs="+",
            default=list(_CHROM_COLOURS),
            metavar="COLOUR",
            help="Colours that alternate along the chromosomes "
            "(default: dark and light blue).",
        )
        g.add_argument(
            "--labelcol",
            metavar="COL",
            help="Label the variants with text in this column (empty: no "
            "label); a text is drawn once per chromosome and scan, at its "
            "strongest variant.  The labelled variants go to stdout as TSV.",
        )
        g.add_argument(
            "--labelnumbers",
            action="store_true",
            help="With --labelcol: label with numbers, 1, 2, ... left to "
            "right, and add them to the table on stdout, as the key for a "
            "caption.",
        )
        g.add_argument(
            "--markersize",
            type=float,
            default=4.0,
            metavar="S",
            help="Point area in pt² (default: 4).",
        )
        g.add_argument(
            "--alpha",
            type=float,
            default=1.0,
            metavar="A",
            help="Point opacity, 0-1 (default: 1).",
        )

        a = parser.add_argument_group("axes")
        a.add_argument("-xl", "--xlabel", metavar="TEXT", help="X-axis label.")
        a.add_argument("-yl", "--ylabel", metavar="TEXT", help="Y-axis label.")
        a.add_argument(
            "-ym",
            "--ylim",
            nargs=2,
            metavar=("LO", "HI"),
            help="Y-axis limits in -log10(p); points above HI are drawn as "
            "triangles on the top edge.  With --miami the lower half is "
            "negative: --ylim -30 30.",
        )

        add_figure_arguments(parser)
        add_group_arguments(parser)
        add_legend_arguments(parser)

    def execute(self, args: argparse.Namespace) -> None:
        df = io.read(args, columns=gwas_columns(args, position=True))
        check_cols(df, args.groupcol, "-g/--groupcol")
        check_cols(df, args.subgraphcol, "--subgraphcol")
        if args.labelcol:
            check_cols(df, [args.labelcol], "--labelcol")
        elif args.labelnumbers:
            raise ValueError("--labelnumbers needs --labelcol.")
        if args.miami and args.groupcol:
            raise ValueError("--miami and -g/--groupcol can't be combined.")
        if args.logy is not None and args.logy <= 0:
            raise ValueError(f"--logy must be above 0, not {args.logy:g}.")
        args.default_size = "12x6" if args.miami else "12x4"
        data = gwas_table(df, args)
        if args.miami:
            data, args.miami_names = miami_halves(data, args.miami)

        x, centres, labels, bounds = gwas.genome_positions(data["_chrom"], data["_pos"])
        data["_x"] = x
        data["_cidx"], _ = gwas.chrom_index(data["_chrom"])
        layout = (centres, labels, bounds)
        if args.labelcol:
            data["_text"] = label_texts(data[args.labelcol])
            data["_labelled"] = pick_labels(data, args)
            # one number per position, left to right
            at = np.sort(np.unique(data.loc[data["_labelled"], "_x"]))
            number = {x: str(n) for n, x in enumerate(at, start=1)}
            data["_number"] = data["_x"].map(number).astype(object).fillna("")
        else:
            data["_labelled"] = False

        if args.file:
            import matplotlib

            matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        if args.usetex:
            plt.rc("text", usetex=True)
        apply_style(args)

        if args.subgraphcol is not None:
            groups = subgraph_groups(data, args.subgraphcol, args.subgraphorder)
            nrows, ncols = subgraph_layout(len(groups), args.ncols or 1)
            fig, axes = make_figure(args, nrows=nrows, ncols=ncols)
            for idx, (name, gdf) in enumerate(groups):
                ax = axes[idx // ncols][idx % ncols]
                _draw(ax, gdf, layout, args, args.groupcol).set_title(
                    make_grouplabel(name, args.subgraphcol, args.subgraphformat)
                )
            for idx in range(len(groups), nrows * ncols):
                axes[idx // ncols][idx % ncols].set_visible(False)
            if args.title:
                fig.suptitle(args.title)
        else:
            fig, axes = make_figure(args)
            _draw(axes[0][0], data, layout, args, args.groupcol).set_title(
                args.title or ""
            )
        fig.tight_layout()
        if args.labelcol:
            for ax in fig.axes:
                place_point_labels(fig, ax)
            write_labels(data, args)
        save_or_show(fig, args)
