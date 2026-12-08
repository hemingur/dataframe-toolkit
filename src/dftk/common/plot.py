"""
dftk.common.plot — shared matplotlib infrastructure for dftk plot commands.

All plot commands (scat, line, hist) import from here for:
  - Figure / axes creation with publication-quality defaults
  - Font size presets (publication / screen / presentation)
  - Figure size presets (single / double / full column, or explicit WxH)
  - Colourblind-friendly default palette (Wong 2011)
  - Shared argument groups for argparse
  - Axis limit helpers
  - Save-or-show helper

Font size hierarchy
-------------------
Each preset maps three semantic roles to point sizes:

  small   → tick label numbers on axes
  medium  → axis labels, legend text
  large   → figure title, legend title

Presets:

  publication   6 / 8 / 9 pt   (Nature / Science figure standards)
  screen        9 / 11 / 13 pt  (default — readable on screen)
  presentation  12 / 14 / 16 pt (slides)

Figure size presets (width × auto-height at golden ratio)
----------------------------------------------------------
  single   3.50" × 2.16"   Nature single column  (89 mm)
  double   7.20" × 4.45"   Nature double column  (183 mm)
  full     7.20" × 4.45"   alias for double
  WxH      explicit inches, e.g. "5x3.5"
  default: 5x3.5

Colour palette
--------------
Wong (2011) colourblind-safe 8-colour palette, also print-safe in greyscale.
"""

from __future__ import annotations

import argparse
import logging
import math

import matplotlib
import matplotlib.ticker as ticker
import numpy as np
import pandas as pd

# matplotlib.pyplot is imported lazily (inside functions) so that
# matplotlib.use() can be called in execute() before pyplot initialises
# the backend.  Never add "import matplotlib.pyplot as plt" at module level.

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Colourblind-safe palette — Wong (2011) Nature Methods
# ---------------------------------------------------------------------------

WONG_PALETTE = [
    "#E69F00",  # orange
    "#56B4E9",  # sky blue
    "#009E73",  # bluish green
    "#F0E442",  # yellow
    "#0072B2",  # blue
    "#D55E00",  # vermilion
    "#CC79A7",  # reddish purple
    "#000000",  # black
]

# ---------------------------------------------------------------------------
# Font size presets
# ---------------------------------------------------------------------------

_FONT_PRESETS: dict[str, tuple[int, int, int]] = {
    #                  small  medium  large
    "publication": (6, 8, 9),
    "screen": (9, 11, 13),
    "presentation": (12, 14, 16),
}
_DEFAULT_FONTSIZE = "screen"

# ---------------------------------------------------------------------------
# Figure size presets  (width_inches, height_inches)
# ---------------------------------------------------------------------------

_GOLDEN = (1 + math.sqrt(5)) / 2  # ≈ 1.618


def _auto_height(w: float) -> float:
    return round(w / _GOLDEN, 2)


_SIZE_PRESETS: dict[str, tuple[float, float]] = {
    "single": (3.50, _auto_height(3.50)),
    "double": (7.20, _auto_height(7.20)),
    "full": (7.20, _auto_height(7.20)),
}
_DEFAULT_SIZE = "10x6"


def parse_figsize(size_str: str) -> tuple[float, float]:
    """Parse --size argument into (width, height) inches."""
    if size_str in _SIZE_PRESETS:
        return _SIZE_PRESETS[size_str]
    try:
        w_str, h_str = size_str.lower().split("x")
        return float(w_str), float(h_str)
    except (ValueError, AttributeError):
        logger.warning("Cannot parse --size %r; using default 5x3.5", size_str)
        return 5.0, 3.5


# ---------------------------------------------------------------------------
# rcParams application
# ---------------------------------------------------------------------------


def apply_style(args: argparse.Namespace) -> None:
    """
    Apply font sizes, palette, and optional user stylesheets to rcParams.
    Call once before creating the figure.
    """
    import matplotlib.pyplot as plt

    preset = getattr(args, "fontsize", _DEFAULT_FONTSIZE)
    if preset not in _FONT_PRESETS:
        logger.warning("Unknown --fontsize %r; using 'screen'", preset)
        preset = "screen"

    small, medium, large = _FONT_PRESETS[preset]

    matplotlib.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "xtick.labelsize": small,
            "ytick.labelsize": small,
            "axes.labelsize": medium,
            "legend.fontsize": medium,
            "axes.titlesize": large,
            "legend.title_fontsize": large,
            "figure.dpi": 100,
            "savefig.dpi": 300,
            "axes.prop_cycle": matplotlib.cycler(color=WONG_PALETTE),
        }
    )

    # Optional user stylesheets (applied after our base to allow overrides)
    styles = getattr(args, "styles", None) or []
    valid = [s for s in styles if s in plt.style.available]
    if valid:
        plt.style.use(valid)
        # Re-enforce tick visibility which some styles suppress
        matplotlib.rcParams["xtick.bottom"] = True
        matplotlib.rcParams["ytick.left"] = True


# ---------------------------------------------------------------------------
# Figure / axes creation
# ---------------------------------------------------------------------------

_MAX_SCREEN_W = 16.0  # inches — cap for interactive multi-panel figures
_MAX_SCREEN_H = 10.0


def make_figure(
    args: argparse.Namespace,
    nrows: int = 1,
    ncols: int = 1,
) -> tuple[matplotlib.figure.Figure, np.ndarray]:
    """
    Create a figure with nrows × ncols axes.

    Returns (fig, axes) where axes is always a 2-D numpy array of shape
    (nrows, ncols) for uniform indexing even when nrows=ncols=1.

    --size, when given (a preset or WxH), is the whole figure, exactly: the
    panels share it.  Without it, the command's default size
    (``args.default_size``, else _DEFAULT_SIZE) is the size of one panel, and
    the figure grows with the grid up to _MAX_SCREEN_W × _MAX_SCREEN_H.
    """
    import matplotlib.pyplot as plt

    w_total, h_total = figure_size(args, nrows, ncols)
    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(w_total, h_total),
        squeeze=False,
    )
    return fig, axes


def figure_size(
    args: argparse.Namespace, nrows: int = 1, ncols: int = 1
) -> tuple[float, float]:
    """(width, height) in inches of a figure of nrows × ncols panels; see
    make_figure."""
    given = getattr(args, "size", None)
    if given is not None:
        return parse_figsize(given)
    w, h = parse_figsize(getattr(args, "default_size", None) or _DEFAULT_SIZE)
    return min(w * ncols, _MAX_SCREEN_W), min(h * nrows, _MAX_SCREEN_H)


# ---------------------------------------------------------------------------
# Subplot grid for --subgraphcol
# ---------------------------------------------------------------------------


def subgraph_layout(n_groups: int, ncols_hint: int | None = None) -> tuple[int, int]:
    """Return (nrows, ncols) for a grid of n_groups subplots."""
    if ncols_hint is not None:
        ncols = max(1, ncols_hint)
    else:
        ncols = min(n_groups, 3)  # default: at most 3 columns
    nrows = math.ceil(n_groups / ncols)
    return nrows, ncols


def group_colours(
    df: pd.DataFrame, cols: list[str] | None, order: list[str] | None = None
) -> dict:
    """One colour per -g group, from the whole table, so a group keeps its
    colour in every --subgraphcol panel (each panel's own colour cycle would
    give it the colour of whatever came first there).  Keys are the groupby
    keys subgraph_groups gives; colours from the current style's cycle."""
    import matplotlib.pyplot as plt

    if not cols:
        return {}
    cycle = plt.rcParams["axes.prop_cycle"].by_key().get("color") or ["C0"]
    return {
        key: cycle[i % len(cycle)]
        for i, (key, _) in enumerate(subgraph_groups(df, cols, order))
    }


def subgraph_groups(
    df: pd.DataFrame,
    cols: list[str],
    order: list[str] | None = None,
) -> list[tuple]:
    """Return list of (key, subdf) pairs from df.groupby(cols).

    If *order* is given the panels are sorted to match it; values not listed
    appear at the end in their original groupby order.
    """
    groups = list(df.groupby(cols))
    if order:
        rank = {v: i for i, v in enumerate(order)}
        n = len(order)

        def _rank(g):
            key = g[0]
            # groupby with a list always returns tuple keys; unwrap single-col case
            if isinstance(key, tuple) and len(key) == 1:
                key = key[0]
            return rank.get(str(key), n)

        groups.sort(key=_rank)
    return groups


# ---------------------------------------------------------------------------
# Axis helpers
# ---------------------------------------------------------------------------


def _to_float(s: str, fallback: float) -> float:
    try:
        return float(s)
    except (TypeError, ValueError):
        return fallback


def _collect_visible_y(
    ax: matplotlib.axes.Axes, xmin: float, xmax: float
) -> np.ndarray | None:
    """Gather y-values of all plotted artists whose x falls within [xmin, xmax].

    Covers Line2D (line plots, KDE curves, errorbar caps), PathCollection
    (scatter offsets), LineCollection (errorbar whiskers), and Rectangle
    patches (histogram bars) — every artist type dftk's plot commands emit.
    """
    ys = []

    for line in ax.get_lines():
        x = np.asarray(line.get_xdata(orig=False), dtype=float)
        y = np.asarray(line.get_ydata(orig=False), dtype=float)
        mask = (x >= xmin) & (x <= xmax) & np.isfinite(y)
        if mask.any():
            ys.append(y[mask])

    for coll in ax.collections:
        offsets = coll.get_offsets()
        if offsets is not None and len(offsets):
            arr = np.asarray(offsets, dtype=float)
            x, y = arr[:, 0], arr[:, 1]
            mask = (x >= xmin) & (x <= xmax) & np.isfinite(y)
            if mask.any():
                ys.append(y[mask])
        elif hasattr(coll, "get_segments"):
            for seg in coll.get_segments():
                seg = np.asarray(seg, dtype=float)
                if seg.size == 0:
                    continue
                x, y = seg[:, 0], seg[:, 1]
                if np.any((x >= xmin) & (x <= xmax)):
                    finite_y = y[np.isfinite(y)]
                    if finite_y.size:
                        ys.append(finite_y)

    for patch in ax.patches:
        try:
            x0, width = patch.get_x(), patch.get_width()
            y0, height = patch.get_y(), patch.get_height()
        except AttributeError:
            continue
        lo, hi = (x0, x0 + width) if width >= 0 else (x0 + width, x0)
        if hi < xmin or lo > xmax:
            continue
        ys.append(np.array([y0, y0 + height], dtype=float))

    if not ys:
        return None
    return np.concatenate(ys)


def _rescale_y_to_visible(ax: matplotlib.axes.Axes, xmin: float, xmax: float) -> None:
    """Recompute y-limits from data visible within [xmin, xmax], with a 5% pad."""
    visible_y = _collect_visible_y(ax, xmin, xmax)
    if visible_y is None or visible_y.size == 0:
        return
    y0, y1 = visible_y.min(), visible_y.max()
    if y0 == y1:
        pad = abs(y0) * 0.05 or 0.5
    else:
        pad = (y1 - y0) * 0.05
    ax.set_ylim(y0 - pad, y1 + pad)


def apply_limits(ax: matplotlib.axes.Axes, args: argparse.Namespace) -> None:
    """Apply --xlim / --ylim / --logx / --logy / --xmargin / --ymargin.

    When --xlim narrows the view, matplotlib's autoscaled y-limits still
    reflect the *full* dataset — they were fixed when the data was plotted,
    before the x range was restricted. Unless --ylim pins the y-axis
    explicitly, recompute it from only the data now visible within --xlim.
    """
    xlim = getattr(args, "xlim", None)
    ylim = getattr(args, "ylim", None)
    logx = getattr(args, "logx", False)
    logy = getattr(args, "logy", False)
    xmargin = getattr(args, "xmargin", False)
    ymargin = getattr(args, "ymargin", False)

    if logx:
        ax.set_xscale("log")
    if logy:
        ax.set_yscale("log")

    if xlim is not None:
        xmin, xmax = ax.get_xlim()
        xmin, xmax = _to_float(xlim[0], xmin), _to_float(xlim[1], xmax)
        ax.set_xlim(xmin, xmax)
        if ylim is None:
            _rescale_y_to_visible(ax, xmin, xmax)

    if xmargin:
        xmin, xmax = ax.get_xlim()
        r = xmax - xmin
        ax.set_xlim(xmin - 0.01 * r, xmax + 0.01 * r)
    if ymargin:
        ymin, ymax = ax.get_ylim()
        r = ymax - ymin
        ax.set_ylim(ymin - 0.01 * r, ymax + 0.01 * r)

    if ylim is not None:
        ymin, ymax = ax.get_ylim()
        ax.set_ylim(
            _to_float(ylim[0], ymin),
            _to_float(ylim[1], ymax),
        )


def refline(value: str) -> tuple[float, str | None]:
    """--vline / --hline value: a number, or NUMBER:LABEL."""
    number, _, label = value.partition(":")
    try:
        x = float(number)
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"expected a number or NUMBER:LABEL, not {value!r}"
        ) from None
    return x, (label or None)


_REFLINE_COLOUR = "0.35"


def apply_reflines(ax: matplotlib.axes.Axes, args: argparse.Namespace) -> None:
    """Draw --vline / --hline: dashed grey lines, each with its label (if
    any) along it, inside the axes.  Call before the axis limits are set,
    so the lines are in view unless --xlim / --ylim leave them out."""
    from matplotlib.transforms import blended_transform_factory

    for x, label in getattr(args, "vline", None) or []:
        ax.axvline(x, color=_REFLINE_COLOUR, ls="--", lw=0.9, zorder=1.5)
        if label:
            ax.text(
                x,
                0.98,
                f" {label}",
                rotation=90,
                va="top",
                ha="right",
                fontsize="small",
                color=_REFLINE_COLOUR,
                transform=blended_transform_factory(ax.transData, ax.transAxes),
            )
    for y, label in getattr(args, "hline", None) or []:
        ax.axhline(y, color=_REFLINE_COLOUR, ls="--", lw=0.9, zorder=1.5)
        if label:
            ax.text(
                0.99,
                y,
                f"{label} ",
                va="bottom",
                ha="right",
                fontsize="small",
                color=_REFLINE_COLOUR,
                transform=blended_transform_factory(ax.transAxes, ax.transData),
            )


def abline(value: str) -> tuple[float, float, str | None]:
    """--abline value: INTERCEPT:SLOPE, or INTERCEPT:SLOPE:LABEL."""
    a, sep, rest = value.partition(":")
    b, _, label = rest.partition(":")
    try:
        if not sep:
            raise ValueError
        return float(a), float(b), (label or None)
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"expected INTERCEPT:SLOPE[:LABEL], not {value!r}"
        ) from None


class _AblineAction(argparse.Action):
    """--abline may be given more than once (a negative intercept needs
    --abline=-1:2, one line per option); bare --abline adds y = x."""

    def __call__(self, parser, namespace, values, option_string=None):
        lines = list(getattr(namespace, self.dest, None) or [])
        lines += values or [(0.0, 1.0, None)]
        setattr(namespace, self.dest, lines)


def apply_ablines(ax: matplotlib.axes.Axes, args: argparse.Namespace) -> None:
    """Draw --abline lines y = a + b*x across the whole panel, in the style of
    --vline / --hline.  Call after apply_limits: the line is drawn over the
    final x range and leaves the limits as they are, so it never zooms the
    plot out.  On a log axis the line is a curve, drawn point by point."""
    lines = getattr(args, "abline", None)
    if not lines:
        return
    import numpy as np

    xlim, ylim = ax.get_xlim(), ax.get_ylim()
    logx = ax.get_xscale() == "log"
    x = np.geomspace(*xlim, 512) if logx else np.linspace(*xlim, 512)
    lo, hi = sorted(ylim)
    for a, b, label in lines:
        y = a + b * x
        ax.plot(x, y, color=_REFLINE_COLOUR, ls="--", lw=0.9, zorder=1.5)
        if label:
            # at the right-most point inside the panel, along the line
            inside = np.flatnonzero((y > lo) & (y < hi))
            if len(inside):
                i = max(inside[0], inside[-1] - 10)
                ax.text(
                    x[i],
                    y[i],
                    f"{label} ",
                    ha="right",
                    va="bottom",
                    fontsize="small",
                    color=_REFLINE_COLOUR,
                    rotation=float(np.degrees(np.arctan(b))),
                    rotation_mode="anchor",
                    transform_rotates_text=True,
                )
    ax.set_xlim(xlim)
    ax.set_ylim(ylim)


def add_refline_arguments(
    parser: argparse.ArgumentParser,
    vertical: bool = True,
    horizontal: bool = True,
    sloped: bool = False,
) -> None:
    """Add --vline / --hline (reference lines with optional labels), and
    --abline with *sloped* (plots with a numeric x and y: scat, line)."""
    g = parser.add_argument_group("reference lines")
    if sloped:
        g.add_argument(
            "--abline",
            nargs="*",
            type=abline,
            action=_AblineAction,
            default=None,
            metavar="A:B[:LABEL]",
            help="Dashed line(s) y = A + B*x (intercept, then slope, as in "
            "R's abline), across the whole panel, labelled if :LABEL is "
            "given.  Bare --abline is the identity line y = x (0:1).  A "
            "negative intercept needs =: --abline=-1:2.  Repeatable.",
        )
    if vertical:
        g.add_argument(
            "--vline",
            nargs="+",
            type=refline,
            default=[],
            metavar="X[:LABEL]",
            help="Vertical dashed line(s) at X, labelled if :LABEL is given "
            "(e.g. --vline 412:carriers).",
        )
    if horizontal:
        g.add_argument(
            "--hline",
            nargs="+",
            type=refline,
            default=[],
            metavar="Y[:LABEL]",
            help="Horizontal dashed line(s) at Y, labelled if :LABEL is given.",
        )


def apply_ticks(ax: matplotlib.axes.Axes, args: argparse.Namespace) -> None:
    """Apply --xticks / --yticks major/minor locators."""
    xticks = getattr(args, "xticks", None)
    yticks = getattr(args, "yticks", None)
    if xticks is not None:
        ax.xaxis.set_major_locator(ticker.MultipleLocator(xticks[0]))
        ax.xaxis.set_minor_locator(ticker.MultipleLocator(xticks[1]))
    if yticks is not None:
        ax.yaxis.set_major_locator(ticker.MultipleLocator(yticks[0]))
        ax.yaxis.set_minor_locator(ticker.MultipleLocator(yticks[1]))


def apply_labels(
    ax: matplotlib.axes.Axes,
    args: argparse.Namespace,
    default_xlabel: str = "",
    default_ylabel: str = "",
) -> None:
    """Apply title, xlabel, ylabel, defaulting to column names."""
    xlabel = getattr(args, "xlabel", None) or default_xlabel
    ylabel = getattr(args, "ylabel", None) or default_ylabel
    title = getattr(args, "title", "") or ""
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)


# ---------------------------------------------------------------------------
# Group label
# ---------------------------------------------------------------------------


def make_grouplabel(
    groupname,
    groupcols: list[str] | None = None,
    fmt: str | None = None,
) -> str:
    """Format a groupby key as a legend label or subplot title.

    Default: value(s) only, joined by "  " for multi-column groups.
    With *fmt*: an f-string template where column names are the placeholders,
    e.g. ``"{treatment} ({dose} mg)"`` for groupcols=["treatment", "dose"].
    """
    if isinstance(groupname, tuple):
        vals = dict(zip(groupcols or [], groupname, strict=False)) if groupcols else {}
    else:
        vals = {groupcols[0]: groupname} if groupcols else {}

    if fmt:
        try:
            return fmt.format(**vals)
        except KeyError:
            pass  # fall through to default if template references unknown key

    if isinstance(groupname, tuple):
        return "  ".join(str(v) for v in groupname)
    return str(groupname)


# ---------------------------------------------------------------------------
# Point labels (manhattan, phewas)
# ---------------------------------------------------------------------------

_LABEL_GID = "dftk-point-label"


def point_label(ax, text: str, xy, below: bool = False, bold: bool = False):
    """Label a point: right of it, above it (*below*: under it, for a
    Miami plot's lower half).  place_point_labels moves it later."""
    return ax.annotate(
        text,
        xy,
        xytext=(4, -4 if below else 4),
        textcoords="offset points",
        ha="left",
        va="top" if below else "bottom",
        fontsize="small",
        fontweight="bold" if bold else "normal",
        zorder=5,
        annotation_clip=False,
        gid=_LABEL_GID,
    )


def place_point_labels(fig, ax) -> None:
    """Fit the point_label texts of *ax*, once the layout is final.

    A label that runs past the right edge of the axes goes to the left of
    its point, right-justified (unless that runs further past the left
    edge).  Then labels that overlap one placed before them move down
    until they don't, so the strongest hits, labelled first, stay put; a
    label moved more than 1.5 times its height gets a thin line to its point.
    """
    renderer = fig.canvas.get_renderer()
    edge = ax.get_window_extent(renderer)
    texts = [t for t in ax.texts if t.get_gid() == _LABEL_GID]
    for text in texts:
        right = text.get_window_extent(renderer).x1 - edge.x1
        if right <= 0:
            continue
        dx, dy = text.xyann
        text.set_ha("right")
        text.xyann = (-dx, dy)
        if edge.x0 - text.get_window_extent(renderer).x0 > right:
            text.set_ha("left")
            text.xyann = (dx, dy)
    placed = []
    for text in texts:
        start = text.xyann[1]
        for _ in range(40):
            box = text.get_window_extent(renderer)
            if not any(box.overlaps(p) for p in placed):
                break
            dx, dy = text.xyann
            text.xyann = (dx, dy - box.height * 72 / fig.dpi * 0.5)
        box = text.get_window_extent(renderer)
        placed.append(box)
        if abs(text.xyann[1] - start) > 1.5 * box.height * 72 / fig.dpi:
            _add_leader_line(ax, text)


def _add_leader_line(ax, text) -> None:
    """Redraw a point label that was moved away from its point with a thin
    line to the point."""
    ax.annotate(
        text.get_text(),
        text.xy,
        xytext=text.xyann,
        textcoords="offset points",
        ha=text.get_ha(),
        va=text.get_va(),
        fontsize=text.get_fontsize(),
        fontweight=text.get_fontweight(),
        zorder=text.get_zorder(),
        annotation_clip=False,
        gid=_LABEL_GID,
        arrowprops=dict(arrowstyle="-", lw=0.6, color="0.45", shrinkA=0, shrinkB=2),
    )
    text.remove()


# ---------------------------------------------------------------------------
# Save / show
# ---------------------------------------------------------------------------


def save_or_show(fig: matplotlib.figure.Figure, args: argparse.Namespace) -> None:
    """Save figure to --file (300 dpi) or display interactively."""
    import matplotlib.pyplot as plt

    outfile = getattr(args, "file", None)
    if outfile:
        fig.savefig(outfile, bbox_inches="tight", dpi=300)
        logger.info("Saved figure to %s", outfile)
    else:
        backend = matplotlib.get_backend().lower()
        if backend in ("agg", "cairo", "pdf", "ps", "svg", "pgf"):
            import sys

            print(
                f"Warning: no interactive display (backend: {backend}). "
                "Use -f/--file to save the figure to a file.",
                file=sys.stderr,
            )
        else:
            plt.show()
    plt.close(fig)


# ---------------------------------------------------------------------------
# Shared argparse argument groups
# ---------------------------------------------------------------------------


def add_xy_arguments(parser: argparse.ArgumentParser) -> None:
    """Add x/y column, label, limit, log-scale, margin, tick args."""
    g = parser.add_argument_group("axes")
    g.add_argument("-x", "--xcol", metavar="COL", help="X-axis column.")
    g.add_argument("-y", "--ycol", metavar="COL", help="Y-axis column.")
    g.add_argument(
        "-xl",
        "--xlabel",
        metavar="TEXT",
        default=None,
        help="X-axis label (default: column name).",
    )
    g.add_argument(
        "-yl",
        "--ylabel",
        metavar="TEXT",
        default=None,
        help="Y-axis label (default: column name).",
    )
    g.add_argument(
        "-xm",
        "--xlim",
        nargs=2,
        metavar=("LO", "HI"),
        default=None,
        help="X-axis limits.",
    )
    g.add_argument(
        "-ym",
        "--ylim",
        nargs=2,
        metavar=("LO", "HI"),
        default=None,
        help="Y-axis limits.",
    )
    g.add_argument("-lx", "--logx", action="store_true", help="Logarithmic x axis.")
    g.add_argument("-ly", "--logy", action="store_true", help="Logarithmic y axis.")
    g.add_argument(
        "--xmargin", action="store_true", help="Add 1 %% margin to x limits."
    )
    g.add_argument(
        "--ymargin", action="store_true", help="Add 1 %% margin to y limits."
    )
    g.add_argument(
        "-xt",
        "--xticks",
        nargs=2,
        type=float,
        metavar=("MAJOR", "MINOR"),
        default=None,
        help="X-axis major and minor tick spacing.",
    )
    g.add_argument(
        "-yt",
        "--yticks",
        nargs=2,
        type=float,
        metavar=("MAJOR", "MINOR"),
        default=None,
        help="Y-axis major and minor tick spacing.",
    )


def add_figure_arguments(parser: argparse.ArgumentParser) -> None:
    """Add figure-level args: title, size, fontsize, styles, file."""
    g = parser.add_argument_group("figure")
    g.add_argument("-t", "--title", default="", metavar="TEXT", help="Figure title.")
    g.add_argument(
        "--size",
        default=None,
        metavar="PRESET|WxH",
        help='Size of the whole figure, panels included: single (3.5" '
        'journal column), double (7.2"), or WxH in inches (default: '
        "a size per panel, growing with the panels up to "
        f"{_MAX_SCREEN_W:g}x{_MAX_SCREEN_H:g}).",
    )
    g.add_argument(
        "--fontsize",
        choices=list(_FONT_PRESETS),
        default=_DEFAULT_FONTSIZE,
        help="Font size preset (default: screen). "
        "small=tick labels, medium=axis labels/legend, "
        "large=title/legend title.",
    )
    g.add_argument(
        "--styles",
        nargs="*",
        metavar="STYLE",
        default=None,
        help="Matplotlib stylesheets to apply (e.g. seaborn-v0_8).",
    )
    g.add_argument(
        "-f",
        "--file",
        default=None,
        metavar="PATH",
        help="Save figure to file instead of displaying it. "
        "Format inferred from extension (.png, .pdf, .svg, …).",
    )
    g.add_argument(
        "--usetex",
        action="store_true",
        help="Render text with LaTeX (requires a TeX installation).",
    )


def add_group_arguments(parser: argparse.ArgumentParser) -> None:
    """Add --groupcol and --subgraphcol."""
    g = parser.add_argument_group("grouping")
    g.add_argument(
        "-g",
        "--groupcol",
        nargs="+",
        default=None,
        metavar="COL",
        help="Colour-code by this column (one series per value).",
    )
    g.add_argument(
        "--groupcolorder",
        nargs="+",
        default=None,
        metavar="VAL",
        help="Series order for --groupcol (e.g. control treated …). "
        "Values not listed appear last in their original order.",
    )
    g.add_argument(
        "--subgraphcol",
        nargs="+",
        default=None,
        metavar="COL",
        help="Split into a subplot grid by this column.",
    )
    g.add_argument(
        "--groupcolformat",
        default=None,
        metavar="TEMPLATE",
        help="Legend label template for --groupcol. "
        "Use {colname} placeholders, e.g. '{treatment} ({dose} mg)'.",
    )
    g.add_argument(
        "--subgraphorder",
        nargs="+",
        default=None,
        metavar="VAL",
        help="Panel order for --subgraphcol (e.g. Jan Feb Mar …). "
        "Values not listed appear last in their original order.",
    )
    g.add_argument(
        "--subgraphformat",
        default=None,
        metavar="TEMPLATE",
        help="Subplot title template for --subgraphcol. "
        "Use {colname} placeholders, e.g. 'Month: {month}'.",
    )
    g.add_argument(
        "--ncols",
        type=int,
        default=None,
        metavar="N",
        help="Number of columns in the subplot grid (default: min(groups, 3)).",
    )


def add_legend_arguments(parser: argparse.ArgumentParser) -> None:
    """Add --legend / --legendtitle / --legendloc."""
    g = parser.add_argument_group("legend")
    g.add_argument(
        "--legend",
        default=None,
        metavar="TEXT",
        help="Legend label (when not using --groupcol).",
    )
    g.add_argument("--legendtitle", default=None, metavar="TEXT", help="Legend title.")
    g.add_argument(
        "--legendloc",
        nargs=2,
        type=float,
        metavar=("X", "Y"),
        default=None,
        help="Legend position as (x, y) in axes coordinates.",
    )
