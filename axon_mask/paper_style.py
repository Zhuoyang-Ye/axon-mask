# STANDALONE COPY of Utilities/paper_style.py, built by _build_from_lab_code.py on
# 2026-11-30: edit the lab code and rebuild, not this file.
"""Manuscript figure style: one font size, fixed plot boxes, PNG + PDF.

The plotting conventions of Code1_Optogenetics/python/optopy/plotting.py, with
the same font and box size, so figures from both pipelines match in
Illustrator:

* use_paper_style() sets one font (Arial) at one size for every piece of text,
  math ($R^2$) included, and TrueType fonts in the PDF, so the text stays
  editable in Illustrator. save() writes Arial even in a session that never
  called it.
* Fixed plot boxes: every axes box is AXES_IN inches, whatever the font size.
  Larger text only widens the gaps between boxes, and so the figure; it never
  squeezes the plots. subplots() makes such a figure and fit() lays it out.
  optopy estimates the gaps from the font size; fit() measures the text, so
  multi-line titles, colorbars and outside legends get the room they need.
* Text stays off the plots and off other text: titles and labels are wrapped
  to their plot box (an x label into two lines at most, running past the
  box when longer; a y label into one or two lines, between the text under
  its x axis and the top of its box), group names under bars are put on two
  lines when they would touch, and a legend that covers a plot is moved
  outside it.
* save() sets all text to the one size, lays the figure out, and writes a .png
  to look at and a .pdf to edit. It also keeps the figure (.fig.pickle), so
  relayout() can re-save it with another box or font size in seconds, without
  re-running the analysis:

      ps.relayout(r'...\\pooledHeatmap_<tag>.png', axes_in=(3, 3))

* save(..., panels=True) also saves every panel on its own, cropped, as .png
  and .pdf in a folder beside the figure (<name>_panels), to edit one by one in
  Illustrator. save_panels() does the same for a figure saved before:

      ps.save_panels(ps.load(png_path), png_path)

* A pooled summary figure draws every bar panel twice (Zhuoyang,
  2026-11-05): without its points in the figure's grid, the y axis zoomed
  onto the bars (zoom_bars), and again with them below a black rule across
  the figure (ruled_subplots). pair_panels(panel, copy) saves the two side by
  side in the panel's file.
* Significance over bars is part of the plot, not the title (Zhuoyang,
  2026-11-21): sig_mark(ax, p) draws a line from bar to bar at the top of
  the plot box with p's asterisks (four at most, p_stars) or "n.s." on it,
  from the signed-rank p unless the bars have no pairs, so the title can be
  cropped off and the significance stays.

Typical script:

    sys.path.append(r'Z:\\Zhuoyang\\Code\\Code2_2P_Imaging\\2_Img_Python')
    from Utilities import paper_style as ps

    ps.use_paper_style()
    fig, axes = ps.subplots(2, 3)             # 2 x 3 boxes of AXES_IN inches
    ...
    ps.save(fig, os.path.join(savepath, f'pooled_{TAG}'))   # .png + .pdf
    plt.show()

A panel that needs another shape gets its own box: ps.subplots(1, 1,
axes_in=(8, 2.26)) for a long trace, ps.save(fig, path, axes_in=...) for a
figure made some other way, ps.bar_panel(ax, n) for a panel of n bars (box
BAR_IN for two, the same in every figure), or ps.set_box(ax, (w, h)) for any
one panel of a grid. Width and height ratios of the grid still apply,
relative to the widest column and the tallest row.
"""

from __future__ import annotations

import functools
import os
import pickle
import re
import sys
import unicodedata
import warnings
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.collections import Collection, QuadMesh
from matplotlib.text import Text
from matplotlib.ticker import AutoLocator, FixedFormatter, MaxNLocator
from matplotlib.transforms import Bbox, IdentityTransform

#: Every piece of text in every figure, in points: titles, axis labels, tick
#: labels, legends and annotations alike (optopy FONT_SIZE). One size in every
#: pipeline, so text keeps one size against the plot box when panels from
#: different scripts are scaled to one size (2026-10-13): save() uses it
#: whatever use_paper_style() was given, unless save(font_size=) asks.
FONT_SIZE = 28
FONT_FAMILY = ["Arial", "Helvetica", "DejaVu Sans"]

#: Plot box (axes) width x height in inches, kept for any font size (optopy
#: AXES_IN).
AXES_IN = (2.94, 2.26)

#: Plot box of every trace over distance (speed, licks, dF/F; x label
#: "Distance (cm)"), whatever box the figure asks for: one shape in every
#: pipeline, 1.5 : 1 at AXES_IN's height, so it lines up with the panels
#: beside it (2026-10-13). See fit(); optopy/druginf plotting DIST_TRACE_IN.
DIST_TRACE_IN = (3.39, 2.26)

#: Plot box of a bar panel comparing two groups (Novice / Expert, ...),
#: narrower than AXES_IN: the box these panels had in the step10 novice /
#: expert figure until 2026-10-26, beside a by-animal panel 1.4 times as wide
#: (AXES_IN[0] / 1.4). Zhuoyang prefers it, tighter, and wants bar panels
#: this size in every figure and pipeline (2026-11-05). A script gives it with
#: bar_panel(ax, n) (box and x range; wider for more than two bars), or with
#: set_box(ax, BAR_IN); two one-word group names fit side by side at 28 pt.
BAR_IN = (2.10, 2.26)

#: Width of a bar in a bar panel, in units of the spacing between bars (the
#: step10 novice / expert bars; matplotlib's own default is 0.8). With
#: bar_panel(), bars have one width and one spacing in every figure.
BAR_WIDTH = 0.55

#: A pooled summary figure draws every bar panel twice (Zhuoyang,
#: 2026-11-05): without its points in the figure's grid, the y axis zoomed
#: onto the bars (zoom_bars), and with them below a black rule
#: (ruled_subplots), each copy saved beside its panel in the panel files
#: (pair_panels). ZOOM_PAD: zoom_bars' margin above and below the bars' mean
#: -+ SEM, as a fraction of that range (GACH-GECO step14's zoomed copies
#: since 2026-10-20). RULE_HEIGHT: the rule's row, as a fraction of a panel
#: row. PAIR_GAP_IN: inches between a panel and its copy in their file.
ZOOM_PAD = 0.3
RULE_HEIGHT = 0.05
PAIR_GAP_IN = 0.3

#: Gap between a panel title and the top of its plot box, in units of the font
#: size (matplotlib default: 6 pt). Larger than the top y tick label reaches,
#: so the title can be cropped off without cutting the plot.
TITLE_PAD = 1.2

#: Lines a y label (or a vertical colorbar's label) takes at most (Zhuoyang,
#: 2026-11-06: "Maximum should be two rows. 3 rows might be too much."). A y
#: label stays between the bottom of the text under its x axis (the x label,
#: else the tick labels) and the top of its plot box, where the y axis ends
#: (Zhuoyang, 2026-11-06: "if the text is beyond that, then fit them into the
#: second line"): one line when it fits there, else two, broken evenly;
#: centred on the box when it fits along the box, else hanging from the box's
#: top toward the x label (see _fit_ylabel). One too long for that room in
#: two lines keeps its top at the box's top and runs down past the text
#: under the x axis; fit() gives it the room. Until 2026-11-06: two lines
#: wrapped to the box's height, past both its ends when longer (2026-10-15),
#: or one (save(..., ylabel_lines=1), 2026-11-05).
YLABEL_MAX_LINES = 2

#: Lines an x label (or a horizontal colorbar's label) is wrapped into at most
#: (Zhuoyang, 2026-11-06: "X labels should still wrap to 1-2 lines"). It is
#: wrapped to its box's width as before; one that would need more lines there
#: is re-broken at the narrowest width that fits two and runs past the box's
#: sides, and fit() gives it the room, as it does a long y label.
XLABEL_MAX_LINES = 2

#: Opacity, at most, of the points (one per session, animal, pair, ...) drawn
#: over a bar of their mean: light, so the bar and its SEM read first
#: (Zhuoyang, 2026-10-28). save() applies it; save(points=False) leaves the
#: points out (see bar_points()).
POINT_ALPHA = 0.35

#: Resolution of the .png, and of images (imshow) and rasterized artists in
#: the .pdf. Everything else in the .pdf is vector. save() writes every figure
#: at it, whatever dpi a script passes, so panels match in pixels too.
DPI = 300

#: Collections with more elements than this (big scatters, pcolormesh) are
#: rasterized in the .pdf, which Illustrator would otherwise open slowly.
RASTERIZE_MIN = 5000

#: Suffixes save() strips from a path, as the formats are added by save().
_FIG_SUFFIXES = {".png", ".pdf", ".svg", ".eps", ".ps", ".jpg", ".jpeg",
                 ".tif", ".tiff"}

#: Formats whose text is laid out at 72 dpi (points), whatever the dpi asked.
_VECTOR_FORMATS = {"pdf", "svg", "eps", "ps"}


def use_paper_style(font_size=FONT_SIZE):
    """Manuscript defaults: one font, one size for all text, editable in PDFs.

    Only text changes with ``font_size``; plot boxes, lines and markers do not.
    """
    matplotlib.rcParams.update(_style(font_size))


def _style(font_size):
    return {
        "figure.dpi": 110,
        "savefig.dpi": DPI,
        "font.family": "sans-serif",
        "font.sans-serif": FONT_FAMILY,
        # math text ($R^2$) in FONT_FAMILY too, not matplotlib's DejaVu Sans
        "mathtext.fontset": "custom",
        "mathtext.rm": "sans",
        "mathtext.it": "sans:italic",
        "mathtext.bf": "sans:bold",
        "mathtext.sf": "sans",
        "font.size": font_size,
        "axes.labelsize": font_size,
        "axes.titlesize": font_size,
        "axes.titleweight": "normal",
        "axes.titlepad": TITLE_PAD * font_size,
        "figure.titlesize": font_size,
        "figure.titleweight": "normal",
        "figure.labelsize": font_size,
        "xtick.labelsize": font_size,
        "ytick.labelsize": font_size,
        "legend.fontsize": font_size,
        "legend.title_fontsize": font_size,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
    }


def subplots(nrows=1, ncols=1, axes_in=None, **kw):
    """``plt.subplots`` with plot boxes of ``axes_in`` inches (default AXES_IN).

    ``figsize`` and layout engines (``layout``, ``constrained_layout``,
    ``tight_layout``) are ignored: the figure size follows from the boxes and
    the text around them, set by :func:`fit` (which :func:`save` calls). Other
    keywords (sharex, squeeze, width_ratios, gridspec_kw, ...) go to
    ``plt.subplots``. Call ``fit(fig)`` before ``plt.show()`` to see the final
    layout without saving.
    """
    for k in ("figsize", "layout", "constrained_layout", "tight_layout"):
        kw.pop(k, None)
    aw, ah = axes_in or AXES_IN
    # first guess, as optopy's _fixed_grid; fit() replaces it with measured gaps
    fs = matplotlib.rcParams["font.size"] / 72.0
    left, gap_w, gap_h = 4.6 * fs, 4.6 * fs, 5.6 * fs
    top, bottom, right = 3.0 * fs, 3.2 * fs, 0.2
    width = left + ncols * aw + (ncols - 1) * gap_w + right
    height = top + nrows * ah + (nrows - 1) * gap_h + bottom
    fig, axes = plt.subplots(nrows, ncols, figsize=(width, height), **kw)
    fig.subplots_adjust(left=left / width, right=1 - right / width,
                        bottom=bottom / height, top=1 - top / height,
                        wspace=gap_w / aw, hspace=gap_h / ah)
    fig._ps_axes_in = (aw, ah)
    return fig, axes


def set_box(ax, axes_in):
    """Give the panel ``ax`` a plot box of its own, ``axes_in`` (width, height)
    inches, whatever box its figure has: BAR_IN for a two-bar panel, say.
    ``None`` gives it the figure's box again. Returns ``ax``.

    :func:`fit` puts the box at its column's left and its row's bottom, as it
    does any box smaller than its column or row. A column (row) in which every
    panel has a box of its own is as wide (tall) as the largest of them, even
    narrower than the figure's box. A trace over distance keeps DIST_TRACE_IN.
    The box is kept with the figure (.fig.pickle), and :func:`relayout` with
    another ``axes_in`` leaves it as it is.
    """
    ax._ps_box_in = (None if axes_in is None
                     else (float(axes_in[0]), float(axes_in[1])))
    return ax


def bar_panel(ax, n=2):
    """Make ``ax`` a panel of ``n`` bars side by side, at x = 0 .. n - 1 and
    BAR_WIDTH wide, the same size in every figure and pipeline (Zhuoyang,
    2026-11-05): plot box BAR_IN for two bars, one bar spacing wider for
    each bar more, so every bar has one width and one spacing; x range as
    matplotlib sets it for such bars (5 % margins), as the step10 novice /
    expert bars have it without asking. Call it before or after drawing.
    Group names under the bars get about 1.2 in each at 28 pt: "Novice" /
    "Expert" fit, "PyrUp" / "PyrDown" do not. Returns ``ax``.
    """
    n = max(int(n), 1)
    span = n - 1 + BAR_WIDTH
    pad = 0.05 * span
    ax.set_xlim(-BAR_WIDTH / 2 - pad, n - 1 + BAR_WIDTH / 2 + pad)
    return set_box(ax, (BAR_IN[0] * span / (1 + BAR_WIDTH), BAR_IN[1]))


def zoom_bars(ax, pad=ZOOM_PAD):
    """Zoom the y axis of the bar panel ``ax`` onto its bars: from the lowest
    to the highest mean -+ SEM (each bar's end away from 0 and its error
    bar), plus ``pad`` of that range above and below, so the difference
    between the bars fills the panel and a bar starts below the axis. For a
    bar panel drawn without its points: the pooled figures' upper copies
    (Zhuoyang, 2026-11-05), as GACH-GECO step14's zoomed copies. Call it after
    drawing, before sharing the y axis with other panels. Returns the limits
    set, or None (nothing changed) without a finite bar.
    """
    from matplotlib.container import BarContainer, ErrorbarContainer
    ys = []
    for c in ax.containers:
        if isinstance(c, BarContainer):
            ys += [p.get_y() + p.get_height() for p in c.patches
                   if p.get_visible()]
        elif isinstance(c, ErrorbarContainer):
            for lc in c.lines[2]:                 # the SEM stems
                for seg in lc.get_segments():
                    seg = np.asarray(seg, float)
                    if seg.ndim == 2 and len(seg):   # a NaN bar's stem is empty
                        ys += list(seg[:, 1])
    ys = np.asarray(ys, float)
    ys = ys[np.isfinite(ys)]
    if not ys.size:
        return None
    lo, hi = float(ys.min()), float(ys.max())
    m = pad * (hi - lo) if hi > lo else 0.05 * max(abs(hi), 1e-6)
    ax.set_ylim(lo - m, hi + m)
    return lo - m, hi + m


def ruled_subplots(n_rows, n_cols, rule_row, **kw):
    """:func:`subplots` of ``n_rows`` x ``n_cols`` with row ``rule_row`` a
    black rule across the figure, RULE_HEIGHT of a panel row high: in a
    pooled summary figure, the bar panels without their points above it and
    again with them below (Zhuoyang, 2026-11-05; GACH-GECO step14's
    grid_with_rule since 2026-10-27). The rule is a figure line drawn on an
    empty axes spanning the row, so :func:`fit` moves it with the grid and
    :func:`save_panels` leaves it out. Other keywords go to :func:`subplots`
    (the height ratios are set here). Returns (fig, axes), axes always 2-D,
    the rule row's cells removed.
    """
    from matplotlib.lines import Line2D
    hr = [1.0] * n_rows                 # a list: fit() tests it for truth
    hr[rule_row] = RULE_HEIGHT
    gkw = dict(kw.pop("gridspec_kw", None) or {}, height_ratios=hr)
    kw["squeeze"] = False
    fig, axes = subplots(n_rows, n_cols, gridspec_kw=gkw, **kw)
    for ax in axes[rule_row]:
        ax.remove()
    holder = fig.add_subplot(axes[0, 0].get_gridspec()[rule_row, :])
    holder.axis("off")
    fig.add_artist(Line2D([0, 1], [0.5, 0.5], transform=holder.transAxes,
                          color="k", lw=1.5))
    return fig, axes


def pair_panels(ax, copy):
    """Save ``copy`` -- the bar panel ``ax`` drawn again elsewhere in the
    figure, with its points below a :func:`ruled_subplots` rule -- in
    ``ax``'s panel file: :func:`save_panels` writes the two side by side,
    ``ax`` on the left, PAIR_GAP_IN apart, named after ``ax`` (Zhuoyang,
    2026-11-05: each metric's two versions in one file). Kept with the figure
    (.fig.pickle). Returns ``ax``.
    """
    ax._ps_pair = copy
    return ax


# ------------------------------------------------------------------ layout --

def _renderer(fig):
    try:
        return fig._get_renderer()
    except AttributeError:
        return fig.canvas.get_renderer()


def _set_dpi(fig, dpi):
    """Set ``fig.dpi``, leaving the size of a figure window on screen alone."""
    try:
        fig._set_dpi(dpi, forward=False)
    except (AttributeError, TypeError):  # private API changed: public setter
        fig.set_dpi(dpi)


@contextmanager
def _at_dpi(fig, dpi):
    """A renderer of ``fig`` at ``dpi``; ``fig.dpi`` is restored after."""
    old = fig.dpi
    _set_dpi(fig, dpi)
    try:
        yield _renderer(fig)
    finally:
        _set_dpi(fig, old)


def _extent_in(t, renderer, dpi, axis):
    """Height (``axis="y"``) or width of text ``t`` in inches; 0 if none."""
    if t is None or not t.get_visible() or not t.get_text():
        return 0.0
    e = t.get_window_extent(renderer)
    return (e.height if axis == "y" else e.width) / dpi


def _is_colorbar(ax):
    return ax.get_label() == "<colorbar>" or hasattr(ax, "_colorbar_info")


def _cells(fig):
    """Axes grouped by top-level grid cell, and the axes on no grid.

    Returns ``({gridspec: {(r0, r1, c0, c1): [axes]}}, [free axes])``. Twin axes
    share their parent's cell; a colorbar made without a gridspec (under
    constrained layout) joins its parent's cell.
    """
    grids, free, orphan_cbars = {}, [], []
    for ax in fig.axes:
        ss = ax.get_subplotspec()
        if ss is None:
            info = getattr(ax, "_colorbar_info", None)
            (orphan_cbars if info else free).append(ax)
            continue
        top = ss.get_topmost_subplotspec()
        key = (top.rowspan.start, top.rowspan.stop,
               top.colspan.start, top.colspan.stop)
        grids.setdefault(top.get_gridspec(), {}).setdefault(key, []).append(ax)
    for cax in orphan_cbars:
        parents = list(np.ravel(cax._colorbar_info.get("parents") or []))
        home = None
        for cells in grids.values():
            for axs in cells.values():
                if any(p in axs for p in parents):
                    home = axs
        (home if home is not None else free).append(cax)
    return grids, free


def _union(boxes):
    boxes = [b for b in boxes if b is not None and (b.width > 0 or b.height > 0)]
    return Bbox.union(boxes) if boxes else None


def _box_in(axs, fw, fh):
    """Union of the non-colorbar boxes of a cell, in inches (x0, y0, x1, y1)."""
    main = [a for a in axs if not _is_colorbar(a)] or axs
    b = Bbox.union([a.get_position(original=True) for a in main])
    return np.array([b.x0 * fw, b.y0 * fh, b.x1 * fw, b.y1 * fh])


def _relative(ax, box, fw, fh):
    """``ax``'s box in units of ``box`` (0..1 when it fills it)."""
    q = ax.get_position(original=True)
    w, h = max(box[2] - box[0], 1e-9), max(box[3] - box[1], 1e-9)
    return ((q.x0 * fw - box[0]) / w, (q.y0 * fh - box[1]) / h,
            q.width * fw / w, q.height * fh / h)


def _place(ax, rel, box, fw, fh):
    x0, y0, x1, y1 = box
    w, h = x1 - x0, y1 - y0
    ax.set_position([(x0 + rel[0] * w) / fw, (y0 + rel[1] * h) / fh,
                     rel[2] * w / fw, rel[3] * h / fh])


def _wrap(t, max_px, renderer, max_lines=None, balance=False):
    """Re-break ``t`` at spaces so no line is wider than ``max_px``.

    The author's own line breaks stay; only over-long lines get new ones.
    Mathtext ($...$) is left alone. Breaks always start from the author's
    text, so a later save to a wider box (see :func:`relayout`) un-wraps it.

    ``max_lines`` caps the lines (the x and y labels' two, see
    :func:`_tidy_text`): when ``max_px`` would need more, the lines are made
    as long as it takes -- the shortest that fit the text in ``max_lines`` --
    and run past the box; fit() measures the text and gives it the room.
    Author's breaks that alone make more lines than that are kept as they are.

    ``balance`` (the y labels, see :func:`_fit_ylabel`): the fewest lines
    that fit ``max_px``, as even as they go -- broken at the narrowest width
    that still takes no more lines, so no short last line.
    """
    s = t.get_text() if t is not None else ""
    if not s or "$" in s or max_px <= 0:
        return
    if getattr(t, "_ps_wrapped", None) == s:
        s = t._ps_orig          # our own wrapping: start again from the original
    else:
        t._ps_orig = s          # new text from the script
    fp = t.get_fontproperties()

    def width(x):
        return renderer.get_text_width_height_descent(x, fp, ismath=False)[0]

    def lines(limit):
        out = []
        for para in s.split("\n"):
            if width(para) <= limit:
                out.append(para)
                continue
            line = ""
            for w in para.split(" "):
                cand = w if not line else f"{line} {w}"
                if not line or width(cand) <= limit:
                    line = cand
                else:
                    out.append(line)
                    line = w
            out.append(line)
        return out

    out = lines(max_px)
    if max_lines and len(out) > max_lines:
        # the narrowest width that still fits in max_lines, to half a pixel
        lo, hi = max_px, max(width(p) for p in s.split("\n"))
        while hi - lo > 0.5:
            mid = 0.5 * (lo + hi)
            lo, hi = (lo, mid) if len(lines(mid)) <= max_lines else (mid, hi)
        out = lines(hi)
    elif balance and len(out) > 1:
        # as many lines, the narrowest width that keeps that many, to half a
        # pixel: the lines come out even
        n, lo, hi = len(out), 0.0, max_px
        while hi - lo > 0.5:
            mid = 0.5 * (lo + hi)
            lo, hi = (lo, mid) if len(lines(mid)) <= n else (mid, hi)
        out = lines(hi)
    t._ps_wrapped = "\n".join(out)
    t.set_text(t._ps_wrapped)


def _xtick_labels(ax):
    """The x tick labels the script wrote itself, as ``({loc: label}, store)``.

    ``store(new)`` writes a ``{loc: label}`` back. ``(None, None)`` for number
    ticks, which thin themselves out as the font grows. set_ticks +
    set_ticklabels keep the labels in a dict behind a FuncFormatter
    (matplotlib >= 3.5); set_ticklabels alone in a FixedFormatter.
    """
    fmt = ax.xaxis.get_major_formatter()
    if isinstance(fmt, FixedFormatter):
        locs = list(ax.xaxis.get_majorticklocs())[:len(fmt.seq)]

        def store(new):
            fmt.seq = [new[x] for x in locs] + list(fmt.seq[len(locs):])
        return dict(zip(locs, fmt.seq)), store
    func = getattr(fmt, "func", None)
    if (isinstance(func, functools.partial) and func.args
            and isinstance(func.args[0], dict)
            and getattr(func.func, "__name__", "") == "_format_with_dict"):
        return dict(func.args[0]), func.args[0].update
    return None, None


def _wrap_xticks(ax, renderer):
    """Break fixed x tick labels at spaces when neighbouring labels would touch.

    Only labels the script wrote itself (e.g. group names under bars, see
    :func:`_xtick_labels`). Every space of every label on the axis becomes a
    line break, so the labels stay alike. Breaks always start from the
    author's labels, so a later save with room for them (see
    :func:`relayout`) puts them back on one line.
    """
    ticks = ax.xaxis.get_major_ticks()
    if not ticks or not (ticks[0].label1.get_visible()
                         or ticks[0].label2.get_visible()):
        return
    labels, store = _xtick_labels(ax)
    if not labels:
        return
    if getattr(ax, "_ps_xtick_wrapped", None) == labels:
        labels = ax._ps_xtick_orig  # our own wrapping: start again from the original
    ax._ps_xtick_orig = labels
    if any("$" in str(s) for s in labels.values()):
        return
    # slanted or upright labels (the script's rotation=45 / 90, its own way to
    # make room) stay on one line: the test below measures a label lying flat,
    # so it always found a clash, and every break widens a slanted label's
    # footprint along the axis -- they piled into each other (2026-10-15)
    if any(t.label1.get_rotation() % 180 for t in ticks):
        new = dict(labels)
        store(new)
        ax._ps_xtick_wrapped = new
        return
    fp = ticks[0].label1.get_fontproperties()

    def width(s):
        return max(renderer.get_text_width_height_descent(x, fp, ismath=False)[0]
                   for x in s.split("\n"))

    lo, hi = sorted(ax.get_xlim())
    shown = sorted((ax.transData.transform((loc, 0))[0], str(s))
                   for loc, s in labels.items() if lo <= loc <= hi and str(s))
    pad = 0.5 * fp.get_size_in_points() * renderer.dpi / 72.0
    clash = any((width(a) + width(b)) / 2 + pad > pb - pa
                for (pa, a), (pb, b) in zip(shown, shown[1:]))
    new = ({loc: str(s).replace(" ", "\n") for loc, s in labels.items()}
           if clash else dict(labels))
    store(new)
    ax._ps_xtick_wrapped = new


def _colorbars_of(ax, axs):
    """Colorbar axes of ``ax`` among the axes of its cell."""
    out = []
    for c in axs:
        if c is ax or not _is_colorbar(c):
            continue
        parents = list(np.ravel((getattr(c, "_colorbar_info", None) or {})
                                .get("parents") or []))
        if not parents or ax in parents:
            out.append(c)
    return out


def one_line_ylabels(fig):
    """Keep every y label of ``fig`` on one line in :func:`fit` / :func:`save`
    (Zhuoyang, 2026-11-10: optopy and druginf y labels are one line), placed
    as :func:`_fit_ylabel` places a long one: centred on the box when it fits
    along it, else hanging from the box's top, past the x label when longer.
    The mark goes with the figure into its .fig.pickle, so a
    :func:`relayout` keeps it. Returns ``fig``."""
    fig._ps_ylabel_lines = 1
    return fig


def _ylabel_lines(fig):
    """Lines a y label of ``fig`` takes at most: 1 after
    :func:`one_line_ylabels`, else YLABEL_MAX_LINES."""
    return getattr(fig, "_ps_ylabel_lines", None) or YLABEL_MAX_LINES


def _fit_ylabel(ax, axs, renderer, min_px):
    """Fit the y label of ``ax`` between the bottom of the text under its x
    axis and the top of its plot box, where the y axis ends (Zhuoyang,
    2026-11-06).

    The text under the x axis is its x label, else its tick labels (a twin's
    are those of the axes it shares its box with, among ``axs``); without
    either, the room is the box itself. The label takes the fewest lines that
    fit the room, broken as evenly as they go (:func:`_wrap`, ``balance``):
    one when it fits, YLABEL_MAX_LINES (two) at most (Zhuoyang, 2026-11-06),
    a longer one re-broken at the narrowest width that fits two. It is
    centred on the box when it fits along the box (matplotlib's own place),
    else its top end sits at the box's top and it runs down toward the x
    label (matplotlib's ``loc="top"``) -- past it when two lines are not
    enough. A label written across (not rotated) is wrapped to the box's
    height as before; one the script placed itself (another y or alignment)
    keeps its place. The room is at least ``min_px``, so a thin panel's label
    does not shred into words.
    """
    lab = ax.yaxis.label
    if not (ax.axison and ax.yaxis.get_visible() and lab.get_visible()
            and lab.get_text()):
        return
    bb = ax.get_window_extent(renderer)
    rot = lab.get_rotation() % 360
    if min(abs(rot - 90), abs(rot - 270)) > 1:
        _wrap(lab, max(bb.height, min_px), renderer)
        return
    bottom = bb.y0
    for a in axs:
        if not (a.get_visible() and a.axison) or _is_colorbar(a):
            continue
        if a is not ax and not np.allclose(a.get_window_extent(renderer).extents,
                                           bb.extents, atol=1.0):
            continue
        xb = a.xaxis.get_tightbbox(renderer)  # tick labels + x label
        if xb is not None:
            bottom = min(bottom, xb.y0)
    _wrap(lab, max(bb.y1 - bottom, min_px), renderer,
          max_lines=_ylabel_lines(ax.figure), balance=True)

    place = (lab.get_position()[1], lab.get_horizontalalignment())
    if getattr(lab, "_ps_yplace", None) == place:
        place = (0.5, "center")      # our own place from a save before: again
    if place != (0.5, "center"):
        return                       # the script's own place
    if lab.get_window_extent(renderer).height > bb.height + 0.5:
        # its top end at the box's top: the text's end when it reads upward
        place = (1.0, "right" if rot < 180 else "left")
    lab.set_y(place[0])
    lab.set_horizontalalignment(place[1])
    lab.set_multialignment("center")
    lab._ps_yplace = place


def _tidy_text(fig, cells, renderer, pad_frac=0.03):
    """Keep text off the plots and off each other, cell by cell.

    * Titles and x labels are wrapped to the width of their plot box, so a
      long title no longer spills sideways over the y label. An x label (and
      a horizontal colorbar's) takes XLABEL_MAX_LINES (two) at most, running
      past its box's sides when longer (Zhuoyang, 2026-11-06). A y label
      stays between the bottom of the text under its x axis and the top of
      its box, in one line or YLABEL_MAX_LINES (two), running down past the
      x axis's text when two are not enough (Zhuoyang, 2026-11-06; see
      :func:`_fit_ylabel`), so it never reaches up into the title; a vertical
      colorbar's label is wrapped to its bar's length the same way.
    * Fixed x tick labels (group names under bars) that would run into each
      other are broken at their spaces (see :func:`_wrap_xticks`).
    * A legend that overlaps its plot box is moved just outside it, on the
      right: past the colorbar if there is one, stacked below any legend
      already there (one made with ``text_legend(..., below=True)`` goes
      under the box instead, past its x label). So is a note pinned to the plot area
      (``ax.text(..., transform=ax.transAxes)``, e.g. a stats line) that
      overlaps a panel with data; text in data coordinates (significance
      stars, scale bars, labels next to traces) stays where it was put.
    """
    min_px = 0.5 * AXES_IN[0] * fig.dpi  # don't wrap to a sliver
    for axs in cells.values():
        right_edge, y_next = {}, {}
        for ax in axs:
            if not ax.get_visible():
                continue
            bb = ax.get_window_extent(renderer)
            if _is_colorbar(ax):
                if bb.height >= bb.width:    # vertical: its label along the bar
                    _wrap(ax.yaxis.label, max(bb.height, min_px), renderer,
                          max_lines=_ylabel_lines(fig), balance=True)
                else:
                    _wrap(ax.xaxis.label, max(bb.width, min_px), renderer,
                          max_lines=XLABEL_MAX_LINES)
                continue
            for t in (ax.title, ax._left_title, ax._right_title):
                _wrap(t, max(bb.width, min_px), renderer)
            _wrap(ax.xaxis.label, max(bb.width, min_px), renderer,
                  max_lines=XLABEL_MAX_LINES)
            _wrap_xticks(ax, renderer)
        # the y labels once the text under every x axis of the cell is in its
        # final lines: its bottom is as far down as they may run
        for ax in axs:
            if ax.get_visible() and not _is_colorbar(ax):
                _fit_ylabel(ax, axs, renderer, min_px)

        main = [a for a in axs if not _is_colorbar(a)]
        for ax in main:
            bb = ax.get_window_extent(renderer)
            # what covers the plot: its legend, and notes pinned to the plot
            # area (ax.text(..., transform=ax.transAxes), e.g. "r = .., p = ..")
            # in a panel that has data -- an empty panel's "no data" stays
            items = []
            leg = ax.get_legend()
            if (leg is not None and leg.get_visible()
                    and getattr(leg, "_ps_below", False)):
                _legend_below(leg, ax, main, renderer, pad_frac)
                leg = None                  # placed: not moved to the right
            if leg is not None and leg.get_visible() and (
                    getattr(leg, "_ps_moved", False)
                    or leg.get_window_extent(renderer).overlaps(bb)):
                items.append(leg)
            if ax.lines or ax.collections or ax.images or ax.patches:
                for t in ax.texts:
                    if not t.get_visible() or not t.get_text().strip():
                        continue
                    if getattr(t, "_ps_moved", False) or (
                            t.get_transform() is ax.transAxes
                            and t.get_window_extent(renderer).overlaps(bb)):
                        items.append(t)
            if not items:
                continue
            # right edge of what sits beside the box: colorbars, twin labels
            others = [c.get_tightbbox(renderer) for c in _colorbars_of(ax, axs)]
            others += [a.get_tightbbox(renderer) for a in main
                       if a is not ax and a.get_legend() is None]
            x1 = max([bb.x1] + [o.x1 for o in others if o is not None])
            key = id(axs[0])
            x = (right_edge.get(key, x1) - bb.x0) / bb.width + pad_frac
            right_edge.setdefault(key, x1)
            for it in items:        # stacked down the right of the plot
                y = y_next.get(key, 1.0)
                if it is leg:
                    try:
                        leg.set_loc("upper left")
                    except AttributeError:  # matplotlib < 3.8
                        leg._loc = 2
                    leg.borderaxespad = 0.0  # pad_frac is the gap now
                    leg.set_bbox_to_anchor((x, y), transform=ax.transAxes)
                else:
                    _wrap(it, max(bb.width, min_px), renderer)
                    it.set_position((x, y))
                    it.set_ha("left")
                    it.set_va("top")
                it._ps_moved = True      # placed again on every save
                h = it.get_window_extent(renderer).height
                y_next[key] = y - h / bb.height - pad_frac


def fit(fig, axes_in=None, gap=None, margin=0.1, n_pass=3, tidy=True,
        font_size=None, dpi=None):
    """Lay ``fig`` out on fixed plot boxes; grow gaps and figure to fit the text.

    Every grid cell gets a box of ``axes_in`` inches (default: the figure's own
    from :func:`subplots`, else AXES_IN), scaled by the grid's width and height
    ratios; a given ``axes_in`` becomes the figure's own for later saves. A
    trace over distance (x label "Distance (cm)") gets DIST_TRACE_IN instead,
    so every pipeline's distance traces have one shape, and a panel sharing
    its x axis its width; the other panels in its column and row keep their
    own boxes (at the column's left, the row's bottom). A panel given a box
    of its own (:func:`set_box`) keeps it the same way, and a column (row) of
    such panels alone is as wide (tall) as the largest of them. The
    text of each cell (tick labels, axis labels, titles, legends, colorbars)
    is measured, and each gap is made as wide as the text on its two sides
    plus ``gap`` inches (default half of ``font_size``, which defaults to
    rcParams). Colorbars and
    twin axes move with their cell; axes on no grid move with the grid. A
    panel spanning several cells also covers the gaps between them, so it
    stays aligned with the panels it spans.

    With ``tidy`` (default), once the boxes have their size, text is fitted to
    them (see :func:`_tidy_text`): titles and labels are wrapped to their box,
    legends that cover a plot move outside it, and the suptitle is wrapped to
    the width of the grid.

    ``dpi`` (one or several; default the figure's own) is what the figure
    will be drawn at. Text is measured at each and the gaps made to hold at
    all of them, since hinting rounds each line of text to whole pixels: a
    ten-line title can be a tenth of an inch taller at one dpi than at
    another, enough to run into the row above. :func:`save` passes the dpi of
    the .png and 72, at which the .pdf lays out its text.

    Returns True when laid out; False, leaving the figure alone, when its axes
    are not on one grid (e.g. several separate gridspecs).
    """
    grids, free = _cells(fig)
    if len(grids) != 1:
        if len(grids) > 1:
            warnings.warn("paper_style.fit: the axes are on several gridspecs; "
                          "figure left as it is")
        return False
    (gs, cells), = grids.items()
    if fig.get_layout_engine() is not None:
        fig.set_layout_engine("none")

    aw, ah = axes_in or getattr(fig, "_ps_axes_in", None) or AXES_IN
    fig._ps_axes_in = (aw, ah)
    if gap is None:
        gap = 0.5 * (font_size or matplotlib.rcParams["font.size"]) / 72.0
    nrows, ncols = gs.get_geometry()
    wr = np.asarray(gs.get_width_ratios() or [1] * ncols, float)
    hr = np.asarray(gs.get_height_ratios() or [1] * nrows, float)
    nom_w, nom_h = aw * wr / wr.max(), ah * hr / hr.max()
    # A trace over distance gets DIST_TRACE_IN whatever the figure's box, and
    # a panel sharing its x axis (a heatmap above it) its width; every other
    # panel keeps its own box. A column is as wide, a row as tall, as its
    # largest box: a narrower box sits at its column's left, a shorter one at
    # its row's bottom. A panel spanning cells spans them as before.
    dist = _distance_axes(fig)
    wide = {a for a in fig.axes
            if any(a is b or a.get_shared_x_axes().joined(a, b) for b in dist)}
    own_w, own_h, boxed = {}, {}, set()
    for key, axs in cells.items():
        r0, r1, c0, c1 = key
        # a box set_box() gave a panel of the cell (its twins share the cell)
        box = next((a._ps_box_in for a in axs
                    if getattr(a, "_ps_box_in", None) is not None), None)
        if box is not None:
            boxed.add(key)
        if c1 - c0 == 1:
            own_w[key] = (DIST_TRACE_IN[0] if any(a in wide for a in axs)
                          else box[0] if box is not None else nom_w[c0])
        if r1 - r0 == 1:
            own_h[key] = (DIST_TRACE_IN[1] if any(a in dist for a in axs)
                          else box[1] if box is not None else nom_h[r0])
    col_w, row_h = nom_w.copy(), nom_h.copy()
    # a column (row) whose every panel has a box of its own, one cell wide
    # (tall), is as wide (tall) as the largest of them, even when that is
    # narrower (shorter) than the grid's box
    for j in range(ncols):
        ks = [k for k in cells if k[2] <= j < k[3]]
        if ks and all(k in boxed and k in own_w for k in ks):
            col_w[j] = 0.0
    for i in range(nrows):
        ks = [k for k in cells if k[0] <= i < k[1]]
        if ks and all(k in boxed and k in own_h for k in ks):
            row_h[i] = 0.0
    for (r0, r1, c0, c1), w in own_w.items():
        col_w[c0] = max(col_w[c0], w)
    for (r0, r1, c0, c1), h in own_h.items():
        row_h[r0] = max(row_h[r0], h)
    dpis = (sorted({float(d) for d in np.atleast_1d(dpi)}) if dpi is not None
            else [float(fig.dpi)])
    wrap_dpi = dpis[-1]  # the finest: the least rounded widths

    for k in range(n_pass):
        fw, fh = fig.get_size_inches()
        meas = {}
        for key, axs in cells.items():
            box = _box_in(axs, fw, fh)
            meas[key] = (box, [_relative(a, box, fw, fh) for a in axs])
        old_grid = np.array([min(m[0][0] for m in meas.values()),
                             min(m[0][1] for m in meas.values()),
                             max(m[0][2] for m in meas.values()),
                             max(m[0][3] for m in meas.values())])
        free_rel = [_relative(a, old_grid, fw, fh) for a in free]

        if tidy:
            # the suptitle spans the grid: wrap it to the grid as it is now,
            # on every pass, as the grid gets its final width only once the
            # panel titles are wrapped (end of the first pass)
            with _at_dpi(fig, wrap_dpi) as renderer:
                for t in (fig._suptitle, getattr(fig, "_supxlabel", None)):
                    if t is not None and t.get_visible():
                        _wrap(t, (old_grid[2] - old_grid[0]) * wrap_dpi,
                              renderer)

        # text around each cell, in inches beyond its box, and the
        # figure-level text (suptitle above, supxlabel below, supylabel left):
        # the most each takes at any of the dpis
        left, right = np.zeros(ncols), np.zeros(ncols)
        top, bottom = np.zeros(nrows), np.zeros(nrows)
        sup_t = sup_x = sup_y = 0.0
        for d in dpis:
            with _at_dpi(fig, d) as renderer:
                for key, axs in cells.items():
                    # axis labels at full length: a two-line y label runs
                    # past its box, and get_tightbbox would not see it
                    u = _union([a.get_tightbbox(renderer) for a in axs
                                if a.get_visible()]
                               + _axis_label_boxes(axs, renderer))
                    if u is None:
                        continue
                    box = meas[key][0]
                    r0, r1, c0, c1 = key
                    # past the column's right edge, the row's top edge: a box
                    # narrower or shorter than them leaves its text that room
                    dw = col_w[c0] - own_w[key] if key in own_w else 0.0
                    dh = row_h[r0] - own_h[key] if key in own_h else 0.0
                    left[c0] = max(left[c0], box[0] - u.x0 / d)
                    right[c1 - 1] = max(right[c1 - 1], u.x1 / d - box[2] - dw)
                    bottom[r1 - 1] = max(bottom[r1 - 1], box[1] - u.y0 / d)
                    top[r0] = max(top[r0], u.y1 / d - box[3] - dh)
                sup_t = max(sup_t, _extent_in(fig._suptitle, renderer, d, "y"))
                sup_x = max(sup_x, _extent_in(getattr(fig, "_supxlabel", None),
                                              renderer, d, "y"))
                sup_y = max(sup_y, _extent_in(getattr(fig, "_supylabel", None),
                                              renderer, d, "x"))
        sup_t, sup_x, sup_y = (s + gap if s else 0.0
                               for s in (sup_t, sup_x, sup_y))

        # column x positions (from the left), row positions (from the top)
        xs = np.zeros(ncols)
        x = margin + sup_y + left[0]
        for j in range(ncols):
            if j:
                x += col_w[j - 1] + right[j - 1] + gap + left[j]
            xs[j] = x
        width = xs[-1] + col_w[-1] + right[-1] + margin
        ys = np.zeros(nrows)
        y = margin + sup_t + top[0]
        for i in range(nrows):
            if i:
                y += row_h[i - 1] + bottom[i - 1] + gap + top[i]
            ys[i] = y
        height = ys[-1] + row_h[-1] + bottom[-1] + sup_x + margin

        fig.set_size_inches(width, height)
        for key, (_, rel) in meas.items():
            r0, r1, c0, c1 = key
            x0 = xs[c0]
            x1 = (x0 + own_w[key] if key in own_w
                  else xs[c1 - 1] + col_w[c1 - 1])
            y_bot = ys[r1 - 1] + row_h[r1 - 1]
            y_top = y_bot - own_h[key] if key in own_h else ys[r0]
            box = (x0, height - y_bot, x1, height - y_top)
            for a, r in zip(cells[key], rel):
                _place(a, r, box, width, height)
        new_grid = (xs[0], height - (ys[-1] + row_h[-1]),
                    xs[-1] + col_w[-1], height - ys[0])
        for a, r in zip(free, free_rel):
            # outside the grid (a hand-placed colorbar): past the text on that side
            dx = (right[-1] + gap if r[0] >= 1 else
                  -(left[0] + gap) if r[0] + r[2] <= 0 else 0.0)
            dy = (top[0] + gap if r[1] >= 1 else
                  -(bottom[-1] + gap) if r[1] + r[3] <= 0 else 0.0)
            _place(a, r, (new_grid[0] + dx, new_grid[1] + dy,
                          new_grid[2] + dx, new_grid[3] + dy), width, height)

        x_mid = (new_grid[0] + new_grid[2]) / 2 / width
        y_mid = (new_grid[1] + new_grid[3]) / 2 / height
        if sup_t:
            fig._suptitle.set_position((x_mid, 1 - margin / height))
            fig._suptitle.set_ha("center")
            fig._suptitle.set_va("top")
        if sup_x:
            fig._supxlabel.set_position((x_mid, margin / height))
            fig._supxlabel.set_ha("center")
            fig._supxlabel.set_va("bottom")
        if sup_y:
            fig._supylabel.set_position((margin / width, y_mid))
            fig._supylabel.set_ha("left")
            fig._supylabel.set_va("center")

        if tidy and k == 0:  # boxes now have their final size: fit the text to them
            with _at_dpi(fig, wrap_dpi) as renderer:
                _tidy_text(fig, cells, renderer)
    return True


# -------------------------------------------------------------------- text --

def unify_fonts(fig, size=None):
    """Set every piece of text in ``fig`` to one size (default rcParams).

    Overrides any ``fontsize=`` given while plotting, as the optopy figures
    use one size throughout. Tick labels made later keep the size too.
    """
    size = matplotlib.rcParams["font.size"] if size is None else size
    for ax in fig.findobj(Axes):
        ax.tick_params(axis="both", which="both", labelsize=size)
    for t in fig.findobj(Text):
        t.set_fontsize(size)


def _handle_colour(h):
    """The colour a legend handle draws in: a line's colour, else a patch's
    or a collection's face."""
    for get in ("get_color", "get_facecolor", "get_edgecolor"):
        f = getattr(h, get, None)
        if f is None:
            continue
        c = f()
        if np.ndim(c) == 2:                   # a collection: one row per item
            c = c[0] if len(c) else "k"
        return c
    return "k"


def text_legend(ax, handles=None, labels=None, below=False, **kw):
    """A legend of its labels alone, each in its trace's colour.

    Trace profiles name their lines with coloured text, not with a line sample
    beside it (Zhuoyang, 2026-10-15). ``handles`` / ``labels`` as for
    ``ax.legend`` (default: the axes' own); other keywords go to it
    (``frameon`` defaults to False). Returns the legend, or None with nothing
    to name. :func:`save` moves it like any other legend.

    ``below``: under the plot, centred, just past its tick labels and x label
    (placed by :func:`fit`), not beside it, so a grid of panels keeps narrow
    column gaps (Zhuoyang, 2026-10-28). Give ``ncols`` to set the labels side
    by side.
    """
    if handles is None:
        handles, labels = ax.get_legend_handles_labels()
    elif labels is None:
        labels = [h.get_label() for h in handles]
    if not handles:
        return None
    kw.setdefault("frameon", False)
    if below:                # first guess; fit() puts it past the x label
        kw.setdefault("loc", "upper center")
        kw.setdefault("bbox_to_anchor", (0.5, 0.0))
        kw.setdefault("borderaxespad", 0.0)
        kw.setdefault("columnspacing", 1.0)
    leg = ax.legend(handles, labels, handlelength=0, handletextpad=0, **kw)
    for h, t in zip(leg.legend_handles, leg.get_texts()):
        t.set_color(_handle_colour(h))
        h.set_visible(False)
    if below:
        leg._ps_below = True
    return leg


def _legend_below(leg, ax, axs, renderer, pad_frac):
    """Put ``leg`` (``text_legend(..., below=True)``) under ``ax``, centred,
    past the lowest text of its cell ``axs`` (tick labels, x label)."""
    bb = ax.get_window_extent(renderer)
    leg.set_visible(False)              # the cell's text without the legend
    try:
        y0 = min([bb.y0] + [a.get_tightbbox(renderer).y0 for a in axs
                            if a.get_visible()])
    finally:
        leg.set_visible(True)
    try:
        leg.set_loc("upper center")
    except AttributeError:              # matplotlib < 3.8
        leg._loc = 9
    leg.borderaxespad = 0.0
    leg.set_bbox_to_anchor((0.5, (y0 - bb.y0) / bb.height - pad_frac),
                           transform=ax.transAxes)


def _is_trace_legend(leg):
    """Whether ``leg`` names solid lines alone, each in a colour of its own:
    the legends :func:`text_legends` writes as text. One already text, or
    with markers, patches (scatters, histograms), dashed or dotted lines, or
    two entries in one colour keeps its samples, as the text alone could not
    tell its entries apart."""
    from matplotlib.colors import to_hex
    from matplotlib.lines import Line2D
    hs = list(leg.legend_handles) if leg is not None else []
    if not hs or leg.handlelength == 0:
        return False
    if not all(isinstance(h, Line2D) and h.get_linestyle() == "-"
               and h.get_linewidth() > 0 for h in hs):
        return False
    return len({to_hex(h.get_color()) for h in hs}) == len(hs)


def text_legends(fig):
    """Every trace legend in ``fig`` (:func:`_is_trace_legend`; figure
    legends too) redone by :func:`text_legend`, where it was. :func:`save`
    does this to every figure it writes."""
    owned = [(ax, ax.get_legend()) for ax in fig.axes]
    owned += [(fig, lg) for lg in list(fig.legends)]
    for owner, leg in owned:
        if not _is_trace_legend(leg):
            continue
        # the anchor is held already transformed (to display units): no second
        # transform on top
        kw = dict(loc=leg._loc, ncols=leg._ncols, frameon=leg.get_frame_on(),
                  bbox_to_anchor=leg._bbox_to_anchor,
                  bbox_transform=IdentityTransform(),
                  borderaxespad=leg.borderaxespad)
        if leg.get_title().get_text():
            kw["title"] = leg.get_title().get_text()
        labels = [t.get_text() for t in leg.get_texts()]
        if owner is fig:            # fig.legend adds a legend, not replaces
            fig.legends.remove(leg)
        new = text_legend(owner, list(leg.legend_handles), labels, **kw)
        if getattr(leg, "_ps_moved", False):
            new._ps_moved = True     # fit() placed it: placed again on save


def error_caps(fig, show=False):
    """Show or hide the end caps of every error bar in ``fig``: ``ax.errorbar``
    and ``ax.bar(yerr=...)`` alike, whatever ``capsize`` the script drew them
    with. Without caps, a SEM bar is the vertical line alone (Zhuoyang,
    2026-10-27). :func:`save` hides them (``caps=False``)."""
    from matplotlib.container import ErrorbarContainer
    for ax in fig.axes:
        for c in ax.containers:
            if isinstance(c, ErrorbarContainer):
                for cap in c.lines[1]:
                    cap.set_visible(show)


def _bar_point_artists(ax):
    """The points drawn over ``ax``'s bars: lines with markers (``'o'``, and
    ``'-o'`` pairs joining a unit's points) and scatters, not the error bars'
    own artists. Empty without bars."""
    from matplotlib.collections import PathCollection
    from matplotlib.container import BarContainer, ErrorbarContainer
    if not any(isinstance(c, BarContainer) for c in ax.containers):
        return []
    own = {id(a) for c in ax.containers if isinstance(c, ErrorbarContainer)
           for a in c.get_children()}
    pts = [ln for ln in ax.lines if id(ln) not in own
           and str(ln.get_marker()).lower() not in ("none", "", " ")]
    pts += [c for c in ax.collections
            if isinstance(c, PathCollection) and id(c) not in own]
    return pts


def _fit_y_to_bars(ax):
    """The y axis of ``ax`` narrowed to its bars and their error bars (with
    the points left out, a range fitted to them would dwarf the bars); never
    widened. Left alone for horizontal bars, log axes, a y axis shared with
    others and one that leaves out 0 (zoomed onto the bar tops)."""
    from matplotlib.container import BarContainer, ErrorbarContainer
    y0, y1 = ax.get_ylim()
    if (ax.get_yscale() != "linear" or y0 > y1 or not y0 <= 0 <= y1
            or len(ax.get_shared_y_axes().get_siblings(ax)) > 1
            or any(isinstance(c, BarContainer)
                   and getattr(c, "orientation", "vertical") != "vertical"
                   for c in ax.containers)):
        return
    ys = [0.0]                                    # bars start at 0
    for c in ax.containers:
        if isinstance(c, BarContainer):
            for p in c.patches:
                if p.get_visible():
                    ys += [p.get_y(), p.get_y() + p.get_height()]
        elif isinstance(c, ErrorbarContainer):
            for lc in c.lines[2]:                 # the SEM stems
                for seg in lc.get_segments():
                    seg = np.asarray(seg, float)
                    if seg.ndim == 2 and len(seg):   # a NaN bar's stem is empty
                        ys += list(seg[:, 1])
    ys = np.asarray(ys, float)
    ys = ys[np.isfinite(ys)]
    lo, hi = float(ys.min()), float(ys.max())
    pad = 0.06 * ((hi - lo) or 1.0)
    ax.set_ylim(max(y0, lo - pad if lo < 0 else lo),
                min(y1, hi + pad if hi > 0 else hi))


def bar_points(fig, show=True, alpha=POINT_ALPHA):
    """The points drawn over bars in ``fig`` (a line of markers alone or a
    scatter in an axes with bars: one point per session, animal, ...):
    shown at an opacity of at most ``alpha``, or hidden with the y axis
    fitted to the bars and their SEM. Shown again, they get back the y
    range the script gave them. :func:`save` calls it (``points``;
    Zhuoyang, 2026-10-28)."""
    for ax in fig.axes:
        pts = _bar_point_artists(ax)
        if not pts:
            continue
        if show:
            for a in pts:
                if getattr(a, "_ps_point_hidden", False):
                    a.set_visible(True)
                    a._ps_point_hidden = False
                a.set_alpha(min(1.0 if a.get_alpha() is None else a.get_alpha(),
                                alpha))
            if hasattr(ax, "_ps_point_ylim"):
                ax.set_ylim(ax._ps_point_ylim)
                del ax._ps_point_ylim
        else:
            shown = [a for a in pts if a.get_visible()]
            for a in shown:
                a.set_visible(False)
                a._ps_point_hidden = True
            if shown and not hasattr(ax, "_ps_point_ylim"):
                ax._ps_point_ylim = ax.get_ylim()
                _fit_y_to_bars(ax)


#: A trace's x label: "distance", "position" (on the track) or "time", then
#: what it runs from (from, since, relative to, after, ... the event), then
#: the unit in brackets.
_TRACE_LABEL = re.compile(
    r"^\s*(?P<word>distance|position|time)\b\s*(?P<what>[^()]*?)\s*"
    r"(?:\((?P<unit>[^()]*)\))?\s*$", re.I)
_TRACE_WHAT = re.compile(
    r"^(?:(?:from|since|relative|after|before|aligned|around|re|run|on|along)"
    r"\b.*)?$", re.I)
#: Units a trace's x label is written with -> the unit shown.
_TRACE_UNITS = {"s": "s", "sec": "s", "secs": "s", "second": "s",
                "seconds": "s", "ms": "ms", "min": "min", "frame": "frames",
                "frames": "frames", "cm": "cm"}


def trace_xlabel(label):
    """The x label of a trace over distance or time, as every pipeline writes
    it: "Distance (cm)", "Time (s)" (or "Time (frames)", "Time (min)", ...).

    The event the trace runs from leaves the label for the caption:
    "Distance from run-onset (cm)" -> "Distance (cm)", "Time from Reward (s)"
    -> "Time (s)". Track position is a distance too (his call, 2026-10-13):
    "Position (cm)" -> "Distance (cm)", so its traces get DIST_TRACE_IN. Other
    labels come back as they are: "Time to first lick (s)", "Time lag (s)",
    "First-lick distance (cm)", "Peak position (cm)", a distance in px or um.
    """
    m = _TRACE_LABEL.match(label or "")
    if not m or not _TRACE_WHAT.match(m["what"]):
        return label
    word = m["word"].capitalize()
    if word == "Position":
        word = "Distance"
    if m["unit"] is None:
        unit = "cm" if word == "Distance" else None
    else:
        unit = _TRACE_UNITS.get(m["unit"].strip().lower())
        if unit is None:
            return label            # px, um, cm/s, ...: not a trace on the track
    if word == "Distance" and unit != "cm":
        return label
    return f"{word} ({unit})" if unit else word


def _label_text(t):
    """``t``'s text as the script wrote it, before :func:`_wrap`."""
    s = t.get_text()
    return t._ps_orig if s and getattr(t, "_ps_wrapped", None) == s else s


def trace_labels(fig):
    """Write the x label of every trace over distance or time in ``fig`` as
    :func:`trace_xlabel` does. :func:`save` calls it."""
    for ax in fig.axes:
        if _is_colorbar(ax):
            continue
        old = _label_text(ax.xaxis.label)
        new = trace_xlabel(old)
        if new != old:
            ax.xaxis.label.set_text(new)


def _is_trace(ax):
    """Whether ``ax`` draws a trace: a line through five points or more (an
    axvline / axhline has two)."""
    return any(np.size(line.get_xdata()) >= 5 for line in ax.lines)


def _distance_axes(fig):
    """The axes of ``fig`` that draw a trace over distance: x label "Distance
    (cm)", or x shared with an axes labelled so (a twin, the panels above it
    in a column), and a line on it. See DIST_TRACE_IN."""
    main = [a for a in fig.axes if not _is_colorbar(a)]
    labelled = [a for a in main
                if _label_text(a.xaxis.label) == "Distance (cm)"]
    return {a for a in main if _is_trace(a)
            and any(a is b or a.get_shared_x_axes().joined(a, b)
                    for b in labelled)}


def _distance_ticks(fig, font_size):
    """At least three ticks along every trace over distance: 0, 100, 200 cm
    at 28 pt. matplotlib's own rule, one tick label per three font sizes of
    axis, leaves a DIST_TRACE_IN axis at 28 pt two ("0", "200"). Ticks a
    script set itself stay; ones set here are set again for a new font size.
    """
    room = int(DIST_TRACE_IN[0] * 72 // (3 * font_size))
    for ax in _distance_axes(fig):
        loc = ax.xaxis.get_major_locator()
        if type(loc) is AutoLocator or getattr(loc, "_ps_distance", False):
            loc = MaxNLocator(nbins=min(max(room, 3), 9),
                              steps=[1, 2, 2.5, 5, 10], min_n_ticks=3)
            loc._ps_distance = True
            ax.xaxis.set_major_locator(loc)


# ------------------------------------------------------------ significance --

#: A p value's asterisks, four at most in every pipeline (Zhuoyang,
#: 2026-11-06: "Maximum should be 4 asterisks (< 0.0001), which should be
#: consistently applied across pipelines"): (threshold, mark), smallest
#: first. The scripts' own p_stars / stars (2P, optopy, druginf) use the
#: same thresholds.
STAR_LEVELS = ((1e-4, "****"), (1e-3, "***"), (1e-2, "**"), (0.05, "*"))

#: Window bars over a trace (window_bars; GACH-GECO step10's novice / expert
#: and step14's Good / Bad traces): the y axis grown by WINDOW_ROOM of its
#: height above the traces for them, each bar WINDOW_GAP_S (data units, s)
#: short of its window's ends so neighbouring bars stay apart, and its
#: asterisks STAR_PITCH font sizes apart -- closer than Arial's 0.389 (its
#: asterisk's ink is 0.323 wide), so four over a 1-s window of a -1 to 4 s
#: trace in the 2.94-in box (0.59 in a window; "****" is 0.61 in at Arial's
#: spacing) stay clear of the next window's, at the font size of the rest
#: (Zhuoyang, 2026-11-06)
WINDOW_ROOM = 0.12
WINDOW_GAP_S = 0.08
STAR_PITCH = 0.35
#: window_bars(..., outside=True) (GACH-GECO step14's traces over ROIs,
#: Zhuoyang 2026-11-10: "a little above y axis"): the bars WINDOW_LIFT font
#: sizes above the top of the plot box, where the y axis ends, the y axis
#: left as it is; the panel's title WINDOW_TITLE_LIFT font sizes higher than
#: TITLE_PAD puts it, so the asterisks (their ink up to 0.43 font sizes over
#: the bar) stay clear of it
WINDOW_LIFT = 0.3
WINDOW_TITLE_LIFT = 0.6
#: window_bars(..., per_row=n) (GACH-GECO step11's 0.5-s windows, 2026-11-21:
#: a window there is about 21 pt wide, "****" in one row about 36 pt): at
#: most n asterisks side by side, the rest in rows above, STAR_ROW_PITCH font
#: sizes apart (an Arial asterisk's ink is 0.31 font sizes tall)
STAR_ROW_PITCH = 0.42


def p_stars(p, ns="n.s."):
    """``p``'s asterisks (STAR_LEVELS: * p < 0.05, ** < 0.01, *** < 0.001,
    **** < 0.0001), ``ns`` when p is 0.05 or more, "n/a" when undefined."""
    if p is None or not np.isfinite(p):
        return "n/a"
    for threshold, mark in STAR_LEVELS:
        if p < threshold:
            return mark
    return ns


def window_bars(ax, tests, room=WINDOW_ROOM, gap=WINDOW_GAP_S, outside=False,
                per_row=None):
    """A black bar at the top of ``ax`` over each window of ``tests`` (dicts
    with "t0", "t1" in data units and "p"; none where p is not finite), its
    asterisks above it (p_stars), none when n.s. (Zhuoyang, 2026-11-05 /
    -06). Call it once the traces are drawn and the x limits set: the y axis
    grows by ``room`` of its height above their range for the bars.
    ``outside`` (Zhuoyang, 2026-11-10): the bars WINDOW_LIFT font sizes above
    the plot box instead, past the top of the y axis, which is left as it is,
    and the title WINDOW_TITLE_LIFT font sizes higher (save() keeps it). The
    asterisks sit STAR_PITCH font sizes apart, their baseline 0.3 font sizes
    under the bar (an Arial asterisk's ink sits 0.42-0.73 font sizes above
    its baseline, so it clears the bar by about 3 pt), at FONT_SIZE, the size
    save() writes. ``per_row`` (2026-11-21): at most that many asterisks side
    by side, the rest in rows above, STAR_ROW_PITCH font sizes apart ("****"
    as two over two), for windows too narrow for one row; None: one row."""
    from matplotlib.lines import Line2D
    from matplotlib.transforms import offset_copy
    if outside:
        lift = WINDOW_LIFT * FONT_SIZE                    # points
        y_bar, coords = 1.0, ("data", "axes fraction")
        bar_tf = offset_copy(ax.get_xaxis_transform(), fig=ax.figure,
                             y=lift, units="points")
        ax._ps_title_lift = WINDOW_TITLE_LIFT
    else:
        lift = 0.0
        y0, y1 = ax.get_ylim()
        full = (y1 - y0) / (1 - room)
        y_bar, coords = y1 + 0.2 * room * full, "data"
        ax.set_ylim(y0, y0 + full)
    for t in tests:
        p = t.get("p", np.nan)
        if p is None or not np.isfinite(p):
            continue
        xs = [t["t0"] + gap, t["t1"] - gap]
        if outside:      # add_artist: the limits are left alone
            ax.add_artist(Line2D(xs, [y_bar, y_bar], transform=bar_tf,
                                 color="k", lw=2, solid_capstyle="butt",
                                 zorder=4, clip_on=False))
        else:
            ax.plot(xs, [y_bar, y_bar], color="k", lw=2,
                    solid_capstyle="butt", zorder=4)
        stars = p_stars(p, ns="")
        x = 0.5 * (t["t0"] + t["t1"])
        n_star = len(stars)
        w = per_row or max(n_star, 1)
        for k in range(n_star):        # one text each: STAR_PITCH apart
            row, col = divmod(k, w)
            n_in = min(w, n_star - row * w)        # asterisks in this row
            ax.annotate("*", (x, y_bar), xycoords=coords,
                        xytext=((col - (n_in - 1) / 2) * STAR_PITCH
                                * FONT_SIZE,
                                lift + (row * STAR_ROW_PITCH - 0.3)
                                * FONT_SIZE),
                        textcoords="offset points", ha="center",
                        va="baseline", fontsize=FONT_SIZE, zorder=4,
                        annotation_clip=False)


#: Significance over a bar comparison (sig_mark; Zhuoyang, 2026-11-21: "add
#: the asterisks or "n.s." at the top of the bar plot comparison: it should
#: be part of the plot, not the part of the title, so that I can crop out the
#: title"). Every pipeline (2P, optopy, druginf), the asterisks from the
#: signed-rank p unless the comparison has no pairs. Inside the plot box: a
#: black line from bar to bar SIG_TOP font sizes under the box's top (no
#: line with SIG_LINE False), the asterisks (STAR_PITCH apart, as
#: window_bars) or "n.s." on it; a further mark of the panel SIG_ROW font
#: sizes lower; the y axis grown so the bars, their SEM and the points stay
#: SIG_GAP font sizes under the lowest line (save() redoes it after hiding
#: or showing the points). Titles no longer carry the asterisks.
SIG_LINE = True
SIG_TOP = 0.85
SIG_ROW = 0.95
SIG_GAP = 0.3
SIG_NS = "n.s."


def sig_mark(ax, p, x0=0, x1=1, ns=SIG_NS, line=True):
    """The significance of bars ``x0`` vs ``x1`` (x in data units) at the
    top of the bar panel ``ax``, inside its plot box: a black line from one
    bar to the other, ``p``'s asterisks on it (p_stars), ``ns`` ("n.s.") when
    p is 0.05 or more, nothing when p is not finite. Several marks in a
    panel stack: the narrowest pairs lowest, each above the marks it
    overlaps or meets. Call it once the bars are
    drawn; save() places the marks again for the final y range, so a figure
    re-saved from its .fig.pickle keeps them. ``line=False``: the asterisks
    / "n.s." alone, centred over x0..x1, no line (a comparison of whole
    curves, e.g. GACH-GECO step16's cumulative error; Zhuoyang, 2026-11-24:
    "just the asterisks themselves"). Returns ``ax``."""
    marks = list(getattr(ax, "_ps_sig", []))
    marks.append(dict(x0=float(x0), x1=float(x1),
                      p=np.nan if p is None else float(p), ns=ns, line=bool(line)))
    ax._ps_sig = marks
    _draw_sig(ax)
    return ax


def _sig_box_h_pt(ax, axes_in=None):
    """The plot box height of ``ax`` in points, as fit() will set it."""
    box = (getattr(ax, "_ps_box_in", None) or axes_in
           or getattr(ax.figure, "_ps_axes_in", None) or AXES_IN)
    return float(box[1]) * 72.0


def sig_rows(pairs):
    """The row of each (x0, x1) pair's mark, 0 the lowest: the narrowest
    pairs placed first (left first among equals), each in the lowest row
    where no mark overlaps or meets it (two marks ending on one bar would
    read as one line), so pairs that do not meet share a row -- the rule of
    ACh-axon step11 GLM's pair brackets, his ask before 2026-11-21."""
    spans = [tuple(sorted((float(a), float(b)))) for a, b in pairs]
    rows = [None] * len(spans)
    for i in sorted(range(len(spans)),
                    key=lambda i: (spans[i][1] - spans[i][0], spans[i][0])):
        lo, hi = spans[i]
        placed = [j for j in range(len(spans)) if rows[j] is not None]
        r = 0
        while any(rows[j] == r and min(hi, spans[j][1]) >= max(lo, spans[j][0])
                  for j in placed):
            r += 1
        rows[i] = r
    return rows


def _sig_data_top(ax, ylim=None):
    """The highest y of what ``ax`` (and the axes sharing its y) draws, the
    marks left out: bar ends, SEM stems, visible points and lines. A bar's
    base (0) counts only inside ``ylim``: bars zoomed below 0 keep their
    range."""
    from matplotlib.container import BarContainer, ErrorbarContainer
    own = {id(a) for a in getattr(ax, "_ps_sig_artists", [])}
    ys = []
    for a in ax.get_shared_y_axes().get_siblings(ax):
        for c in a.containers:
            if isinstance(c, BarContainer):
                for p in c.patches:
                    if p.get_visible():
                        ys.append(p.get_y() + p.get_height())    # its end
                        if ylim is None or ylim[0] <= p.get_y() <= ylim[1]:
                            ys.append(p.get_y())                  # its base
            elif isinstance(c, ErrorbarContainer):
                for lc in c.lines[2]:
                    if lc.get_visible():
                        for seg in lc.get_segments():
                            seg = np.asarray(seg, float)
                            if seg.ndim == 2 and len(seg):   # a NaN bar's stem is empty
                                ys += list(seg[:, 1])
        for ln in a.lines:
            # data lines only: not axvline / axhline (axes coordinates)
            tf = ln.get_transform()
            if ln.get_visible() and id(ln) not in own and (
                    tf is a.transData or tf.contains_branch(a.transData)):
                try:
                    ys += list(np.asarray(ln.get_ydata(), float).ravel())
                except (TypeError, ValueError):
                    pass
        for col in a.collections:
            if col.get_visible() and id(col) not in own:
                off = np.asarray(col.get_offsets(), float)
                if off.ndim == 2 and off.shape[1] == 2 and \
                        col.get_offset_transform() is a.transData:
                    ys += list(off[:, 1])
    ys = np.asarray(ys, float)
    ys = ys[np.isfinite(ys)]
    return float(ys.max()) if ys.size else None


def _draw_sig(ax, axes_in=None, font_size=FONT_SIZE):
    """(Re)draw the sig_mark marks of ``ax`` and give them room in the y
    axis (see SIG_TOP / SIG_ROW / SIG_GAP)."""
    from matplotlib.lines import Line2D
    from matplotlib.transforms import offset_copy
    for a in getattr(ax, "_ps_sig_artists", []):
        try:
            a.remove()
        except (ValueError, NotImplementedError, AttributeError):
            pass
    ax._ps_sig_artists = []
    marks = [m for m in getattr(ax, "_ps_sig", []) if np.isfinite(m["p"])]
    if not marks:
        return
    fs = float(font_size)
    rows = sig_rows([(m["x0"], m["x1"]) for m in marks])
    n_rows = max(rows) + 1
    # room: the data SIG_GAP under the lowest line, the y axis grown upward
    # (from the range the script left it, so re-saving does not grow it)
    lim = ax.get_ylim()
    if getattr(ax, "_ps_sig_grown", None) == tuple(lim):
        lim = ax._ps_sig_before
    y0, y1 = lim
    if ax.get_yscale() == "linear" and y1 > y0:
        top = _sig_data_top(ax, (y0, y1))
        frac = ((SIG_TOP + SIG_ROW * (n_rows - 1) + SIG_GAP) * fs
                / _sig_box_h_pt(ax, axes_in))
        if top is not None and frac < 0.9:
            need = y0 + (max(top, y0) - y0) / (1.0 - frac)
            new = (y0, max(y1, need))
            ax.set_ylim(new)
            ax._ps_sig_before, ax._ps_sig_grown = (y0, y1), tuple(ax.get_ylim())
    blend = ax.get_xaxis_transform()            # x data, y axes fraction
    for m, r in zip(marks, rows):
        k = n_rows - 1 - r                      # rows down from the top
        down = -(SIG_TOP + SIG_ROW * k) * fs    # points under the box top
        tf = offset_copy(blend, fig=ax.figure, y=down, units="points")
        if SIG_LINE and m.get("line", True):
            ln = Line2D([m["x0"], m["x1"]], [1.0, 1.0], transform=tf,
                        color="k", lw=1.5, solid_capstyle="butt", zorder=4,
                        clip_on=False)
            ax.add_artist(ln)
            ax._ps_sig_artists.append(ln)
        x = 0.5 * (m["x0"] + m["x1"])
        stars = p_stars(m["p"], ns="")
        if stars:                               # one "*" each, STAR_PITCH apart
            for j in range(len(stars)):
                t = ax.annotate("*", (x, 1.0), xycoords=tf,
                                xytext=((j - (len(stars) - 1) / 2) * STAR_PITCH
                                        * fs, -0.3 * fs),
                                textcoords="offset points", ha="center",
                                va="baseline", fontsize=fs, zorder=4,
                                annotation_clip=False)
                ax._ps_sig_artists.append(t)
        else:
            t = ax.annotate(m["ns"], (x, 1.0), xycoords=tf,
                            xytext=(0, 0.15 * fs), textcoords="offset points",
                            ha="center", va="baseline", fontsize=fs,
                            zorder=4, annotation_clip=False)
            ax._ps_sig_artists.append(t)


def sig_marks(fig, axes_in=None, font_size=FONT_SIZE):
    """Place every sig_mark of ``fig`` again (save() calls it, after the
    points over the bars are shown or hidden)."""
    for ax in fig.axes:
        if getattr(ax, "_ps_sig", None):
            _draw_sig(ax, axes_in, font_size)


def _font_rc():
    """rcParams of the paper font (see :func:`_style`): FONT_FAMILY, math
    included, kept as text in the .pdf so Illustrator can edit it."""
    return {k: v for k, v in _style(FONT_SIZE).items()
            if k.startswith(("font.family", "font.sans", "mathtext.", "pdf.",
                             "ps.", "svg."))}


@contextmanager
def _paper_font(fig):
    """Draw ``fig`` in the paper font, whatever this session's rcParams say.

    Plain text finds its font when drawn, so rcParams are enough for it; math
    text ($R^2$) keeps the math font it was made with, so every text of
    ``fig`` is set to the paper's.
    """
    with matplotlib.rc_context(_font_rc()):
        for t in fig.findobj(Text):
            t.set_math_fontfamily(matplotlib.rcParams["mathtext.fontset"])
        yield


def _rasterize_heavy(fig, n_min):
    for c in fig.findobj(Collection):
        if isinstance(c, QuadMesh):
            c.set_rasterized(True)
            continue
        n = max(len(c.get_offsets()), len(c.get_paths()))
        if n > n_min:
            c.set_rasterized(True)


# -------------------------------------------------------------------- save --

#: Suffix of the figure kept beside the .png/.pdf for :func:`relayout`.
FIG_SUFFIX = ".fig.pickle"


def _stem(path):
    """``path`` without a figure suffix (.png, .pdf, ..., .fig.pickle)."""
    path = Path(path)
    if path.name.endswith(FIG_SUFFIX):
        return path.with_name(path.name[:-len(FIG_SUFFIX)])
    if path.suffix.lower() in _FIG_SUFFIXES:
        return path.with_suffix("")
    return path


def save(fig, path, formats=("png", "pdf"), dpi=DPI, axes_in=None,
         layout=True, unify_text=True, rasterize_min=RASTERIZE_MIN,
         close=False, keep_figure=True, font_size=None, panels=False,
         legend_text=True, caps=False, points=True, ylabel_lines=None,
         **savefig_kw):
    """Save ``fig`` as ``path``.png (to look at) and ``path``.pdf (to edit).

    ``path`` may end in .png/.pdf/.svg/... or have no suffix; the suffix is
    replaced by each of ``formats``. Other dots in the name are kept, so
    tags like ``up1.2_down0.8`` are safe. Before saving, all text is set to
    one size (``unify_text``; ``font_size``, default FONT_SIZE whatever
    rcParams say), every title is set TITLE_PAD font sizes above its plot, the
    x label of every trace over distance or time is written the one way
    (:func:`trace_xlabel`), a trace over distance gets at least three x ticks
    (:func:`_distance_ticks`), a legend of traces names them in their colours
    with no line samples (``legend_text``, :func:`text_legends`; Zhuoyang,
    2026-10-16), error bars lose their end caps unless ``caps`` is True
    (:func:`error_caps`; 2026-10-27), the points over bars are drawn at
    POINT_ALPHA at most, or left out with ``points=False`` (:func:`bar_points`;
    2026-10-28), the significance marks of :func:`sig_mark` are placed again
    with room for the bars as shown (2026-11-21), and the figure is laid out on fixed
    plot boxes (``layout``, see :func:`fit`; ``axes_in`` overrides the box
    size, except
    for traces over distance). An x label is wrapped into XLABEL_MAX_LINES
    (two) lines at most, past its box's sides where longer. A y label stays
    between the bottom of the text under its x axis and the top of its box,
    in one line or YLABEL_MAX_LINES (two), running down past the x axis's
    text when two are not enough (:func:`_fit_ylabel`; Zhuoyang,
    2026-11-06). ``ylabel_lines`` (2026-11-05: 1 kept every y label on one
    line, past the box's ends where longer) is retired with it, still taken
    and ignored, so the scripts that pass it run. All text is in
    the paper font (FONT_FAMILY, math included) whatever rcParams say, so a
    script needs no
    :func:`use_paper_style` for it. In the .pdf, text is editable and
    collections with more than ``rasterize_min`` elements are rasterized.

    Every figure is written at DPI: ``dpi`` is still accepted, from scripts
    that asked for less to save faster, and ignored, so panels from every
    script match in pixels as in inches.

    ``keep_figure`` also writes the figure itself, ``path``.fig.pickle, so
    :func:`relayout` can re-save it with another box size or font size
    without re-running the analysis that drew it.

    ``panels`` also writes every panel of the figure on its own, in the same
    formats, into the folder ``path``_panels (:func:`save_panels`): the whole
    figure to review, the panels to edit one by one in Illustrator. A
    :func:`relayout` of the figure writes them again.

    ``fig`` may also be an Axes; other keywords (e.g. ``transparent``) go to
    ``savefig``. Returns the paths written.
    """
    fig = fig.figure if isinstance(fig, Axes) else fig
    path = _stem(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    dpi = DPI                    # one dpi for every figure, see above
    font_size = font_size or FONT_SIZE
    # retired 2026-11-06 (see above); a figure saved with it before keeps
    # the number in its .fig.pickle, which nothing reads now
    del ylabel_lines

    # text is measured for the layout in the font it is saved in
    with _paper_font(fig):
        if legend_text:          # before the fonts and layout, which measure it
            text_legends(fig)
        error_caps(fig, show=caps)   # caps=True: the capsize the script drew
        bar_points(fig, show=points)
        sig_marks(fig, axes_in, font_size)   # room for them, points or not
        if unify_text:
            unify_fonts(fig, font_size)
        for ax in fig.axes:      # the title gap, for this font size (higher
            if not _is_colorbar(ax):     # over window_bars(outside=True))
                ax._set_title_offset_trans(
                    (TITLE_PAD + getattr(ax, "_ps_title_lift", 0.0))
                    * font_size)
        trace_labels(fig)
        _distance_ticks(fig, font_size)
        if layout:
            # text measured as each format draws it: a .png at dpi, a .pdf at 72
            at = [72.0 if ext.lstrip(".").lower() in _VECTOR_FORMATS
                  else float(dpi) for ext in formats]
            fit(fig, axes_in, font_size=font_size, dpi=at)
        if rasterize_min:
            _rasterize_heavy(fig, rasterize_min)
        # what relayout() needs to save it the same way again
        fig._ps_save_kw = dict(formats=tuple(formats), dpi=dpi, layout=layout,
                               unify_text=unify_text,
                               rasterize_min=rasterize_min,
                               font_size=font_size, panels=panels,
                               legend_text=legend_text, caps=caps,
                               points=points, **savefig_kw)

        written = []
        for ext in formats:
            out = path.parent / f"{path.name}.{ext.lstrip('.')}"
            # "tight", unless a y label runs past its box (see _crop)
            box = _crop(fig, 72.0 if ext.lstrip(".").lower() in _VECTOR_FORMATS
                        else float(dpi))
            fig.savefig(out, dpi=dpi, bbox_inches=box, pad_inches=0.05,
                        **savefig_kw)
            written.append(out)
        if keep_figure:
            out = path.parent / f"{path.name}{FIG_SUFFIX}"
            try:
                with open(out, "wb") as fh:
                    pickle.dump(fig, fh)
                written.append(out)
            except Exception as e:  # e.g. a lambda tick formatter cannot pickle
                out.unlink(missing_ok=True)
                warnings.warn(f"paper_style.save: figure not kept for relayout "
                              f"({type(e).__name__}: {e})")
        if panels:
            written += save_panels(fig, path, formats=formats, dpi=dpi,
                                   **savefig_kw)
    if close:
        plt.close(fig)
    return written


def load(path):
    """The figure :func:`save` kept for ``path`` (.png, .pdf, .fig.pickle or
    no suffix). Its axes can be edited before saving it again."""
    with open(_stem(path).with_name(_stem(path).name + FIG_SUFFIX), "rb") as fh:
        return pickle.load(fh)


def relayout(path, axes_in=None, font_size=None, close=True, **save_kw):
    """Re-save a saved figure with another plot box size or font size.

    No analysis is re-run: the figure :func:`save` kept beside ``path`` is
    loaded, laid out again and written over its .png/.pdf (and .fig.pickle),
    with the formats it was first saved with unless ``save_kw`` says
    otherwise, and as :func:`save` writes figures now: FONT_SIZE (unless
    ``font_size``), DPI, the TITLE_PAD title gap, trace labels and
    DIST_TRACE_IN boxes. So a relayout brings a figure saved before these to
    the style of the others. Returns the figure only when ``close=False`` (to
    look at it), else the paths written. A figure first saved with
    ``panels=True`` gets its panels written again; ``panels=True`` here adds
    them to one that was not.

        ps.relayout(r'...\\pooledHeatmap_<tag>.png')
        ps.relayout(r'...\\pooledHeatmap_<tag>.png', axes_in=(3, 3))
        ps.relayout(r'...\\pooledHeatmap_<tag>', font_size=10)
    """
    fig = load(path)
    written = resave(fig, path, axes_in=axes_in, font_size=font_size,
                     close=close, **save_kw)
    return written if close else fig


def resave(fig, path, axes_in=None, font_size=None, close=False, **save_kw):
    """Save ``fig`` (from :func:`load`, edited or not) as :func:`save` first
    saved it -- formats, panels, caps, points -- unless ``save_kw`` says
    otherwise, in the paper style as it is now (FONT_SIZE unless
    ``font_size``). ``path`` may be the figure's own or a new one. Returns
    the paths written. edit_saved_figure.py at the repo root uses it."""
    kw = {**getattr(fig, "_ps_save_kw", {}), **save_kw}
    kw["font_size"] = font_size or FONT_SIZE
    # the paper style for this save only, whatever this session has set
    with matplotlib.rc_context(_style(kw["font_size"])):
        return save(fig, path, axes_in=axes_in, close=close, **kw)


# ------------------------------------------------------------------ panels --

#: Longest path Windows opens while long paths are off (MAX_PATH less the
#: closing NUL). Panel file names are cut to keep their paths within it.
MAX_PATH = 259
#: Longest FOLDER path Windows creates with long paths off (MAX_PATH less
#: room for an 8.3 file name); past it a default panels folder drops its
#: trailing "_<N>sess_<M>anm" (2026-11-21: GACH-GECO step10's TAG folder left
#: its novice / expert panels folder 252 characters long)
MAX_DIR = 247
#: Fewest characters a panel file name should keep (number included) before
#: the default panels folder is shortened as above
PANEL_ROOM_MIN = 12

#: Longest panel file name, number included, extension not: names stay short
#: and come out alike however deep the folder sits.
PANEL_NAME_MAX = 30

#: The panels of <name>.png go to the folder <name><PANEL_DIR_SUFFIX>.
PANEL_DIR_SUFFIX = "_panels"


def _has_content(ax):
    """Whether ``ax`` draws anything: an axis, a title, a legend or an artist."""
    if ax.axison or ax.get_legend() is not None:
        return True
    if any(t.get_visible() and t.get_text()
           for t in (ax.title, ax._left_title, ax._right_title)):
        return True
    return any(a.get_visible() for a in (*ax.lines, *ax.collections,
                                          *ax.patches, *ax.images, *ax.texts,
                                          *ax.artists, *ax.tables,
                                          *ax.child_axes))


def panel_axes(fig):
    """The panels of ``fig`` in reading order, each a list of its axes.

    A panel is a plot box with what belongs to it: twin axes, colorbars,
    any axes drawn inside its box (an inset) and its :func:`pair_panels`
    copy. Every other axes is a panel of its own -- one per cell of a
    :func:`subplots` grid. Hidden axes and axes
    that draw nothing (a spare cell turned off with ``ax.axis('off')``) are
    left out. Each list starts with the panel's own plot box; panels are
    ordered by rows from the top, then left to right, and panels with no axis
    drawn (a text or legend column) come last.
    """
    axs = [a for a in fig.axes if a.get_visible()]
    up = {a: a for a in axs}

    def root(a):
        while up[a] is not a:
            a = up[a]
        return a

    def join(host, a):  # a's panel into host's
        if host in up and a in up and root(a) is not root(host):
            up[root(a)] = root(host)

    for a in axs:
        for twin in a._twinned_axes.get_siblings(a):
            join(a, twin)
        # a colorbar goes with the axes of what it maps
        cb = getattr(a, "_colorbar", None)
        host = getattr(getattr(cb, "mappable", None), "axes", None)
        if host is None:
            parents = (getattr(a, "_colorbar_info", None) or {}).get("parents")
            if parents is not None:
                parents = list(parents) if np.iterable(parents) else [parents]
                host = parents[0] if parents else None
        if host is not None:
            join(host, a)
        # a bar panel's copy elsewhere in the figure goes with it, saved
        # beside it (pair_panels)
        copy = getattr(a, "_ps_pair", None)
        if copy is not None:
            join(a, copy)

    # an axes inside another's box (an inset, or a twin made by hand) goes
    # with it; a box holding more than one panel is a backdrop, not a host
    box = {a: a.get_position() for a in axs}
    eps = 1e-6

    def inside(p, q):
        return (q.x0 - eps <= p.x0 and p.x1 <= q.x1 + eps
                and q.y0 - eps <= p.y0 and p.y1 <= q.y1 + eps)

    main = [a for a in axs if not _is_colorbar(a)]
    held = {b: {root(a) for a in main
                if root(a) is not root(b) and inside(box[a], box[b])}
            for b in main}
    for a in main:
        hosts = [b for b in main if root(a) in held[b] and len(held[b]) == 1]
        if hosts:
            join(min(hosts, key=lambda b: box[b].width * box[b].height), a)

    groups = {}
    for a in axs:
        groups.setdefault(root(a), []).append(a)
    panels = [[r] + [a for a in g if a is not r] for r, g in groups.items()
              if any(_has_content(a) for a in g)]

    rows = []
    for p in sorted(panels, key=lambda p: -box[p[0]].y1):
        b = box[p[0]]
        if rows:
            first = box[rows[-1][0][0]]
            if first.y1 - b.y1 < 0.5 * min(first.height, b.height):
                rows[-1].append(p)
                continue
        rows.append([p])
    ordered = [p for row in rows for p in sorted(row, key=lambda p: box[p[0]].x0)]
    return sorted(ordered, key=lambda p: not any(a.axison for a in p))


def _orig_text(t):
    """``t``'s text as the script wrote it (before :func:`_wrap`), on one line."""
    if t is None or not t.get_visible():
        return ""
    s = t.get_text()
    if s and getattr(t, "_ps_wrapped", None) == s:
        s = t._ps_orig
    return " ".join(s.split())


def _panel_label(axs, first="title"):
    """What a panel is about: its title, else its axis labels (the labels
    first with ``first="label"``), else what it holds ("legend", "text")."""
    titles = [t for a in axs for t in (a.title, a._left_title, a._right_title)]
    labels = [t for a in axs for t in (a.yaxis.label, a.xaxis.label)]
    for t in (titles + labels if first == "title" else labels + titles):
        s = _orig_text(t)
        if s:
            return s
    held = [k for k, on in (
        ("legend", any(a.get_legend() is not None for a in axs)),
        ("text", any(len(a.texts) for a in axs))) if on]
    return "-".join(held) or "panel"


def _slug(s):
    """``s`` as a file-name piece: lower case, ASCII, words joined by '-'."""
    for a, b in (("Δ", "delta "), ("%", " pct "), ("µ", "u"), ("μ", "u")):
        s = s.replace(a, b)
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode()
    return re.sub(r"[^0-9a-z]+", "-", s.lower()).strip("-")


def _cut(slug, n):
    """``slug`` cut to ``n`` characters, at a word break when one is near."""
    if n <= 0:
        return ""
    if len(slug) <= n:
        return slug
    i = slug.rfind("-", 0, n + 1)
    return slug[:i] if i >= n // 2 else slug[:n].rstrip("-")


def _panel_names(panels, room):
    """``NN_<title>`` for each panel, ``room`` characters at most.

    Panels whose titles start alike, so that their names would differ only in
    the number, are named from their axis labels instead -- when the labels
    tell them apart.
    """
    width = max(2, len(str(len(panels))))

    def names(first):
        out = []
        for i, axs in enumerate(panels, 1):
            num = f"{i:0{width}d}"
            slug = _cut(_slug(_panel_label(axs, first)), room - len(num) - 1)
            out.append(f"{num}_{slug}" if slug else num)
        return out

    by_title, by_label = names("title"), names("label")
    alike = {}
    for i, n in enumerate(by_title):
        alike.setdefault(n.partition("_")[2], []).append(i)
    for idx in alike.values():
        alt = {by_label[i].partition("_")[2] for i in idx}
        if len(idx) > 1 and len(alt) == len(idx):
            for i in idx:
                by_title[i] = by_label[i]
    return by_title


def _z_len(path):
    """Length of ``path``, made absolute, as Windows writes it on Z:.

    On the Mac the share is mounted at ZDRIVE_MOUNT (see Utilities/paths.py),
    a longer prefix than 'Z:'; measuring as Windows does gives the panels the
    same names on both computers.
    """
    s = os.path.abspath(str(path))
    if not sys.platform.startswith("win"):
        mount = os.environ.get("ZDRIVE_MOUNT", "/Volumes/yw-lab$")
        if s.startswith(mount):
            return len(s) - len(mount) + len("Z:")
    return len(s)


def save_panels(fig, path, formats=("png", "pdf"), dpi=DPI, folder=None,
                **savefig_kw):
    """Save each panel of ``fig`` on its own, to edit one by one.

    Every panel (:func:`panel_axes`; a figure-level legend is one too) is
    written to ``folder``, by default ``path``_panels beside the figure, once
    per format: cropped to the panel with its title, labels, legend and
    colorbar, at the box size and layout it has in the figure. Nothing else is
    drawn -- no other panel, no suptitle. Files are named ``NN_<title>``,
    numbered in reading order, and kept short enough to open with Windows
    long paths off (:data:`MAX_PATH`). Files of those names are replaced;
    nothing else in the folder is touched, so an edited copy is safe only
    under another name.

    A figure of one panel is left alone. A panel that fails to save gives a
    warning, not an error, so it never stops a long run. Text is in the paper
    font (FONT_FAMILY) and stays editable in the .pdf whatever rcParams say.
    ``fig`` is left as it was. Returns the paths written.

    For a figure :func:`save` kept, with no re-run:

        ps.save_panels(ps.load(png_path), png_path)
    """
    fig = fig.figure if isinstance(fig, Axes) else fig
    items = panel_axes(fig)
    legends = [lg for lg in fig.legends if lg.get_visible()]
    if len(items) + len(legends) < 2:
        return []

    stem = _stem(path)
    exts = [e.lstrip(".") for e in formats]
    if folder is not None:
        folder = Path(folder)
    else:
        folder = stem.parent / f"{stem.name}{PANEL_DIR_SUFFIX}"
        # a folder Windows cannot make (MAX_DIR), or one leaving the file
        # names under PANEL_ROOM_MIN characters: without the figure's
        # "_<N>sess_<M>anm" (the figure keeps it)
        if (_z_len(folder) > MAX_DIR
                or MAX_PATH - _z_len(folder) - 2 - max(len(e) for e in exts)
                < PANEL_ROOM_MIN):
            short = re.sub(r"_\d+sess_\d+anm$", "", stem.name)
            if short != stem.name:
                folder = stem.parent / f"{short}{PANEL_DIR_SUFFIX}"
    room = min(PANEL_NAME_MAX,
               MAX_PATH - _z_len(folder) - 2 - max(len(e) for e in exts))
    n_all = len(items) + len(legends)
    if room < max(2, len(str(n_all))):
        warnings.warn(f"paper_style.save_panels: no room for file names in "
                      f"{folder} ({_z_len(folder)} characters); panels not "
                      f"saved -- pass a shorter folder=")
        return []
    names = _panel_names(items, room)
    width = max(2, len(str(n_all)))
    names += [f"{i:0{width}d}_legend"[:room]
              for i in range(len(items) + 1, n_all + 1)]
    try:
        folder.mkdir(parents=True, exist_ok=True)
    except OSError as err:     # e.g. a path past MAX_DIR: warn, never stop a run
        warnings.warn(f"paper_style.save_panels: cannot make {folder} "
                      f"({_z_len(folder)} characters; {err}); panels not "
                      f"saved -- pass a shorter folder=")
        return []

    jobs = [{id(a) for a in axs} for axs in items] + [{id(lg)} for lg in legends]
    # a panel with a pair_panels copy: (its own axes, the copy's axes, copy)
    pairs = [_pair_parts(axs) for axs in items] + [None] * len(legends)
    shown = [a for a in fig.axes if a.get_visible()]
    shown += [x for x in (*fig.texts, *fig.legends, *fig.lines, *fig.patches,
                          *fig.images, *fig.artists) if x.get_visible()]
    # no layout engine while saving (tight_layout leaves one that does
    # nothing), so a raster save with a given box draws only that box
    engine = getattr(fig, "_layout_engine", None)
    written = []
    # the paper font and editable text, also for a figure loaded in a session
    # that never called use_paper_style()
    with _paper_font(fig):
        try:
            fig._layout_engine = None
            for name, keep, pair in zip(names, jobs, pairs):
                for x in shown:
                    x.set_visible(id(x) in keep)
                # the copy beside its panel for this file, put back after
                moved = _beside(fig, *pair) if pair else {}
                try:
                    for ext in exts:
                        out = folder / f"{name}.{ext}"
                        try:
                            # bbox "tight" would render the whole figure at
                            # dpi first: for a big figure at 300 dpi, a GB
                            # per panel
                            box = (_crop(fig, 72.0)
                                   if ext.lower() in _VECTOR_FORMATS
                                   else _ink_bbox(fig, dpi).padded(0.05))
                            fig.savefig(out, dpi=dpi, bbox_inches=box,
                                        pad_inches=0.05, **savefig_kw)
                            written.append(out)
                        except Exception as e:
                            warnings.warn(f"paper_style.save_panels: {out} "
                                          f"not saved ({type(e).__name__}: "
                                          f"{e})")
                finally:
                    for a, pos in moved.items():
                        a.set_position(pos)
        finally:
            fig._layout_engine = engine
            for x in shown:
                x.set_visible(True)
    return written


def _pair_parts(axs):
    """For a panel of :func:`panel_axes` holding a :func:`pair_panels` copy:
    (its own axes -- the plot box, its twins and insets --, the copy's axes,
    the copy); None for any other panel."""
    copy = getattr(axs[0], "_ps_pair", None)
    if copy is None or copy not in axs:
        return None
    hb = axs[0].get_position()

    def on_host(b):                       # overlaps the panel's own box
        return not (b.x1 <= hb.x0 or b.x0 >= hb.x1
                    or b.y1 <= hb.y0 or b.y0 >= hb.y1)

    own = [a for a in axs if on_host(a.get_position())]
    other = [a for a in axs if a not in own]
    return (own, other, copy) if other else None


def _beside(fig, own, other, copy, gap=PAIR_GAP_IN):
    """Move the axes ``other`` (a panel's :func:`pair_panels` copy) beside
    the axes ``own`` for the panel's file: ``gap`` inches right of all that
    ``own`` draws, the two plot boxes bottom-aligned. Returns the moved
    axes' positions before, to put back."""
    from matplotlib.backends.backend_agg import RendererAgg
    renderer = RendererAgg(1, 1, fig.dpi)
    right = max(a.get_tightbbox(renderer).x1 for a in own)
    left = min(a.get_tightbbox(renderer).x0 for a in other)
    dx = (right + gap * fig.dpi - left) / fig.bbox.width
    dy = own[0].get_position().y0 - copy.get_position().y0
    before = {a: a.get_position() for a in other}
    for a, pos in before.items():
        a.set_position(pos.translated(dx, dy))
    return before


def _axis_label_boxes(axes, renderer):
    """Full extents of the visible axis labels of ``axes``, in pixels.

    matplotlib's get_tightbbox measures an axis label as one pixel along its
    axis (``for_layout_only``), so a label longer than its box -- a y label
    hanging down toward (or past) the x axis's text, a long x label, see
    :func:`_tidy_text` -- would get no room and be cropped off.
    :func:`fit` and the crops add these boxes. Call after get_tightbbox, which
    puts the labels in place.
    """
    out = []
    for ax in axes:
        if not (ax.get_visible() and ax.axison):
            continue
        for axis in (ax.xaxis, ax.yaxis):
            lab = axis.label
            if axis.get_visible() and lab.get_visible() and lab.get_text():
                out.append(lab.get_window_extent(renderer))
    return out


def _ink_bbox(fig, dpi, tight=False):
    """Where ``fig``'s visible artists draw at ``dpi``, in inches -- what
    savefig's bbox_inches="tight" finds, axis labels at their full length
    (:func:`_axis_label_boxes`), measured without its figure-sized pixel
    buffer: text is measured by a 1 x 1 Agg renderer at ``dpi``.

    ``tight``: "tight" itself when the labels reach no further than it does,
    so a figure without an over-long label is cropped as savefig crops it.
    """
    from matplotlib.backends.backend_agg import RendererAgg
    old = fig.dpi
    _set_dpi(fig, dpi)
    try:
        renderer = RendererAgg(1, 1, dpi)
        bare = fig.get_tightbbox(renderer)
        labels = [Bbox(b.get_points() / dpi)
                  for b in _axis_label_boxes(fig.axes, renderer)]
        full = _union([bare] + labels)
        if tight and np.allclose(full.bounds, bare.bounds):
            return "tight"
        return full
    finally:
        _set_dpi(fig, old)


def _crop(fig, dpi, pad=0.05):
    """savefig's ``bbox_inches`` for ``fig`` drawn at ``dpi``: "tight", or the
    box that also holds a label longer than its plot box, padded by ``pad``
    inches as "tight" is."""
    box = _ink_bbox(fig, dpi, tight=True)
    return box if isinstance(box, str) else box.padded(pad)
