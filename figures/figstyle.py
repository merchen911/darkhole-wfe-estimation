"""One house style for every figure (added 2026-10-22, figure-integration pass).

Why: the figures were drawn at widths from 5.7 to 13.4 inches with the same 9.5 pt base font, so
printed at journal width their text ranged from 5.0 to 11.9 pt. Every figure is now drawn at its
PRINT size, so a point in matplotlib is a point on the page:

    FULL   = 180 mm (7.09 in)  multi-panel figures
    SINGLE = 120 mm (4.72 in)  single-panel figures

and the text sizes below are the printed sizes (7-7.5 pt; nothing under 6 pt).

Names, colours and labels agreed for the images (no run ids, no working figure numbers):
    TEAL  range-trained network      PLUM  flux-matched network
    AMBER flux-matched linear        GREY  mixed-fit linear ("one map for all fluxes")
    INK   text, neutral marks, ratios that mix two estimators, crossover markers

Import with `from figstyle import *` after `sys.path.insert(0, ROOT)`, then call `apply()`.
"""
from __future__ import annotations
import sys as _sys
from pathlib import Path as _Path
_ROOT = _Path(__file__).resolve().parents[1]          # the repository root (README.md, "Layout")
_sys.path[:0] = [str(_ROOT / _d) for _d in ('linear', 'analysis', 'figures')] + [str(_ROOT)]   # code folders importable by name

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter, NullLocator

TEAL, PLUM, AMBER, GREY, INK = "#0f766e", "#7c3aed", "#b45309", "#94a3b8", "#334155"
GREY_DARK = "#64748b"           # same hue as GREY, for grey TEXT that must stay readable

MM = 1 / 25.4
# 2026-11-16: every figure is drawn at the width at which
# the manuscript shows it, \linewidth of sn-jnl = 31pc = 131.2 mm, so a point here is a point on the
# page, and every text is 8 pt (guideline: one typeface and one size in all figures; panel letters in
# the same size). figtext.py enforces the size at save time from the real size of the saved PNG.
FULL = 31 * 12 / 72.27          # 31pc = 5.15 in = 131.2 mm  (was 180 mm)
SINGLE = FULL                   # every figure spans the text width in the manuscript (was 120 mm)

FS = 8.0                        # one size for all text (was 7.5 / 6.8 / 6.6 / 6.4 / 9.5)
FS_TICK = 8.0
FS_LEGEND = 8.0
FS_NOTE = 8.0
FS_LETTER = 8.0

# the agreed labels -- one wording everywhere (verification finding V17)
RMSE_LABEL = "WFE RMSE, eroded pupil [nm]"
M_LABEL = r"stellar magnitude $m$ (fainter →)"
PHOTON_LABEL = "photons per frame"
NAME = {
    "range": "range-trained network",
    "fmnet": "flux-matched network",
    "fmlin": "flux-matched linear",
    "mixed": "mixed-fit linear",
}


def apply():
    plt.rcParams.update({
        "font.size": FS, "axes.labelsize": FS, "axes.titlesize": FS,
        "xtick.labelsize": FS_TICK, "ytick.labelsize": FS_TICK, "legend.fontsize": FS_LEGEND,
        "legend.title_fontsize": FS_LEGEND,
        "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.minor.width": 0.4, "ytick.minor.width": 0.4,
        "xtick.major.size": 2.8, "ytick.major.size": 2.8, "xtick.minor.size": 1.6, "ytick.minor.size": 1.6,
        "lines.linewidth": 1.3, "lines.markersize": 3.6, "patch.linewidth": 0.6,
        "axes.grid": True, "grid.alpha": 0.25, "grid.linewidth": 0.5,
        "axes.spines.top": False, "axes.spines.right": False,
        "legend.frameon": True, "legend.framealpha": 0.92, "legend.edgecolor": "#cbd5e1",
        "legend.borderpad": 0.35, "legend.handlelength": 1.8, "legend.labelspacing": 0.3,
        "mathtext.default": "it",
        "figure.dpi": 100, "savefig.dpi": 300, "savefig.bbox": "tight", "savefig.pad_inches": 0.03,
        "image.interpolation": "nearest",
    })


def letter(ax, s, x=-0.02, y=1.02, **kw):
    """Bold panel letter at the top-left corner, outside the axes."""
    ax.text(x, y, s, transform=ax.transAxes, fontsize=FS_LETTER, fontweight="bold",
            ha="right", va="bottom", color="black", **kw)


def title(ax, letter_, text, pad=3, **kw):
    """'a' + short panel title, left-aligned (the letter in bold)."""
    t = rf"$\mathbf{{{letter_}}}$   {text}" if letter_ else text
    ax.set_title(t, loc="left", fontsize=FS, pad=pad, **kw)


def plain_log_ticks(ax, axis="y", ticks=(0.5, 1, 2, 5, 10, 20, 50)):
    """Plain-number major ticks on a log axis (1, 2, 5, 10, 20 nm), no minor labels (finding V15)."""
    a = ax.yaxis if axis == "y" else ax.xaxis
    lo, hi = sorted(ax.get_ylim() if axis == "y" else ax.get_xlim())
    keep = [t for t in ticks if lo <= t <= hi]
    a.set_major_locator(FixedLocator(keep))
    a.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    a.set_minor_formatter(NullFormatter())


def photon_axis(ax, ticks=(1e7, 1e6, 1e5, 1e4, 1e3), label=PHOTON_LABEL):
    """photon_axis.add_photon_axis at house sizes. Pass ticks=(1e6, 1e5, 1e4) where the x axis
    also carries a 'noiseless' slot, so no photon count is printed above it (finding F4/V5)."""
    from photon_axis import add_photon_axis
    sec = add_photon_axis(ax, ticks=ticks, label=label)
    sec.xaxis.label.set_size(FS)
    sec.tick_params(labelsize=FS_TICK, width=0.6, length=2.8)
    sec.xaxis.labelpad = 3
    return sec


# ------------------------------------------------------------------ the noiseless level on an m axis
NOISELESS_X = 1.4               # where the noiseless level is drawn; NOT a magnitude


def noiseless_axis(ax, m_ticks=(3, 4, 5, 6, 7, 8, 9, 10), xmax=10.45, brk=2.3, band=True):
    """Give an m axis a separate 'noiseless' slot left of an axis break.

    The noiseless level used to be drawn at x = 0 on the magnitude axis, and the photon twin axis
    then assigned it 3.9e7 photons per frame (finding F4/V5). It is not a magnitude: it is the
    frame without photon noise. Draw it at NOISELESS_X and never connect it to the measured
    magnitudes with a line.
    """
    ax.set_xlim(NOISELESS_X - 0.75, xmax)
    ax.set_xticks([NOISELESS_X, *m_ticks])
    ax.set_xticklabels(["noise-\nless", *[f"{t:g}" for t in m_ticks]])
    # break marks on the bottom spine
    d = 0.012
    for x in (brk - 0.12, brk + 0.12):
        xa = (x - ax.get_xlim()[0]) / (ax.get_xlim()[1] - ax.get_xlim()[0])
        ax.plot([xa - d, xa + d], [-0.018, 0.018], transform=ax.transAxes, color="black",
                lw=0.7, clip_on=False, zorder=6)
    ax.axvline(brk, color="white", lw=3.0, zorder=0.5)   # gap in the grid behind the break
    if band:      # the slot is shaded: the range-trained network never saw noiseless frames
        ax.axvspan(ax.get_xlim()[0], brk, color="#eef2f6", zorder=0, lw=0)


def xpos(levels):
    """Plot positions for a list of levels in which 0 means noiseless."""
    lv = np.asarray(levels, float)
    return np.where(lv <= 0, NOISELESS_X, lv)


def save(fig, path, **kw):
    fig.savefig(path, **kw)
    return path
