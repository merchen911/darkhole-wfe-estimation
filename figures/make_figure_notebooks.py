#!/usr/bin/env python
"""Generate one editable Jupyter notebook per manuscript figure.

The figures currently come out of `make_paper_figures.py` and three `run_*.py` scripts, which
is fine for regenerating them and useless for *changing* them. These notebooks split each figure
into the same four steps — setup, load, plot, save — so the plotting cell can be edited in
isolation without touching data loading, and re-run cheaply.

One notebook per figure, on purpose: a single notebook holding seven figures means re-running
unrelated cells (and, for Fig 4, reloading a checkpoint) every time one plot is adjusted.

    python figures/make_figure_notebooks.py            # write notebooks/
    python figures/make_figure_notebooks.py --force    # overwrite notebooks that already exist
    python figures/make_figure_notebooks.py --force --only fig3_noise_scaling.ipynb   # just one (outputs of the rest kept)
"""
from __future__ import annotations
import sys as _sys
from pathlib import Path as _Path
_ROOT = _Path(__file__).resolve().parents[1]          # the repository root (README.md, "Layout")
_sys.path[:0] = [str(_ROOT / _d) for _d in ('linear', 'analysis', 'figures')] + [str(_ROOT)]   # code folders importable by name

import argparse
import json
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
OUT = HERE / "notebooks"


def _lines(src):
    """nbformat wants a list of lines that each END with \\n (except the last).

    Splitting on "\\n" without keeping the terminator produces a notebook that *looks* right in
    the JSON and executes as a single concatenated line inside Jupyter. Use keepends.
    """
    return src.strip("\n").splitlines(keepends=True)


def md(src): return {"cell_type": "markdown", "metadata": {}, "source": _lines(src)}


def code(src):
    return {"cell_type": "code", "execution_count": None, "metadata": {},
            "outputs": [], "source": _lines(src)}


def notebook(cells):
    # nbformat >= 4.5 requires a unique id per cell; deterministic so regeneration is a clean diff
    cells = [{**c, "id": f"cell-{i:02d}"} for i, c in enumerate(cells)]
    return {"cells": cells, "nbformat": 4, "nbformat_minor": 5,
            "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python",
                                        "name": "python3"},
                         "language_info": {"name": "python"}}}


# --------------------------------------------------------------------------- shared cells
SETUP = """
# --- setup: run once -------------------------------------------------------------------
%matplotlib inline
import sys, json, csv
from pathlib import Path
import numpy as np
import matplotlib, matplotlib.pyplot as plt

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
R = ROOT / "results"
import os
if os.environ.get("UL_LINEAR_V2") == "1":     # linear recipe v2: inputs through results/_v2_view (links to the *_v2 files)
    R = ROOT / "results" / "_v2_view"
sys.path[:0] = [str(ROOT / d) for d in ("figures", "linear", "analysis")] + [str(ROOT)]   # code folders
from photon_axis import fmt as photon_fmt                     # magnitude <-> photons/frame
import figstyle as fs                                          # house style, shared by every figure
import figtext; figtext.install()                              # Liberation Sans, sentence-case labels (figtext.py)
from figstyle import (TEAL, PLUM, AMBER, GREY, GREY_DARK, INK, FULL, SINGLE,
                      RMSE_LABEL, M_LABEL, FS, FS_NOTE, FS_LEGEND)

# ---- STYLE: figstyle.py holds the palette, the print widths and the text sizes. Figures are drawn
# at PRINT size (FULL = 180 mm, SINGLE = 120 mm), so a point here is a point on the page.
fs.apply()
# Names printed in the figures (agreed 2026-10-22; no run ids, no working figure numbers in images):
#   range-trained network  = one network trained on m ~ U(3, 10)               (run e021)
#   flux-matched network   = a network trained at one magnitude                 (e044 / e045 / e046)
#   flux-matched linear    = PCA(500) -> ridge on sqrt(I), refit at each flux
#   mixed-fit linear       = PCA -> ridge on log(1 + I), one map for all fluxes
SIGNAL_RMS_NM = 19.474      # predict-zero baseline on the 1px-eroded mask
DL_CLEAN_NM   = 1.807       # range-trained network (e021), noiseless, same mask, 5-fold mean
print("root:", ROOT)
"""

SAVE_TMPL = """
# --- save ------------------------------------------------------------------------------
out = R / "{fname}"
fig.savefig(out)
print("wrote", out, f"({{out.stat().st_size/1024:.0f}} KB)")
"""

CAVEAT_HEADER = """
> **Before editing.** `results/figure_captions.md` states, for every figure, what it does *and
> does not* show. Those two paragraphs are the contract the figure has to keep — if a change makes
> the figure say more than the caption allows, the caption has to change too, and that is a
> manuscript edit, not a plotting edit.
"""


# --------------------------------------------------------------------------- Fig 1
FIG1 = [
    md("""
# Fig 1 — the linear floor is rank-converged

**Point of the figure.** The linear baseline's error stops improving as PCA rank grows, so the
comparison against the network is not an artefact of truncating the basis too early.

**Source** `results/linear_rank_sweep.json` (5-fold). No recomputation — the sweep itself is
`run_linear_rank_sweep.py`.

**⚠ Protocol.** This sweep is the **mixed-fit** protocol on `log1p` features, *not* the
flux-matched `√I` baseline that produces the crossover. The converged floor here is ~5.5 nm;
the flux-matched baseline reaches 0.87 nm on the same noiseless data. Any label on this figure must say
"mixed-fit", or the reader will connect it to the wrong number.

**Labels (2026-10-22).** No title in the image (the caption carries it; a working number such as
"Fig. 1" must never be printed in a PNG); agreed names only, no run ids. The network line is the
range-trained network's **noiseless** error, which is outside its training range (m = 3–10), and
its label says so. `DL_CLEAN_NM` is checked against the five raw sweeps in the load cell.

**Integration pass (2026-10-22).** Drawn at print size (120 mm) in the house style of
`figstyle.py`. The mixed-fit curve, floor line and inset are GREY, the colour every other figure
uses for the mixed-fit linear (they were amber, the flux-matched colour). The inset moved to the
upper right, off the floor line; ratios print "×".

**Known rough edges** the inset is hand-placed in axes fraction and collides with the curve if the
y-limit changes; the `<->` premium arrow assumes the DL line sits below the linear floor.
""" + CAVEAT_HEADER),
    code(SETUP),
    code("""
# --- load ------------------------------------------------------------------------------
d = json.load(open(R / "linear_rank_sweep.json"))

ks    = sorted(int(k) for k in d["rank_summary"])
mean  = np.array([d["rank_summary"][str(k)]["clean_e1_mean"] for k in ks])
std   = np.array([d["rank_summary"][str(k)]["clean_e1_std"]  for k in ks])
alphas = sorted(float(a) for a in d["alpha_summary"])
amean  = np.array([d["alpha_summary"][f"{a:.3g}"]["clean_e1_mean"] for a in alphas])

for k, m, s in zip(ks, mean, std):
    print(f"k={k:<5} clean_e1 = {m:6.3f} +- {s:.3f} nm")
print(f"\\nconverged floor {mean.min():.3f} nm   |   DL clean {DL_CLEAN_NM} nm"
      f"   |   ratio {mean.min()/DL_CLEAN_NM:.2f}x")

# the network line is a typed constant -- check it against the five raw noise sweeps (level 0)
clean = [float(r["rmse_scaled_mean_e1"]) * 1e9
         for rd in sorted((R / "runs").glob("e021-f0[0-4]-*"))
         for r in csv.DictReader(open(rd / "noise_sweep" / "noise_sweep_summary_by_magnitude.csv"))
         if not r["noise_level"]]
assert len(clean) == 5 and abs(np.mean(clean) - DL_CLEAN_NM) < 5e-4, clean
print(f"check: range-trained network, noiseless, 5-fold mean of the raw sweeps = {np.mean(clean):.4f} nm")
"""),
    code("""
# --- plot ------------------------------------------------------------------------------
# mixed-fit linear is GREY in every figure (amber is the flux-matched linear; finding V3)
fig, ax = plt.subplots(figsize=(SINGLE, 3.0))

ax.errorbar(ks, mean, yerr=std, fmt="o-", color=GREY, mec=GREY_DARK, mfc=GREY, ms=3.6, lw=1.4,
            capsize=2, ecolor=GREY_DARK, label="R-linear, noise-free (5-fold mean ± s.d.)")
ax.axhline(DL_CLEAN_NM, color=TEAL, lw=1.5,
           label=f"R-network, noise-free: {DL_CLEAN_NM:.2f} nm\\n(outside its training range)")
ax.axhline(mean.min(), color=GREY_DARK, ls=":", lw=1.0)

ax.annotate(f"converged floor {mean.min():.2f} nm", xy=(ks[-1], mean.min()),
            xytext=(-14, -4), textcoords="offset points", ha="right", va="top", fontsize=FS_NOTE,
            color=INK)
ax.annotate("", xy=(ks[-1], mean.min()), xytext=(ks[-1], DL_CLEAN_NM),
            arrowprops=dict(arrowstyle="<->", color=INK, lw=0.9))
ax.annotate(f"{mean.min()/DL_CLEAN_NM:.1f}×", xy=(ks[-1], np.sqrt(mean.min()*DL_CLEAN_NM)),
            xytext=(-5, 0), textcoords="offset points", va="center", ha="right",
            fontsize=FS, color=INK, fontweight="bold")

ax.set_xscale("log"); ax.set_xticks(ks)
ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
ax.get_xaxis().set_minor_formatter(matplotlib.ticker.NullFormatter())
ax.set_xlabel(r"PCA rank $k$ (retained components)")
ax.set_ylabel(RMSE_LABEL)
ax.set_ylim(0, mean.max() * 1.12)
ax.legend(loc="lower left", bbox_to_anchor=(0.0, 0.17))

# ridge-alpha inset, upper right where the curve has flattened (it used to sit on the floor line;
# finding V14). POSITION IS HAND-PLACED -- check it after any limit change.
ins = ax.inset_axes([0.53, 0.60, 0.42, 0.25])
ins.semilogx(alphas, amean, "s-", color=GREY, mec=GREY_DARK, ms=2.4, lw=1.0)
ins.set_title(r"ridge $\\alpha$ sensitivity ($k$ = 500)", fontsize=FS_NOTE, pad=2)
ins.tick_params(labelsize=FS_NOTE - 0.4, length=2); ins.grid(alpha=.25)
ins.set_ylabel("nm", fontsize=FS_NOTE, labelpad=1); ins.set_ylim(0, 20)
for s_ in ("top", "right"):
    ins.spines[s_].set_visible(False)
"""),
    code(SAVE_TMPL.format(fname="fig1_linear_rank_convergence.png")),
]


# --------------------------------------------------------------------------- Fig 0 (protocol)
FIG0 = [
    md("""
# Fig 0 — how the linear baseline is fitted decides the answer

**Point of the figure.** The paper's methodological contribution is that the comparison was wrong
until the linear baseline was rebuilt, and until 2026-08-26 that claim lived only in prose and a
table. Three curves against stellar magnitude carry it: one linear map fitted across the whole
flux range, the same estimator refit at each flux, and the network. The bright end shows what the
protocol alone is worth; the crossing at m = 5.82 is the paper's headline number.

**This replaced a schematic.** The first version was boxes and arrows — the right content at the
wrong level of finish (RESULTS §8af, §8ah). Candidates A/B/C were drawn on measured data and A was
chosen: one panel, three curves, no invented geometry.

**Source, and a fold caveat.**
- `linear_noise_curve.csv` — the mixed-fit linear baseline, 16 magnitudes, **5-fold mean ± fold
  std**, `log1p` features. Its error bars are drawn; they are smaller than the markers.
- `crossover_sqrt_full.csv` — the flux-matched linear estimator on `√I` and the network, 71 points.
  The linear column here is **single-fold** (it is the labelled 71-point scan), so it reads 1.276
  at m = 3 where the manuscript's 5-fold value is 1.273. The network column **is** the 5-fold mean
  (1.9013), so the printed ratios match the text: 6.836/1.9013 = 3.60 and 1.9013/1.276 = 1.49.
- ⚠ Do **not** substitute the `dl_e021` field of `linear_matched_*.json` for the network — that
  field is fold 0, the defect that made four results files print 3.63× (RESULTS §8x).

**What the grey curve is doing.** It is non-monotonic: 6.836 nm at m = 3, falling to 5.428 nm at
m = 4.5 before rising. A correctly fitted estimator cannot improve as photons are removed, so the
shape is itself the diagnostic that one affine map is absorbing a 631-fold flux range as a
nuisance. That was candidate C's whole subject; here it is visible without being annotated, and
the two labels from C can be grafted on if a reader misses it.

**Known rough edges** the log y-axis compresses the grey curve's dip; the crossover marker and the
protocol arrow both sit in the left third, which is busy; the m = 0 point exists in the mixed-fit
file but is dropped here because it is outside the network's training range.

**Labels (2026-10-22).** No suptitle (it printed the working number "Fig. 0" inside the image).
Legend uses the agreed names — mixed-fit linear, flux-matched linear, range-trained network — and
the magnitude axis carries the photons-per-frame twin like every other magnitude axis. The
crossover marker is no longer the typed constant 5.82: it is interpolated from the five-fold
confirmation scan (`crossover_sqrt_confirm.csv`), the same computation as Fig 5, and prints 5.820.

**Integration pass (2026-10-22).** Print size (120 mm), house style (`figstyle.py`); the log RMSE
axis is labelled 1, 2, 5, 10, 20 nm so the quoted values can be read off; the protocol arrow and its
label are INK; ratios print "×"; legend in the order grey, amber, teal.
""" + CAVEAT_HEADER),
    code(SETUP),
    code("""
# --- load: measured curves only, nothing typed -------------------------------------------
import csv

mix = list(csv.DictReader(open(R / "linear_noise_curve.csv")))
m_mix = np.array([float(r["level"]) for r in mix])
v_mix = np.array([float(r["rmse_e1_nm_mean"]) for r in mix])
s_mix = np.array([float(r["rmse_e1_nm_std"]) for r in mix])
keep = m_mix >= 3                       # the network's training range; m = 0 is outside it

sc = list(csv.DictReader(open(R / "crossover_sqrt_full.csv")))
m_sc  = np.array([float(r["level"]) for r in sc])
v_lin = np.array([float(r["linear_matched_nm"]) for r in sc])
v_net = np.array([float(r["dl_e021_nm"]) for r in sc])

mixed3, matched3, net3 = v_mix[m_mix == 3][0], v_lin[0], v_net[0]
print(f"m=3   mixed {mixed3:.3f}   matched {matched3:.3f}   network {net3:.4f} nm")
print(f"      apparent {mixed3/net3:.2f}x  ->  actual {net3/matched3:.2f}x in favour of linear")
print(f"      grey curve minimum {v_mix[keep].min():.3f} nm at m = {m_mix[keep][v_mix[keep].argmin()]:g}"
      "  (non-monotonic: the protocol diagnostic)")

# crossover from the five-fold confirmation scan (same interpolation as the Fig 5 notebook)
cf = list(csv.DictReader(open(R / "crossover_sqrt_confirm.csv")))
m_cf = np.array([float(r["level"]) for r in cf])
r_cf = np.array([float(r["linear_matched_nm"]) / float(r["dl_e021_nm"]) for r in cf])
i_cf = int(np.flatnonzero(np.diff(np.sign(r_cf - 1)))[0])
XO = m_cf[i_cf] + (m_cf[i_cf + 1] - m_cf[i_cf]) * (1 - r_cf[i_cf]) / (r_cf[i_cf + 1] - r_cf[i_cf])
print(f"      crossover (5-fold confirmation scan) m = {XO:.3f}")
"""),
    code("""
# --- draw ---------------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(SINGLE, 3.45))

ax.errorbar(m_mix[keep], v_mix[keep], yerr=s_mix[keep], fmt="o-", color=GREY, mec=GREY_DARK, ms=3.4,
            lw=1.4, capsize=1.8, ecolor=GREY_DARK, zorder=2,
            label=r"mixed-fit linear: one map for all fluxes, $\\log(1+I)$")
ax.plot(m_sc, v_lin, "-", color=AMBER, lw=1.6, zorder=3,
        label=r"flux-matched linear: refit at each flux, $\\sqrt{I}$")
ax.plot(m_sc, v_net, "-", color=TEAL, lw=1.6, zorder=3,
        label="range-trained network: one model for $m$ = 3–10")

# crossover: interpolated from the five-fold scan in the load cell, marked on the network curve
xo = float(np.interp(XO, m_sc, v_net))
ax.plot([XO], [xo], "o", mfc="white", mec=INK, ms=5.5, mew=1.1, zorder=5)
ax.annotate(f"crossover\\n$m$ = {XO:.2f}", (XO, xo), textcoords="offset points", xytext=(9, -22),
            fontsize=FS_NOTE, color=INK, arrowprops=dict(arrowstyle="-", lw=0.7, color=INK))

# the protocol gap at the bright end -- the paper's claim, drawn to scale
ax.annotate("", xy=(3.06, matched3), xytext=(3.06, mixed3),
            arrowprops=dict(arrowstyle="<->", lw=0.9, color=INK))
ax.text(3.25, np.sqrt(matched3 * mixed3), f"protocol alone:\\n{mixed3/matched3:.1f}×",
        fontsize=FS_NOTE, color=INK, va="center")
ax.text(3.13, net3 * 0.93, f"{net3:.3f} nm", fontsize=FS_NOTE, color=TEAL, va="top")   # teal = range-trained network

ax.set_yscale("log")
ax.set_xlabel(M_LABEL)
ax.set_ylabel(RMSE_LABEL)
ax.set_xlim(2.8, 10.2)
ax.set_ylim(0.95, 26)
fs.plain_log_ticks(ax, "y", ticks=(1, 2, 5, 10, 20))     # readable values, not one decade label (V15)
ax.grid(alpha=.25, which="major")
h_, l_ = ax.get_legend_handles_labels()
order = [l_.index(x) for x in sorted(l_, key=lambda t: ("mixed" not in t, "network" in t))]
ax.legend([h_[i] for i in order], [l_[i] for i in order], loc="upper left", frameon=False)
fs.photon_axis(ax)      # the magnitude axis alone does not transfer

fig.tight_layout()
"""),
    code(SAVE_TMPL.format(fname="fig0_protocol.png")),
]

# --------------------------------------------------------------------------- Fig 2
FIG2 = [
    md("""
# Fig 2 — where the linear/network difference lives in the original benchmark: the even modes

**Point of the figure.** In the ORIGINAL benchmark the difference between the two estimators is not
spread evenly over the wavefront: at faint flux it concentrates on the **even-radial-order** modes,
and at the crossover the aggregate tie is a *cancellation* of a network advantage on those modes
against a deficit on the rest. **This split does not reproduce in the second optical configuration
(RESULTS §8al), so the manuscript reports it as a property of this dataset.**

**Source** `results/permode_matched.json` (linear recomputed **flux-matched** on √I, the protocol
that produces the crossover; network per-mode reused from the sign diagnostic) plus
`sign_diagnostic_e021.json` (network) and `permode_matched_signcheck_orig.json` (linear, **flux-matched √I** —
the same protocol as the other panels; until 2026-10-16 panel (c) showed the mixed-fit log1p model, defect e)
for the third panel.

**🔴 Do not go back to `permode_decomposition.json`.** Its linear column is the retracted
**mixed-fit** baseline — seven times worse on noiseless frames, 17% worse at m = 10 — and is not
comparable to anything else in the manuscript.

**⚠ Three modes are empty.** j = 34, 35, 36 carry ~5 × 10⁻⁹ nm: the generator populated 30 modes,
not 33. They are dropped everywhere below. If you re-add them the aggregates will improve for free.

**Convention** coefficient quadrature (total signal 20.328 nm), *not* the masked-map convention
(19.474 nm) used by Figs 1, 3, 4 and 5. Do not put both on one axis.

**Panels, one per claim in the text** (a) per-mode error at the faintest flux, even vs odd;
(b) the parity premium against magnitude — the crossing of the two curves is the cancellation;
(c) sign agreement by parity, the independent corroboration.

**Terminology, fixed 2026-08-26.** The panels used to say "sign-degenerate", a coinage of ours
retired in RESULTS §8v in favour of the field's own words — **even modes** for the set,
**sign ambiguity** for the property (Quesnel2022, verbatim: "a sign ambiguity for Zernike modes of
an even radial order"). §8w's `grep -n "degenerat"` was run over the manuscript only, so the term
survived here, baked into a rendered PNG, for five days. Grep the figure sources too.

**Labels and the m = 0 point (2026-10-22).** The suptitle printed the working number "Fig. 2"
inside the image and is gone; the coefficient-quadrature convention it named now sits in the (a)
y-label. Legends use the agreed names (flux-matched linear, range-trained network); "S.M." is now
$m$. The network was trained on m = 3–10, so every value that involves the network at m = 0
(noiseless) is **outside its training range**: those markers are drawn hollow in (b) — both parity
ratios — and in (c) — the network's sign agreement only; the linear model is fitted at m = 0, so its
(c) markers stay filled. The data are unchanged. (b) and (c) gain the photons-per-frame twin axis.

**Integration pass (2026-10-22) — supersedes the hollow markers above.** The noiseless level is not
a magnitude, and the photon twin axis was assigning it 3.9 × 10⁷ photons/frame. It now sits in its
own shaded "noiseless" slot left of an axis break, is not joined to m = 6 by a line, and the photon
axis prints no count above it; the caption says the slot is outside the range-trained network's
training range. Parity is encoded identically in all panels (filled circle, solid = even; open
square, dashed = odd), so hollow no longer doubles as "out of range". (b)'s two curves are ratios of
two estimators and are INK (they were amber/teal, the estimator colours). Print size 180 mm.

**Redraw 2026-10-28 (Supplementary Fig. S6) — supersedes the noiseless slot above.** Design rule: no
noise-free content in any figure except the rank-convergence figure, so the noiseless slot is gone
from every panel and the m axis is a plain magnitude axis with the photons-per-frame twin. Level 0 is
dropped at load (`LEV` holds the noisy levels only). (b) now plots the five-fold statistics of
`results/fold_spread.json` at m = 3, 6, 8, 9, 10 (premium computed within each fold; mean ± fold
s.d., ddof = 1), the values of Supplementary Note 5; the load cell checks them against the pooled
premiums of `permode_matched.json` (≤ 0.01 at m = 6, 10). (a) and (c) are unchanged except that (c)
shows m = 6 and 10 only.
""" + CAVEAT_HEADER),
    code(SETUP),
    code("""
# --- load ------------------------------------------------------------------------------
d  = json.load(open(R / "permode_matched.json"))
pm = [r for r in d["per_mode"] if r["live"]]          # drops j = 34, 35, 36
LEV = [int(L) for L in d["levels"] if float(L) > 0]   # noisy levels only (m = 6, 10); no noise-free level

j      = np.array([r["noll_j"] for r in pm])
n_rad  = np.array([r["nm_"][0] for r in pm])          # radial order
even   = n_rad % 2 == 0                                # even radial order = the sign-ambiguous set
signal = np.array([r["signal_nm"] for r in pm])
lin    = {L: np.array([r[f"linear_nm@{L}"] for r in pm]) for L in LEV}
net    = {L: np.array([r[f"dl_nm@{L}"]     for r in pm]) for L in LEV}

quad = lambda v, m: float(np.sqrt((v[m] ** 2).sum()))
print(f"{len(pm)} live modes | even {even.sum()} odd {(~even).sum()}")
print(f"signal check (should be equal): even {quad(signal, even):.3f}  odd {quad(signal, ~even):.3f} nm")
print()
print(f"{'m':>4}{'even prem':>11}{'odd prem':>10}{'all':>8}")
for L in LEV:
    print(f"{L:>4}{quad(lin[L],even)/quad(net[L],even):>11.3f}"
          f"{quad(lin[L],~even)/quad(net[L],~even):>10.3f}"
          f"{quad(lin[L],np.ones_like(even,bool))/quad(net[L],np.ones_like(even,bool)):>8.3f}")

# sign agreement, both estimators, by parity
sg = {}
rows = [r for r in json.load(open(R / "sign_diagnostic_e021.json"))["modes"] if r["noll_j"] in set(j.tolist())]
for L in LEV:                                       # network
    sg[("net", L, "even")] = np.mean([r[f"sign_agree@{L}"] for r in rows if r["even_order"]])
    sg[("net", L, "odd")]  = np.mean([r[f"sign_agree@{L}"] for r in rows if not r["even_order"]])
rows = [r for r in json.load(open(R / "permode_matched_signcheck_orig.json"))["per_mode"] if r["live"]]
for L in LEV:                                       # linear, flux-matched sqrt(I) -- same protocol as (a), (b)
    sg[("linear", L, "even")] = np.mean([r[f"linear_sign@{L}"] for r in rows if r["nm_"][0] % 2 == 0])
    sg[("linear", L, "odd")]  = np.mean([r[f"linear_sign@{L}"] for r in rows if r["nm_"][0] % 2 == 1])
print()
print("sign agreement (c):", {f"{t} m={L} {p}": round(float(v), 3) for (t, L, p), v in sg.items()})

# (b): parity premiums computed WITHIN each fold, five-fold mean +- fold s.d. (Supplementary Note 5)
fsd = json.load(open(R / "fold_spread.json"))
LB  = [L for L in (3, 6, 8, 9, 10) if str(L) in fsd["per_level"]]
PF  = {g: np.array([fsd["per_level"][str(L)][f"premium_{g}"]["folds"] for L in LB]) for g in ("even", "odd")}
PB  = {g: np.array([fsd["per_level"][str(L)][f"premium_{g}"]["mean"] for L in LB]) for g in ("even", "odd")}
SB  = {g: np.array([fsd["per_level"][str(L)][f"premium_{g}"]["std"]  for L in LB]) for g in ("even", "odd")}
for g in PB:                                         # the stored s.d. is the sample s.d. of the five folds
    assert np.allclose(PF[g].mean(1), PB[g], atol=1e-4) and np.allclose(PF[g].std(1, ddof=1), SB[g], atol=1e-4)
print(f"\\n(b) five-fold premiums, mean ± s.d. (fold_spread.json)")
print(f"{'m':>4}{'even':>16}{'odd':>16}   even - odd (fold range)")
for i, L in enumerate(LB):
    dd = PF["even"][i] - PF["odd"][i]
    print(f"{L:>4}{PB['even'][i]:>9.3f} ± {SB['even'][i]:.3f}{PB['odd'][i]:>9.3f} ± {SB['odd'][i]:.3f}"
          f"   {dd.mean():+.3f} ({dd.min():+.3f} to {dd.max():+.3f})")
# pooled-frame premiums (permode_matched.json) and fold means must agree to 0.01 where both exist
for L in LEV:
    for g, msk in (("even", even), ("odd", ~even)):
        pooled = quad(lin[L], msk) / quad(net[L], msk)
        assert abs(pooled - PB[g][LB.index(L)]) <= 0.01, (L, g, pooled)
print("check: pooled and fold-mean premiums agree to <= 0.01 at m =", LEV)
"""),
    code("""
# --- plot ------------------------------------------------------------------------------
# Measured magnitudes only: no noise-free slot in any panel. Parity is
# encoded the same way in every panel: filled circle, solid = even radial order; open square,
# dashed = odd. In (b) both curves are ratios of two estimators, so they are INK, not an estimator
# colour (finding V6).
FAINT = LEV[-1]
# 2026-11-16: text width (FULL = 130.7 mm), 8 pt text: a spans the top row, b and c share the bottom row
fig = plt.figure(figsize=(FULL, 4.9))
gs = fig.add_gridspec(2, 2, hspace=0.78, wspace=0.62)
ax = [fig.add_subplot(gs[0, :]), fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])]

# (a) per-mode error at the faintest flux, split by parity
for m_, lbl, mk in [(even, "even", "o"), (~even, "odd", "s")]:
    ax[0].plot(j[m_], lin[FAINT][m_], mk, color=AMBER, ms=3.2, mew=0.9,
               mfc=AMBER if lbl == "even" else "none", label=f"F-linear, {lbl}")
    ax[0].plot(j[m_], net[FAINT][m_], mk, color=TEAL, ms=3.2, mew=0.9,
               mfc=TEAL if lbl == "even" else "none", label=f"R-network, {lbl}")
ax[0].set_xlabel("Noll index $j$")
ax[0].set_ylabel(r"per-mode error $\\sigma_z$ [nm]" "\\n(coefficient space)")
fs.title(ax[0], "a", f"per-mode error at $m$ = {FAINT}", pad=6)  # (b), (c) carry a photon axis on top
# legend in a band above the data (every corner of this panel has modes in it)
ax[0].set_ylim(0, max(lin[FAINT].max(), net[FAINT].max()) * 1.55)
ax[0].legend(fontsize=FS_NOTE - 0.4, ncol=1, loc="upper right", framealpha=0, handletextpad=0.3,
             borderpad=0.1, labelspacing=0.15)

# (b) parity premium vs magnitude, five-fold mean +- fold s.d. -- the crossing IS the cancellation
for g, lbl, mk, ls, mfc in [("even", "even radial order", "o", "-", INK),
                            ("odd", "odd radial order", "s", "--", "white")]:
    ax[1].errorbar(LB, PB[g], yerr=SB[g], fmt=mk + ls, color=INK, mfc=mfc, ms=3.8, mew=0.9, lw=1.3,
                   elinewidth=0.8, capsize=2.0, label=lbl)
ax[1].axhline(1.0, color=GREY_DARK, ls=":", lw=1.0)     # keep: this line is the whole point
ax[1].set_ylabel("F-linear / R-network\\n(> 1: network better)")
fs.title(ax[1], "b", "premium by radial-order parity", pad=27)
ax[1].set_ylim(0.5, 2.2)                             # headroom: the legend sits above the m = 8 point
ax[1].legend(loc="upper left")                       # the only corner clear of both curves
# (the "five-fold mean ± s.d." note is in the legend of Supplementary Fig. S6; at 8 pt it covered m = 3)

# (c) sign agreement by parity at the two measured magnitudes -- independent corroboration
for tag, c, lbl in [("linear", AMBER, "F-linear"), ("net", TEAL, "R-network")]:
    ye = [sg[(tag, L, "even")] for L in LEV]; yo = [sg[(tag, L, "odd")] for L in LEV]
    ax[2].plot(LEV, ye, "o-", color=c, ms=3.6, lw=1.3, label=f"{lbl}, even")
    ax[2].plot(LEV, yo, "s--", color=c, mfc="white", ms=3.4, mew=0.9, lw=1.0, label=f"{lbl}, odd")
ax[2].axhline(0.5, color=GREY_DARK, ls=":", lw=1.0)
ax[2].set_ylabel("sign-agreement rate")
ax[2].set_ylim(0.38, 1.0)        # room for the legend between chance (0.5) and the lowest point (0.70)
fs.title(ax[2], "c", "F-linear loses signs first", pad=27)
ax[2].legend(loc="lower left", bbox_to_anchor=(0.0, 0.215), fontsize=FS_NOTE - 0.4, borderpad=0.25,
             labelspacing=0.15, handlelength=1.5, handletextpad=0.4)

for b in ax[1:]:
    b.set_xlabel(fs.M_LABEL)
    b.set_xlim(2.6, 10.4)
    b.set_xticks(range(3, 11))
    fs.photon_axis(b)
for b in ax:
    b.grid(alpha=.25)
fig.subplots_adjust(left=0.13, right=0.975, bottom=0.09, top=0.92)
"""),
    code("""
# --- save ------------------------------------------------------------------------------
# the axis labels are passed explicitly: the tight bounding box otherwise misses the x label of (c)
# once the panel titles no longer reach the right edge (found 2026-11-16, relabelled redraw)
out = R / "fig2_permode_parity.png"
fig.savefig(out, bbox_extra_artists=fig.get_default_bbox_extra_artists()
            + [a.xaxis.label for a in fig.axes] + [a.yaxis.label for a in fig.axes])
print("wrote", out, f"({out.stat().st_size/1024:.0f} KB)")
"""),
]

# --------------------------------------------------------------------------- Fig 3
FIG3 = [
    md("""
# Fig 3 — faint-end degradation is slower than the photon limit

**Point of the figure.** (Wording of 2026-10-22; the figure now quotes direct fits, N^−0.29 and
N^−0.36 — see the 2026-10-28 redraw note below.) The network's noise-induced error grows as N^−0.33,
not the N^−0.50 an unbiased photon-limited estimator would give. The dashed line is a **reference the data
deliberately depart from**, not a fit — if a redraw makes it look like a fit, the figure is lying.

**Source** the per-fold noise sweeps of the range-trained network under
`results/runs/e021-f*/noise_sweep/` (5-fold mean), the flux-matched linear scan
`crossover_sqrt_full.csv` read from `results/_v2_view/` with `UL_LINEAR_V2=1`, a link to
`crossover_sqrt_full_v2_5fold.csv` (column `linear_matched_nm`, 71 magnitudes, **five-fold mean since 2026-12-01; fold 0
alone before**), and its noiseless level from `results/linear_matched_sqrt.json`
(`per_level["0.0"]["matched_mean"]`, 0.866 nm, 5-fold mean; fold 0 alone is 0.8655 and gives the
same exponent to four decimals).

**Changed 2026-10-22: the linear curve is now the flux-matched one.** Until then this figure drew
`linear_noise_curve.csv`, the **mixed-fit** `log(1+I)` baseline, which the paper calls a protocol
artefact (it is non-monotonic: worse at m = 3 than at m = 4.5). The flux-matched √I curve is the
baseline every other comparison in the paper uses. The network curve, the 1/√N reference (still
anchored to the network at m = 7) and the network's exponent are unchanged.

**The exponents are computed, not typed.** Each estimator's own noiseless level is
quadrature-subtracted first (network 1.807 nm, outside its training range; flux-matched linear
0.866 nm), and the slope is fitted over the photon-limited arm only (m ≥ 7, 31 points). Change
`FAINT_ARM_MIN` and the annotation follows. The linear arm is curved (steeper over 7–8.5 than over
8.5–10, as it saturates towards the signal RMS), so its single exponent is a fit to a curve; the
network's arm is nearly straight.

**Integration pass (2026-10-22).** Print size (120 mm), house style; y axis labelled 1, 2, 5,
10, 20 nm; both 71-point scans are plain lines (no markers), as in Figs 0 and 5.

**Known rough edges** the reference levels are labelled with hand-placed `annotate` calls at the
axis edges; the y-limit is hard-coded to 30 nm.

**Redraw 2026-10-28 (Supplementary Fig. S7) — supersedes the exponent method above.** Design rule: no
noise-free content in any figure except the rank-convergence figure. The two noise-free horizontal
lines (1.81 and 0.87 nm) and the noise-only box (floor-subtracted N^−0.33 / N^−0.37) are gone, and
`linear_matched_sqrt.json` is no longer read. The annotation now carries the **direct fits** of
Supplementary Note 6: least-squares lines of log₁₀ RMSE against m over m ≥ 7 (31 magnitudes), with
nothing subtracted, computed here from `crossover_sqrt_full.csv` (range-trained network = its
five-fold-mean column, N^−0.29; flux-matched linear = five-fold mean since 2026-12-01, N^−0.36). Both curves are now drawn from
that file; the load cell checks the network column against the mean of the five per-fold sweeps
(noisy levels only) and prints the single-fold exponents, the half-arm exponents and the growth
factors quoted in Note 6. The 1/√N reference (anchored at the network's m = 7 value, not a fit) and
the predict-zero line stay.
""" + CAVEAT_HEADER),
    code(SETUP),
    code("""
# --- load ------------------------------------------------------------------------------
FAINT_ARM_MIN = 7.0          # <-- the photon-limited arm used for the direct fits

# both curves from the 71-magnitude scan (m = 3.0-10.0 in steps of 0.1):
#   range-trained network = mean of its five per-fold sweeps; flux-matched linear = refit at each m, five-fold mean
sc = list(csv.DictReader(open(R / "crossover_sqrt_full.csv")))
L  = np.array([float(r["level"]) for r in sc])
Y  = np.array([float(r["dl_e021_nm"]) for r in sc])             # range-trained network, 5-fold mean
LL = L
YL = np.array([float(r["linear_matched_nm"]) for r in sc])      # flux-matched linear (sqrt(I)), five-fold mean
m  = L >= FAINT_ARM_MIN - 1e-9

def direct_fit(x, y, lo=FAINT_ARM_MIN, hi=10.0):
    # least-squares line of log10 RMSE against m, NOTHING subtracted; N ~ 10^(-0.4 m) -> RMSE ~ N^(-slope/0.4)
    k = (x >= lo - 1e-9) & (x <= hi + 1e-9)
    return -np.polyfit(x[k], np.log10(y[k]), 1)[0] / 0.4, int(k.sum())

expo,   n_fit = direct_fit(L, Y)
expo_l, _     = direct_fit(LL, YL)
print(f"{len(L)} magnitudes; direct fits over m >= {FAINT_ARM_MIN:g} ({n_fit} magnitudes):")
print(f"   range-trained network (5-fold mean) RMSE ~ N^{expo:.4f}")
print(f"   flux-matched linear (5-fold mean)   RMSE ~ N^{expo_l:.4f}   (an error ~ 1/sqrt(N) would be N^-0.5)")
for lo, hi in [(7.0, 8.5), (8.5, 10.0)]:                        # curvature of each arm
    print(f"   m {lo:g}-{hi:g}: network N^{direct_fit(L, Y, lo, hi)[0]:.3f}   "
          f"flux-matched linear N^{direct_fit(LL, YL, lo, hi)[0]:.3f}")
print(f"growth m = 3 -> 10: network {Y[-1]/Y[0]:.1f}x ({Y[0]:.2f} -> {Y[-1]:.2f} nm), "
      f"flux-matched linear {YL[-1]/YL[0]:.1f}x ({YL[0]:.2f} -> {YL[-1]:.2f} nm), "
      f"1/sqrt(N) {10 ** (0.2 * (L[-1] - L[0])):.1f}x")

# check: the scan's network column is the mean of the five per-fold sweeps (noisy levels only)
per = {}
for rd in sorted((R / "runs").glob("e021-f0[0-4]-*")):
    for r in csv.DictReader(open(rd / "noise_sweep" / "noise_sweep_summary_by_magnitude.csv")):
        if r["noise_level"]:                                     # an empty level is the noise-free row: skipped
            per.setdefault(rd.name[:8], {})[round(float(r["noise_level"]), 1)] = float(r["rmse_scaled_mean_e1"]) * 1e9
assert len(per) == 5, sorted(per)
sweep_mean = np.array([np.mean([per[f][round(x, 1)] for f in per]) for x in L])
assert np.abs(sweep_mean - Y).max() < 1e-3, np.abs(sweep_mean - Y).max()
single = [direct_fit(np.array(sorted(v)), np.array([v[k] for k in sorted(v)]))[0] for v in per.values()]
print(f"check: scan network column = mean of the 5 per-fold sweeps (max diff {np.abs(sweep_mean - Y).max():.1e} nm); "
      f"single-fold direct fits N^{min(single):.3f} to N^{max(single):.3f}")
"""),
    code("""
# --- plot ------------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(SINGLE, 3.5))

ax.plot(LL, YL, "-", color=AMBER, lw=1.6,                    # 71-point scan: a line, as in every figure
        label=r"F-linear ($\\sqrt{I}$), fitted at each $m$")
ax.plot(L, Y, "-", color=TEAL, lw=1.6, label="R-network")

ref = Y[m][0] * 10 ** (0.20 * (L[m] - L[m][0]))     # anchored to the network at m = 7, NOT fitted
ax.plot(L[m], ref, ls="--", color=INK, lw=1.0,
        label=r"$1/\\sqrt{N}$ reference (anchored at $m$ = 7, not a fit)")

ax.axhline(SIGNAL_RMS_NM, color=GREY_DARK, ls="--", lw=0.9, zorder=1)
ax.set_yscale("log")
ax.set_xlim(L.min() - 0.35, L.max() + 0.35)
ax.set_ylim(0.95, 30)
fs.plain_log_ticks(ax, "y", ticks=(1, 2, 5, 10, 20))

ax.annotate(f"predict-zero = signal RMS {SIGNAL_RMS_NM:.2f} nm", xy=(L.max() + 0.3, SIGNAL_RMS_NM),
            xytext=(0, 3), textcoords="offset points", fontsize=FS_NOTE, color=INK, ha="right")
# direct fits (nothing subtracted), computed in the load cell -- a number, not a drawn line
ax.annotate(f"direct fits over $m \\\\geq$ {FAINT_ARM_MIN:g}\\n"
            f"R-network $\\\\propto N^{{{expo:.2f}}}$\\n"
            f"F-linear $\\\\propto N^{{{expo_l:.2f}}}$",
            xy=(0.975, 0.05), xycoords="axes fraction", ha="right", va="bottom", fontsize=FS_NOTE,
            color=INK, bbox=dict(fc="white", ec=GREY, alpha=.9, boxstyle="round,pad=0.35", lw=0.6))

ax.set_xlabel(M_LABEL)
ax.set_ylabel(RMSE_LABEL)
fs.photon_axis(ax)
ax.legend(loc="upper left", bbox_to_anchor=(0.01, 0.86))
"""),
    code(SAVE_TMPL.format(fname="fig3_noise_scaling.png")),
]

# --------------------------------------------------------------------------- Fig 4
FIG4 = [
    md("""
# Fig 4 — example reconstructions

**Point of the figure.** Show a reader what the input and the output actually look like: the
coronagraphic PSF, the true wavefront, the prediction and the residual, on the same colour scale
for the middle two.

**Source** requires a trained checkpoint, so this notebook has a **cache step**: inference runs
once and is stored in `results/fig4_cache.npz`. Every later edit reloads the cache in a second.
Delete the file (or set `FORCE=True`) to re-run inference.

**Editing points** `N_SHOW`, `SAMPLE_IDX` (which samples), `LEVEL` (noiseless by default), and the
two colour limits. The input panel inverts the network's own `log1p(I)/10` transform so the panel
shows physical counts, not the transformed input — keep that inversion if you change the panel.

**Known rough edges** four columns with individual colourbars is cramped; the RMSE annotation sits
inside the residual panel; the true/predicted panels share a limit taken from the 99.5th percentile
of the *true* map, so a badly wrong prediction can clip.

**Labels (2026-10-22).** The suptitle printed the working number "Fig. 4" and the run id; it is
gone. The prediction column names the estimator (range-trained network) and each input panel says
"noiseless" — outside the network's m = 3–10 training range. The suptitle's "signal RMS 20.09 nm"
was a typed full-pupil number; each true-map panel now prints its own RMS on the same 1-px-eroded
mask as the residual RMSE (19.40 and 19.50 nm), computed from the cache.

**Integration pass (2026-10-22).** The RMS / RMSE values are printed under the panels instead of in
boxes on the pupil rim, every colour bar has its unit (the input frame is in raw frame units), and
the figure is drawn at print size (180 mm). No panel letters: the registry lists none.
""" + CAVEAT_HEADER),
    code(SETUP),
    code("""
# --- inference, cached -----------------------------------------------------------------
from matplotlib.colors import LogNorm, TwoSlopeNorm

FORCE      = False
GPU        = "1"
EXP        = "e021"
LEVEL      = 0.0            # 0 = noiseless
SAMPLE_IDX = [0, 1]         # which validation samples to show
CACHE      = R / "fig4_cache.npz"

if FORCE or not CACHE.is_file():
    import os, yaml
    os.environ["CUDA_VISIBLE_DEVICES"] = GPU
    import torch
    from itertools import product
    from scipy.ndimage import binary_erosion
    from ulbench.evaluate import _load_model
    from ulbench.datamodule import BenchDataModule
    from ulbench.registry import load_plugins
    load_plugins()

    rd = [c for c in sorted((R / "runs").glob(f"{EXP}-f00-*"))
          if (c / "checkpoints" / "best.ckpt").is_file()][-1]
    cfg = yaml.safe_load((rd / "resolved_config.yaml").read_text()); cfg["fold"] = 0
    divisor = float(cfg["val_metric_divisor"])
    mask = binary_erosion(np.load(Path(cfg["data_dir"]) / cfg["mask_file"]).astype(bool),
                          iterations=1)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = _load_model(str(rd / "checkpoints" / "best.ckpt"), cfg).to(dev).eval()

    dm = BenchDataModule(cfg); dm.setup("test"); ds = dm.test_dataset
    ds.levels = np.array([float(LEVEL)]); ds.stellar_mags = ds.levels
    ds.idxs = list(product(range(1), range(ds.n_samples)))
    pbh, pah, pbw, paw = ds.pad

    xs, ys, ps = [], [], []
    with torch.no_grad():
        for i in SAMPLE_IDX:
            x, y, _ = ds[i]
            out = model(torch.as_tensor(x)[None].to(dev))
            out = out["map"] if isinstance(out, dict) else out
            pr, yy, xx = out.cpu().numpy()[0, 0], np.asarray(y)[0], np.asarray(x)[0]
            if (pbh, pah, pbw, paw) != (0, 0, 0, 0):
                crop = lambda a: a[pbh:a.shape[0]-pah, pbw:a.shape[1]-paw]
                pr, yy, xx = crop(pr), crop(yy), crop(xx)
            xs.append(xx); ys.append(yy * divisor * 1e9); ps.append(pr * divisor * 1e9)
    np.savez_compressed(CACHE, x=np.array(xs), y=np.array(ys), p=np.array(ps), mask=mask)
    print("inference done ->", CACHE)

z = np.load(CACHE)
XS, YS, PS, mask = z["x"], z["y"], z["p"], z["mask"].astype(bool)
N_SHOW = len(XS)
for i in range(N_SHOW):
    print(f"sample {i}: masked RMSE {np.sqrt(((PS[i]-YS[i])[mask]**2).mean()):.3f} nm")
for i in range(N_SHOW):
    print(f"sample {i}: true-map RMS, masked {np.sqrt((YS[i][mask]**2).mean()):.3f} nm, "
          f"full pupil {np.sqrt((YS[i][YS[i] != 0]**2).mean()):.3f} nm")
"""),
    code("""
# --- plot ------------------------------------------------------------------------------
# Numbers go UNDER each panel, not in boxes on the pupil rim (finding V13); the PSF colour bar
# carries its unit. No panel letters: the registry lists none for this figure.
fig, axes = plt.subplots(N_SHOW, 4, figsize=(FULL, 1.62 * N_SHOW + 0.3))
axes = np.atleast_2d(axes)
UNDER = dict(ha="center", va="top", fontsize=FS_NOTE, color=INK)

for r in range(N_SHOW):
    true, pred = YS[r], PS[r]
    resid = pred - true
    vlim = np.percentile(np.abs(true[mask]), 99.5)              # shared true/pred limit
    rlim = max(np.percentile(np.abs(resid[mask]), 99.5), 1e-3)
    rms  = np.sqrt((resid[mask] ** 2).mean())
    nan  = lambda a: np.where(mask, a, np.nan)

    # invert the network's log1p(I)/10 input so the panel shows the frame's own intensity
    psf = np.clip(np.expm1(XS[r].astype(np.float64) * 10.0), 0, None) + 1e-12
    im0 = axes[r, 0].imshow(psf, cmap="magma", origin="lower",
                            norm=LogNorm(vmin=max(psf.max()*1e-6, psf.min()), vmax=psf.max()))
    cb = plt.colorbar(im0, ax=axes[r, 0], fraction=.046, pad=0.03)
    cb.set_label("intensity [raw units]", fontsize=FS_NOTE, labelpad=2)
    cb.ax.tick_params(labelsize=FS_NOTE - 0.4)
    if r == 0:
        axes[r, 0].set_title("input coronagraphic frame (log)", fontsize=FS)
    axes[r, 0].text(0.5, -0.04, "noiseless", transform=axes[r, 0].transAxes, **UNDER)

    for c, (arr, ttl, lim) in enumerate(
            [(nan(true), "true WFE", vlim),
             (nan(pred), "range-trained network prediction", vlim),
             (nan(resid), "residual (prediction − truth)", rlim)], start=1):
        im = axes[r, c].imshow(arr, cmap="RdBu_r", origin="lower",
                               norm=TwoSlopeNorm(vcenter=0, vmin=-lim, vmax=lim))
        cb = plt.colorbar(im, ax=axes[r, c], fraction=.046, pad=0.03)
        cb.set_label("nm", fontsize=FS_NOTE, labelpad=1)
        cb.ax.tick_params(labelsize=FS_NOTE - 0.4)
        if r == 0:
            axes[r, c].set_title(ttl, fontsize=FS)

    axes[r, 1].text(0.5, -0.04, f"RMS {np.sqrt((true[mask] ** 2).mean()):.2f} nm (eroded pupil)",
                    transform=axes[r, 1].transAxes, **UNDER)
    axes[r, 3].text(0.5, -0.04, f"RMSE {rms:.2f} nm (eroded pupil)", transform=axes[r, 3].transAxes,
                    **UNDER)
    for c in range(4):
        axes[r, c].set_xticks([]); axes[r, c].set_yticks([]); axes[r, c].grid(False)
        for sp in axes[r, c].spines.values():
            sp.set_visible(False)

fig.tight_layout(h_pad=0.9, w_pad=0.6)
"""),
    code(SAVE_TMPL.format(fname="fig4_example_reconstruction.png")),
]

# --------------------------------------------------------------------------- Fig 5
FIG5 = [
    md("""
# Fig 5 — the crossover: where the network starts to pay for itself

**Point of the figure.** This is the headline. Two panels: the two error curves, and their ratio
crossing 1. Everything else in the paper is support for this crossing point.

**Source** `results/crossover_sqrt_full.csv` (71 points, 1 fold) and
`results/crossover_sqrt_confirm.csv` (13 points, 5 folds, with fold σ). Both are the
**flux-matched** linear baseline on **√I** features — the correct protocol for this figure. In both
files the network column is the range-trained network's 5-fold mean; in the 71-point file the linear
column is fold 0.
The `crossover_scan.*` / `crossover_confirm.*` files are the superseded `log1p` control; do not
mix them in.

**Must survive any redraw** (a) photons per frame must stay on the figure — the magnitude axis is
dataset-specific and does not transfer; (b) the ratio panel needs the y = 1 line; (c) the
crossover value should be *interpolated from the data in the notebook*, not typed as a caption
constant.

**Known rough edges** the crossover annotation is placed with a fixed pixel offset and drifts if
the axis range changes; the two panels do not share an x-axis object, so limits must be set twice.

**Labels (2026-10-22).** No suptitle or title in either PNG (they printed "Fig. 5" / "Fig. 5b").
No panel letters inside `crossover_sqrt_full.png` either: the manuscript cites this file as Fig. 3a
and the five-fold zoom as Fig. 3b (`figure_registry.py`), so internal letters would collide.
Legends use the agreed names — flux-matched linear, range-trained network, flux-matched network —
with no run ids; "S.M." is now $m$, and the crossover label prints the photon count as a power of ten.

**Integration pass (2026-10-22).** Print size (180 mm / 120 mm), house style. Crossover lines and
markers are INK (they were an off-palette red); the left panel's log axis is labelled 1, 2, 5, 10,
20 nm with headroom for the legend; 5b's legend moved off the crossover line and its photon axis
labels 2.5, 2, 1.5 and 1 × 10⁵. Still no internal panel letters (registry: 3a, 3b); a merged a/b/c
version is the candidate `cand_fig_crossover_merged.png`.
""" + CAVEAT_HEADER),
    code(SETUP),
    code("""
# --- load ------------------------------------------------------------------------------
def load_scan(name):
    lv, lin, dl, sd = [], [], [], []
    for r in csv.DictReader(open(R / name)):
        lv.append(float(r["level"]))
        lin.append(float(r["linear_matched_nm"]))
        dl.append(float(r["dl_e021_nm"]))
        sd.append(float(r["linear_std"]) if r.get("linear_std") else np.nan)
    o = np.argsort(lv)
    return (np.array(lv)[o], np.array(lin)[o], np.array(dl)[o], np.array(sd)[o])

L, LIN, DL, _      = load_scan("crossover_sqrt_full.csv")       # 71 pts, 1 fold
Lc, LINc, DLc, SDc = load_scan("crossover_sqrt_confirm.csv")    # 13 pts, 5 folds

def crossover(x, ratio):
    for i in range(len(x) - 1):
        if (ratio[i] - 1) * (ratio[i+1] - 1) <= 0:
            return x[i] + (x[i+1] - x[i]) * (1 - ratio[i]) / (ratio[i+1] - ratio[i])
    return np.nan

# networks trained at one flux each (e044/e045/e046), five folds, scored with the flux-matched linear
# on shared frames (verify_flux_matched_pair.py, RESULTS §8aw)
FMS = json.load(open(R / "flux_matched_pair_5fold_summary.json"))
FM_L   = np.array(sorted(float(k) for k in FMS))
FM_NET = np.array([FMS[str(k)]["flux_matched"][0] for k in FM_L])
FM_SD  = np.array([FMS[str(k)]["flux_matched"][1] for k in FM_L])
FM_LIN = np.array([FMS[str(k)]["linear"][0] for k in FM_L])
print("flux-matched networks:", {f"{k:g}": f"{v:.3f} nm, linear/net {l/v:.2f}" for k, v, l in zip(FM_L, FM_NET, FM_LIN)})

XO  = crossover(L,  LIN / DL)
XOc = crossover(Lc, LINc / DLc)
print(f"crossover  1-fold {XO:.3f}   5-fold {XOc:.3f} mag   "
      f"= {photon_fmt(XOc)} photons/frame")
print(f"max premium {np.max(LIN/DL):.3f}x at m = {L[np.argmax(LIN/DL)]:.1f}")
"""),
    code("""
# --- plot ------------------------------------------------------------------------------
# Colours follow the estimator: amber flux-matched linear, teal range-trained network, plum
# flux-matched network. A ratio of two estimators is INK; every crossover marker is INK
# (it was an off-palette red; finding V11).
def photon_tex(m):
    # photon_fmt gives '1.8e5'; print it as 1.8 x 10^5 in the figure
    mant, ex = photon_fmt(m).split("e")
    return f"${mant}\\\\times10^{{{int(ex)}}}$"

fig, ax = plt.subplots(1, 2, figsize=(FULL, 2.75), gridspec_kw=dict(wspace=0.3))

ax[0].plot(L, LIN, "-", color=AMBER, lw=1.5, label=r"F-linear ($\\sqrt{I}$), single fold")
ax[0].plot(L, DL,  "-", color=TEAL,  lw=1.5, label="R-network (5-fold mean)")
ax[0].errorbar(Lc, LINc, yerr=SDc, fmt="o", color=AMBER, mfc="white", ms=2.8, mew=0.8, capsize=1.5,
               lw=0.8, label="F-linear, 5-fold confirmation")
ax[0].errorbar(FM_L, FM_NET, yerr=FM_SD, fmt="s", color=PLUM, ms=4.2, capsize=2, lw=1.0,
               label="F-network (5-fold mean ± s.d.)")
ax[0].set_yscale("log")
ax[0].set_ylim(0.6, 40)          # headroom: the legend sits above every curve and square
fs.plain_log_ticks(ax[0], "y", ticks=(1, 2, 5, 10, 20))
ax[0].set_ylabel(RMSE_LABEL)
ax[0].legend(loc="upper left")

ax[1].plot(L, LIN / DL, "-", color=INK, lw=1.5, label="F-linear / R-network")
ax[1].plot(FM_L, FM_LIN / FM_NET, "s", color=PLUM, ms=4.6,
           label="F-linear / F-network")
ax[1].legend(loc="upper left")
ax[1].axhline(1.0, color=GREY_DARK, ls="--", lw=0.9)
ax[1].axvline(XOc, color=INK, ls=":", lw=1.0)
ax[1].plot([XOc], [1.0], "o", mfc="white", mec=INK, ms=4.6, mew=1.0, zorder=5)
ax[1].set_ylabel("linear / network RMSE (> 1: network better)")
ax[1].set_ylim(0.6, 1.95)
ax[1].annotate(f"crossover $m$ = {XOc:.2f}\\n{photon_tex(XOc)} photons/frame",
               xy=(XOc, 1.0), xytext=(8, -30), textcoords="offset points",
               fontsize=FS_NOTE, color=INK)

for b in ax:
    b.set_xlabel(M_LABEL)
    b.grid(alpha=.25)
    fs.photon_axis(b)      # keep this: the magnitude axis alone does not transfer

fig.tight_layout()
"""),
    code(SAVE_TMPL.format(fname="crossover_sqrt_full.png")),
    md("""
---
### Fig 5b — five-fold zoom on the crossing

Same data, the 13-point five-fold scan only. Kept as a separate figure because the 71-point scan
cannot show fold spread and the 13-point scan cannot show the shape of the curve. The legend sits
lower right, clear of the crossover line, and the photon axis labels 2, 1.5 and 1 x 10^5 so the
narrow window carries more than one photon tick (finding V19).
"""),
    code("""
from matplotlib.ticker import FixedLocator, NullLocator
fig, ax = plt.subplots(figsize=(SINGLE, 3.0))
ax.errorbar(Lc, LINc, yerr=SDc, fmt="o-", color=AMBER, ms=3.2, lw=1.4, capsize=2,
            label=r"F-linear ($\\sqrt{I}$), 5-fold mean ± s.d.")
ax.plot(Lc, DLc, "^-", color=TEAL, ms=3.2, lw=1.4, label="R-network (5-fold mean)")
ax.axvline(XOc, color=INK, ls=":", lw=1.0)
ax.annotate(f"$m$ = {XOc:.2f}  ({photon_tex(XOc)} photons/frame)", xy=(XOc, 0.98),
            xycoords=("data", "axes fraction"), xytext=(4, 0), textcoords="offset points",
            fontsize=FS_NOTE, color=INK, ha="left", va="top")
ax.set_xlabel(M_LABEL)
ax.set_ylabel(RMSE_LABEL)
from photon_axis import photons, magnitude
sec = fs.photon_axis(ax, ticks=())
PT = [t for t in (2.5e5, 2e5, 1.5e5, 1e5, 8e4) if Lc.min() - 0.05 <= magnitude(t) <= Lc.max() + 0.05]
sec.xaxis.set_major_locator(FixedLocator(PT))
sec.xaxis.set_minor_locator(NullLocator())
sec.set_xticklabels([(f"{t/1e5:g}" + r"$\\times10^5$") if t >= 1e5 else (f"{t/1e4:g}" + r"$\\times10^4$")
                     for t in PT])
ax.legend(loc="lower right")

out = R / "crossover_sqrt_confirm.png"
fig.savefig(out); print("wrote", out)
"""),
]

# --------------------------------------------------------------------------- Fig A1
FIGA1 = [
    md("""
# Fig A1 — dark-hole PSF geometry and reference asymmetry

**Point of the figure.** Show that the reference field in these frames is measurably
non-centrosymmetric. That is the empirical condition making single-image inversion well posed, and
it is what licenses the linear estimator to recover even-mode signs at all.

**Source** recomputed from the raw arrays (read-only), so this notebook is self-contained but
streams ~1.3 GB. **`N_MEAN = None` averages all 10,000 frames, which is what the published numbers
(peak/median 483, flip ratio 0.075, antisym 0.56% — about the optical axis) were computed from.** Setting it to a few hundred
runs in a second but shifts every metric in the panel titles by ~1%, and those metrics are quoted
in the Methods — so only reduce it while iterating on layout, and restore it before saving.

**⚠ Claim discipline.** The measured antisymmetric energy fraction is only ~0.56%. The frame is
*mildly* asymmetric, not a one-sided or D-shaped dark hole.

**Corrected 2026-10-16 (RESULTS §8ap, defect a/d).** The inversion used to be about the array centre
(89.5, 89.5), half a pixel off the optical axis at (90, 90); that inflated the asymmetry to 0.249 /
5.9%. It is now taken about the PSF peak. The dark-hole band used to be "median below 2% of peak",
which also captures everything outside the controlled region (20–89 px); it is now bounded by the
profile's tenfold rise beyond its minimum (≈ 20–52 px). Bos et al. (2019) is a **mechanism
analogy**, not a description of this geometry — the caption says so and the figure must not imply
otherwise.

**Known rough edges** six panels is a lot for one figure and the bottom row is arguably
supplementary; the radial profile's dark-hole band is bounded by the profile's tenfold rise beyond its minimum; `origin="lower"` throughout, so it does not match the FITS convention if that matters.

**Integration pass (2026-10-22).** No estimator is shown, so no estimator colour is used: the
profile is INK and the dark-hole band GREY (both were teal). Colour bars carry units. Print size
180 mm. No panel letters (the registry lists none).

**Labels 2026-10-28 (Supplementary Fig. S1).** The mask is the pupil-plane valid-pupil mask drawn on
a focal-plane image. The S1 legend keeps it in the first panel only, as a cyan outline called
"scoring mask" in the panel and drawn for scale only, so that panel now says so. The unlabelled black
outline of the same mask in the I(x) − I(−x) panel is removed (the legend does not describe it).
Titles use the legend's notation, I(x) and I(−x). The bottom-right panel plots |I(x) − I(−x)|,
which is twice the magnitude of the antisymmetric part, and its title now says so (it read
"|antisymmetric part|"). Colour bars say "stored units", as in the legend's "stored intensity units".
No number changed.

**Edge pixels 2026-10-28 (verification).** With the optical axis at pixel 90 of 180, row 0 and column 0
have no inversion partner on the grid, and the modulo in the load cell paired them with a wrapped pixel
((0, 0), (0, 90) and (90, 0) with themselves, which showed as white specks on the log panel of
|I(x) − I(−x)|). The four panels built from the inversion now show only the 179 × 179 sub-grid whose
partners exist, at full-grid pixel coordinates. The metrics in the titles keep the full grid; the load
cell asserts that the sub-grid gives the same values at the printed precision (0.0752 and 0.563% on
both). No number changed.
""" + CAVEAT_HEADER),
    code(SETUP),
    code("""
# --- load & derive ---------------------------------------------------------------------
from matplotlib.colors import LogNorm
import yaml

N_MEAN = None      # None = all 10,000 frames (reproduces the published metrics). See warning above.

cfg  = yaml.safe_load((ROOT / "base.yaml").read_text())
dd   = ROOT / cfg["data_dir"]          # a relative data_dir is relative to the repository root
cam  = np.load(dd / cfg["cam_file"], mmap_mode="r")
mask = np.load(dd / cfg["mask_file"]).astype(bool)

N = cam.shape[0] if N_MEAN is None else int(N_MEAN)
acc = np.zeros(cam.shape[1:], np.float64)          # streamed, so the cube is never fully resident
for s in range(0, N, 1000):
    acc += np.asarray(cam[s:min(s + 1000, N)], np.float64).sum(0)
meanpsf = acc / N

cy, cx = np.unravel_index(np.argmax(meanpsf), meanpsf.shape)   # optical axis = PSF peak, (90, 90)
H, W = meanpsf.shape
flip = meanpsf[np.ix_((2 * cy - np.arange(H)) % H,    # centro-inversion ABOUT THE OPTICAL AXIS
                      (2 * cx - np.arange(W)) % W)]   # (not the array centre, which is 0.5 px off)
asym = meanpsf - flip                              # = 2 x the antisymmetric part A
sym  = meanpsf + flip

peak, med   = meanpsf.max(), np.median(meanpsf[mask])
asym_ratio  = np.linalg.norm(asym) / np.linalg.norm(sym)
anti_energy = ((asym / 2.0) ** 2).sum() / (meanpsf ** 2).sum() * 100.0
print(f"averaged {N} frames")

# Row 0 and column 0 have no inversion partner on the grid (with the axis at 90 on 180 pixels the partner
# would be row/column 180), so the modulo above pairs them with a wrapped pixel; (0, 0), (0, 90) and (90, 0)
# were paired with themselves and showed as white specks on the log panels. The panels built from the
# inversion therefore show only the sub-grid whose partners exist (179 x 179, centred on the axis), drawn at
# full-grid pixel coordinates (2026-10-28). The quoted metrics keep the full grid; on the sub-grid they agree
# at the precision printed in the titles (asserted here).
PR  = slice(max(0, 2 * cy - H + 1), min(H, 2 * cy + 1))
PC  = slice(max(0, 2 * cx - W + 1), min(W, 2 * cx + 1))
EXT = (PC.start - 0.5, PC.stop - 0.5, PR.start - 0.5, PR.stop - 0.5)
assert np.array_equal(meanpsf[PR, PC][::-1, ::-1], flip[PR, PC])     # inside it, the inversion is an exact flip
r_sub = np.linalg.norm(asym[PR, PC]) / np.linalg.norm(sym[PR, PC])
e_sub = ((asym[PR, PC] / 2.0) ** 2).sum() / (meanpsf[PR, PC] ** 2).sum() * 100.0
assert f"{r_sub:.3f}" == f"{asym_ratio:.3f}" and f"{e_sub:.2f}" == f"{anti_energy:.2f}", (r_sub, e_sub)
print(f"paired sub-grid rows {PR.start}-{PR.stop - 1}, cols {PC.start}-{PC.stop - 1}: norm ratio {r_sub:.4f}, "
      f"antisymmetric energy {e_sub:.3f}% (full grid {asym_ratio:.4f}, {anti_energy:.3f}%)")

yy, xx = np.mgrid[:meanpsf.shape[0], :meanpsf.shape[1]]
rad    = np.hypot(yy - cy, xx - cx).astype(int)
rmax   = min(cy, cx, meanpsf.shape[0] - cy, meanpsf.shape[1] - cx)
prof   = np.array([np.median(meanpsf[rad == r]) for r in range(rmax)])
# dark-hole band: inner edge = first radius below 2% of peak; outer edge = last radius before the profile
# rises tenfold above its minimum (the edge of the region the deformable mirror controls)
r_in   = int(np.argmax(prof < 0.02 * peak))
r_min  = r_in + int(np.argmin(prof[r_in:]))
r_out  = r_min + int(np.argmax(prof[r_min:] > 10 * prof[r_min])) - 1
print(f"dark-hole band {r_in}-{r_out} px (profile minimum at {r_min} px)")

print(f"peak/median = {peak/med:.0f}   flip-asymmetry ratio = {asym_ratio:.3f}   "
      f"antisymmetric energy = {anti_energy:.2f}%")
"""),
    code("""
# --- plot ------------------------------------------------------------------------------
# No estimator is involved, so nothing here uses an estimator colour: the profile is INK and the
# dark-hole band GREY (finding V18); every colour bar carries its unit. No panel letters: the
# registry lists none for this figure.
# 2026-11-16: text width (FULL = 130.7 mm), 8 pt text; three rows of two so each map is ~40 mm wide.
# Row 1: the mean frame and its radial profile; row 2: its symmetric part and |I(x) - I(-x)|;
# row 3: I(x) - I(-x) and the local asymmetry fraction (Supplementary Fig. S1 legend).
fig, ax = plt.subplots(3, 2, figsize=(FULL, 6.05), gridspec_kw=dict(hspace=0.42, wspace=0.55))
CB = dict(fraction=0.046, pad=0.03)
def cbar(im, a, label):
    cb = plt.colorbar(im, ax=a, **CB)
    cb.set_label(label, labelpad=2)

im0 = ax[0, 0].imshow(meanpsf, norm=LogNorm(vmin=max(meanpsf[mask].min(), peak*1e-6), vmax=peak),
                      cmap="magma", origin="lower")
# the dark hole as dashed circles about the peak, as in Fig. 1b,c
from matplotlib.patches import Circle
for r_ in (r_in, r_out):
    ax[0, 0].add_patch(Circle((cx, cy), r_, fill=False, ls="--", lw=0.7, color="white"))
ax[0, 0].set_title(f"mean frame (log scale)\\ndashed: dark hole, {r_in}–{r_out} px", fontsize=FS)
cbar(im0, ax[0, 0], "intensity [stored units]")

ax[0, 1].semilogy(range(rmax), prof, lw=1.3, color=INK)
ax[0, 1].axhline(0.02 * peak, ls="--", color=GREY_DARK, lw=0.8, label="2% of peak")
ax[0, 1].axvspan(r_in, r_out, color=GREY, alpha=0.25, lw=0, label=f"dark hole {r_in}–{r_out} px")
ax[0, 1].set_xlabel("radius from peak [px]"); ax[0, 1].set_ylabel("median intensity\\n[stored units]")
ax[0, 1].set_title("radial median profile", fontsize=FS); ax[0, 1].legend(loc="upper right")

for j, (arr, ttl) in enumerate([(sym[PR, PC] / 2, r"symmetric part $\\frac{1}{2}[I(x)+I(-x)]$"),
                                (np.abs(asym[PR, PC]), "$|I(x)-I(-x)|$")]):
    a = ax[1, j]
    v = np.percentile(arr[arr > 0], 99.5) if (arr > 0).any() else 1
    im = a.imshow(arr, cmap="magma", origin="lower", extent=EXT,
                  norm=LogNorm(vmin=max(v*1e-5, 1e-30), vmax=v))
    a.set_title(ttl, fontsize=FS); cbar(im, a, "intensity [stored units]")

# the panels built from the inversion show the paired sub-grid only (PR, PC; see the load cell)
amax = np.percentile(np.abs(asym[PR, PC]), 99.5)
im1 = ax[2, 0].imshow(asym[PR, PC], cmap="RdBu_r", vmin=-amax, vmax=amax, origin="lower", extent=EXT)
ax[2, 0].set_title("$I(x) - I(-x)$", fontsize=FS)
cbar(im1, ax[2, 0], "difference [stored units]")

frac = np.where((rad >= r_in) & (rad <= r_out), asym / np.where(sym == 0, np.nan, sym), np.nan)[PR, PC]   # inside the dark hole
im2 = ax[2, 1].imshow(frac, cmap="RdBu_r", vmin=-0.5, vmax=0.5, origin="lower", extent=EXT)
ax[2, 1].set_title("local asymmetry fraction (dark hole)", fontsize=FS)
cbar(im2, ax[2, 1], "fraction")

for a in ax.ravel():
    if a is not ax[0, 1]:
        a.set_xticks([]); a.set_yticks([]); a.grid(False)
        for sp in a.spines.values():
            sp.set_visible(False)

# no suptitle: it printed the working number "Fig. A1" inside the image (removed 2026-10-22);
# "mildly asymmetric, not one-sided" is the caption's job, and the measured numbers are in the titles
fig.tight_layout(h_pad=1.2, w_pad=2.4)
"""),
    code(SAVE_TMPL.format(fname="psf_geometry.png")),
]

# --------------------------------------------------------------------------- Fig S1
FIGS1 = [
    md("""
# Fig S1 — radial / angular decomposition

**Point of the figure.** Answer the objection that the benchmark's fixed 20 nm wavefront amplitude
is what produces the network's faint-end advantage. It does not: the advantage sits in the angular
component, which a known radius cannot supply.

**Source** `results/norm_diagnostic.csv` (six magnitudes, five folds) and
`results/norm_diagnostic_xover.csv` (the 5.8–6.4 grid used to measure what the excluded
norm-matched variant would do to the crossover).

**The three panels are one argument** (a) both estimators shrink at faint flux — the linear one
much more; (b) but the network still leads on cos θ, which the prior cannot help with; (c) handing
both the norm for free does not remove the premium. Panels (b) and (c) are the point. If a redraw
has to drop one, drop (a).

**Known rough edges** the three panels are equal width although (b) carries the argument;
`norm-matched` appears in the legend without explaining that it is a diagnostic and not a
competing estimator, which is exactly the misreading the caption has to prevent.

**Labels (2026-10-22).** The suptitle printed the working number "Fig. S1"; it is gone. Legends use
the agreed names (flux-matched linear, range-trained network), no run ids. The network was trained
on m = 3–10, so its m = 0 (noiseless) markers are drawn hollow in every panel and (a) says why; the
data are unchanged.

**Integration pass (2026-10-22) — supersedes the hollow markers above.** The noiseless level sits in
its own shaded slot left of an axis break, unconnected to the magnitudes, with no photon count above
it (the photon axis used to give it 3.9 × 10⁷ photons/frame). The y label of (a) names the quantity
the script computes, a ratio of means ⟨‖â‖⟩/⟨‖a‖⟩. One legend, in (c), keys all three panels. Print
size 180 mm.

**Redraw 2026-10-28 (Supplementary Fig. S5) — supersedes the noiseless slot above.** Design rule: no
noise-free content in any figure except the rank-convergence figure. Level 0 is dropped at load, so
every panel shows the measured magnitudes m = 3, 6, 8, 9, 10 on a plain magnitude axis with the
photons-per-frame twin. Titles and labels follow the Supplementary Fig. S5 legend: (a) norm ratio,
(b) mean cos θ, (c) coefficient-space error as is (solid) and with every prediction rescaled to the
known norm (dashed; it was "norm given for free"). The load cell prints the Supplementary Note 4
ratios (as is, both rescaled, ratio of 1 − cos θ) for checking. The legend of (c) now stays inside the
axes; the save cell passes the x labels as bbox artists, because `bbox="tight"` ignores x-label width
and the arrow of (c)'s label was only kept before by the legend that overhung the axes.
""" + CAVEAT_HEADER),
    code(SETUP),
    code("""
# --- load ------------------------------------------------------------------------------
def load_norm(name):
    d = {}
    for r in csv.DictReader(open(R / name)):
        d.setdefault(r["estimator"], []).append(
            {k: (v if k == "estimator" else float(v)) for k, v in r.items()})
    for k in d:
        d[k].sort(key=lambda r: r["level"])
    return d

# measured magnitudes only: the noise-free row (level 0) is dropped here, so no panel can show it
N  = {est: [r for r in rows if r["level"] > 0] for est, rows in load_norm("norm_diagnostic.csv").items()}
NX = load_norm("norm_diagnostic_xover.csv")
col = lambda est, key, src=None: np.array([r[key] for r in (src or N)[est]])

lv = col("linear", "level")
assert np.array_equal(lv, col("dl", "level"))
print(f"{'m':>5} {'|a^|/|a| lin':>13} {'net':>7} {'cos lin':>9} {'net':>8} {'1-cos ratio':>12}"
      f" {'lin/net as is':>14} {'both rescaled':>14}")
for i, L in enumerate(lv):
    cl, cd = col("linear", "cos_theta")[i], col("dl", "cos_theta")[i]
    print(f"{L:5.0f} {col('linear','norm_ratio')[i]:13.3f} {col('dl','norm_ratio')[i]:7.3f} "
          f"{cl:9.4f} {cd:8.4f} {(1-cl)/(1-cd):12.2f}"
          f" {col('linear','err_nm')[i]/col('dl','err_nm')[i]:14.2f}"
          f" {col('linear','err_normmatched_nm')[i]/col('dl','err_normmatched_nm')[i]:14.2f}")
"""),
    code("""
# --- plot ------------------------------------------------------------------------------
# Measured magnitudes only (m = 3, 6, 8, 9, 10): no noise-free slot.
# Titles and labels follow the Supplementary Fig. S5 legend.
# 2026-11-16: text width (FULL = 130.7 mm), 8 pt text: a and b on the top row, c (whose legend keys all
# three panels) spans the bottom row
fig = plt.figure(figsize=(FULL, 5.0))
gs = fig.add_gridspec(2, 2, hspace=0.80, wspace=0.55)
ax = [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, :])]
style = {"linear": (AMBER, "s", "F-linear ($\\\\sqrt{I}$)"),
         "dl":     (TEAL,  "^", "R-network")}

for est, (c, mk, lbl) in style.items():
    cos = np.asarray(col(est, "cos_theta"), float)
    ax[0].plot(lv, col(est, "norm_ratio"), mk + "-", color=c, ms=3.2, lw=1.3, label=lbl)
    # thin dotted: mean cos θ, the norm ratio at which the squared error is smallest for this direction error
    ax[0].plot(lv, cos, ls=(0, (1.2, 1.6)), color=c, lw=0.9)
    # angular error sqrt(2(1 - cos θ)), the one direction measure of the paper
    ax[1].semilogy(lv, np.sqrt(2 * (1 - cos)), mk + "-", color=c, ms=3.2, lw=1.3, label=lbl)
    ax[2].plot(lv, col(est, "err_nm"), mk + "-", color=c, ms=3.2, lw=1.3, label=lbl)
    ax[2].plot(lv, col(est, "err_normmatched_nm"), "--", color=c, lw=1.0, alpha=.7)

ax[0].axhline(1.0, color=GREY_DARK, ls="--", lw=0.9)
# the thin dotted lines are explained in the legend (Supplementary Fig. S5a)
ax[0].set_ylabel(r"norm ratio $\\langle\\|\\hat a\\|\\rangle / \\langle\\|a\\|\\rangle$")
fs.title(ax[0], "a", "size: norm ratio", pad=27)

ax[1].set_ylabel(r"angular error $\\sqrt{2(1-\\cos\\theta)}$")
fs.title(ax[1], "b", "direction: angular error", pad=27)

ax[2].set_ylabel("coefficient-space error [nm]")
fs.title(ax[2], "c", "error, as is and rescaled", pad=27)
ax[2].set_ylim(0, 19.5)                 # headroom: the one legend (it keys all three panels) sits above the data
from matplotlib.lines import Line2D
h_, l_ = ax[2].get_legend_handles_labels()
h_ += [Line2D([], [], color=INK, lw=1.3), Line2D([], [], color=INK, lw=1.0, ls="--", alpha=.7)]
l_ += ["solid: as is", "dashed: rescaled to\\nthe known norm"]
ax[2].legend(h_, l_, loc="upper left", fontsize=FS_NOTE - 0.2, handlelength=1.5, handletextpad=0.5)

for b in ax:
    b.set_xlabel(fs.M_LABEL)
    b.grid(alpha=.25)
    b.set_xlim(2.6, 10.4)
    b.set_xticks(range(3, 11))
    fs.photon_axis(b)
fig.subplots_adjust(left=0.12, right=0.975, bottom=0.085, top=0.905)
"""),
    code("""
# --- save ------------------------------------------------------------------------------
# bbox="tight" collapses the width of x labels (matplotlib Axes.get_tightbbox), and the magnitude
# label is wider than these panels, so it is named explicitly or the arrow of (c) is cropped.
out = R / "norm_diagnostic.png"
fig.savefig(out, bbox_extra_artists=fig.get_default_bbox_extra_artists() + [b.xaxis.label for b in fig.axes])
print("wrote", out, f"({out.stat().st_size/1024:.0f} KB)")
"""),
]

NOTEBOOKS = {
    "fig0_protocol.ipynb": FIG0,
    "fig1_rank_convergence.ipynb": FIG1,
    "fig2_permode.ipynb": FIG2,
    "fig3_noise_scaling.ipynb": FIG3,
    "fig4_example_reconstruction.ipynb": FIG4,
    "fig5_crossover.ipynb": FIG5,
    "figA1_psf_geometry.ipynb": FIGA1,
    "figS1_norm_diagnostic.ipynb": FIGS1,
}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="overwrite existing notebooks")
    ap.add_argument("--only", nargs="+", metavar="NAME", choices=sorted(NOTEBOOKS),
                    help="write only these notebooks (the others keep their executed outputs)")
    a = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    for name, cells in NOTEBOOKS.items():
        if a.only and name not in a.only:
            continue
        p = OUT / name
        if p.exists() and not a.force:
            print(f"[skip] {name} (exists; --force to overwrite)")
            continue
        p.write_text(json.dumps(notebook(cells), indent=1, ensure_ascii=False))
        n_code = sum(1 for c in cells if c["cell_type"] == "code")
        print(f"[ok]   {name:<38} {len(cells)} cells ({n_code} code)")
    print(f"\n{len(NOTEBOOKS)} notebooks in {OUT}")


if __name__ == "__main__":
    main()
