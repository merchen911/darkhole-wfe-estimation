#!/usr/bin/env python
"""Figure for the manuscript section on the second optical configuration (working name "Fig K").

(a) linear / network RMSE ratio against photons per frame for three comparisons, so the crossings of
    different optics share one transferable axis (with UL_LINEAR_V2=1, the manuscript's case, the 71-point inputs are
    results/crossover_sqrt_full_v2_5fold.csv and results/kasi/crossover_g00_full_v2_5fold.csv: F-linear and R-network
    five-fold means since 2026-12-01; without it, the recipe-v1 fold-0 files below):
      original benchmark, 20 nm fixed       results/crossover_sqrt_full.csv       (71 pt; linear fold 0,
                                                                                   R-network e021
                                                                                   5-fold mean)
      second configuration, 20 nm fixed     results/kasi/crossover_g00_full.csv   (71 pt, fold 0, e041)
      second configuration, 10–40 nm,       results/kasi/amplitude.json  E1/g02  (5 folds pooled, e042 vs
        amplitude unknown to both                                                  linear fit on g02)
    The crossings quoted in the text are the 5-fold values (5.82, 6.35, 5.60); the curves are the scans.
(b) second configuration: both estimators (independent test set, √mean MSE) against the photon-noise
    Cramér–Rao bound and the van Trees bound, from results/kasi/crb_g01.json.

Names printed in the figure (agreed 2026-10-22): R-network (e021 / e041 / e042), flux-matched
network (e044-e046 benchmark, e047/e048 second configuration), F-linear (√I, refit at each
flux). No run ids and no working figure number in the image.

Integration pass (2026-10-22): house style from figstyle.py at print size (180 mm); colours follow
the estimator in both panels (a used teal/plum for configurations); (a) states each ratio's
denominator in its two legend titles; both panels carry a top stellar-magnitude axis; (b)'s log axis
is labelled with plain numbers.

Usage:  python -B figures/make_kasi_figure.py  ->  results/figK_second_configuration.png
"""
from __future__ import annotations
import sys as _sys
from pathlib import Path as _Path
_ROOT = _Path(__file__).resolve().parents[1]          # the repository root (README.md, "Layout")
_sys.path[:0] = [str(_ROOT / _d) for _d in ('linear', 'analysis', 'figures')] + [str(_ROOT)]   # code folders importable by name

import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import figtext; figtext.install()  # Liberation Sans and sentence-case labels on every savefig (figtext.py)
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

HERE = Path(__file__).resolve().parents[1]
R = HERE / "results"
sys.path.insert(0, str(HERE))
import figstyle as fs  # noqa: E402
from figstyle import TEAL, AMBER, GREY_DARK, INK, PLUM, FULL, FS_NOTE, RMSE_LABEL  # noqa: E402
from photon_axis import photons, magnitude  # noqa: E402  (same F0 / t_exp for both configurations)

fs.apply()


def scan(path, dlcol):
    rows = list(csv.DictReader(open(path)))
    m = np.array([float(r["level"]) for r in rows])
    return m, np.array([float(r["linear_matched_nm"]) / float(r[dlcol]) for r in rows])


def m_axis(ax):
    """Secondary magnitude axis on top of a photons-per-frame axis (finding V19)."""
    sec = ax.secondary_xaxis("top", functions=(magnitude, photons))
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
    sec.xaxis.set_major_locator(FixedLocator([3, 4, 5, 6, 7, 8, 9, 10]))
    sec.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    sec.xaxis.set_minor_locator(NullLocator())
    sec.set_xlabel(r"stellar magnitude $m$", fontsize=fs.FS, labelpad=3)
    sec.tick_params(labelsize=fs.FS_TICK)
    return sec


def main():
    # UL_LINEAR_V2=1: every linear input from the recipe-v2 files (linear_cache.py); output *_v2.png
    import os
    V = "_v2" if os.environ.get("UL_LINEAR_V2") == "1" else ""
    # Colours follow the ESTIMATOR in both panels (finding V4/F5): a ratio over the range-trained
    # network is INK and the configuration is the line style; a ratio over a flux-matched network is
    # a PLUM square (filled = benchmark, open = second configuration).
    # 2026-11-16: drawn at the manuscript's text width (FULL = 130.7 mm) with 8 pt text; the two panels
    # are stacked so each spans the width and the legends sit clear of the data
    fig, ax = plt.subplots(2, 1, figsize=(FULL, 5.75), gridspec_kw=dict(hspace=0.62))

    F5 = "_5fold" if V else ""          # 2026-12-01: v2 uses the five-fold mean F-linear of the 71-magnitude scans
    m0, r0 = scan(R / f"crossover_sqrt_full{V}{F5}.csv", "dl_e021_nm")
    m1, r1 = scan(R / "kasi" / f"crossover_g00_full{V}{F5}.csv", "dl_e041_nm")
    e1 = json.loads((R / "kasi" / f"amplitude{V}.json").read_text())["E1"]["g02"]["table"]
    m2 = np.array(sorted(float(k) for k in e1 if float(k) > 0))
    r2 = np.array([e1[f"{k:.1f}"][1] / e1[f"{k:.1f}"][3] for k in m2])
    lines = []
    for m, r, ls, mk, lbl in [(m0, r0, "-", None, "primary dataset, 20 nm"),
                              (m1, r1, "--", None, "secondary dataset, 20 nm"),
                              (m2, r2, ":", "o", "secondary dataset, 10–40 nm,\namplitude unknown")]:
        lines += ax[0].plot(photons(m), r, ls=ls, marker=mk, color=INK, lw=1.3, ms=2.6, label=lbl)
    # networks trained at one flux (RESULTS §8aw): benchmark five-fold on shared frames; second
    # configuration five folds on the independent set (RESULTS §8bj) — points, not scans
    fm_b = json.loads((R / f"flux_matched_pair_5fold{V}_summary.json").read_text())
    mb = np.array(sorted(float(k) for k in fm_b))
    # legend without fold counts; the caption states the five-fold means
    # primary: translucent diamonds, secondary: open squares, so that coinciding points stay visible
    from matplotlib.colors import to_rgba
    sq = ax[0].plot(photons(mb), [fm_b[str(k)]["linear"][0] / fm_b[str(k)]["flux_matched"][0] for k in mb],
                    "D", color=PLUM, mfc=to_rgba(PLUM, 0.4), mec=PLUM, mew=1.0, ms=5.0,
                    label="primary dataset")
    fm_k = json.loads((R / "kasi" / f"flux_matched_independent_g05_5fold{V}.json").read_text())
    mk_ = np.array([float(k) for k in ("3.0", "6.0")])
    rk = np.array([fm_k[k]["ratio"] for k in ("3.0", "6.0")])            # [mean, fold s.d.]
    eb = ax[0].errorbar(photons(mk_), rk[:, 0], yerr=rk[:, 1], fmt="s", color=PLUM, mfc="white", mew=1.1,
                        ms=4.6, capsize=1.5, lw=0.9, label="secondary dataset")
    sq += [eb]
    ax[0].axhline(1.0, color=GREY_DARK, ls="--", lw=0.9)
    ax[0].set_xscale("log"); ax[0].invert_xaxis()
    ax[0].set_xlabel("photons per frame (fainter →)")
    ax[0].set_ylabel("F-linear / network RMSE\n(> 1: network better)")
    ax[0].set_ylim(0.45, 2.45)   # low enough for the m = 3 points (0.51, 0.54)
    fs.title(ax[0], "a", "R-network crosses F-linear; F-networks stay level or ahead" if V
             else "R-network crosses F-linear; F-networks do not", pad=30)
    l1 = ax[0].legend(handles=lines, loc="upper left", title="÷ R-network",
                      fontsize=FS_NOTE - 0.4, title_fontsize=FS_NOTE - 0.2, alignment="left")
    ax[0].add_artist(l1)
    ax[0].legend(handles=sq, loc="lower right", title="÷ F-network",
                 fontsize=FS_NOTE - 0.4, title_fontsize=FS_NOTE - 0.2, alignment="left")
    m_axis(ax[0])

    crb = json.loads((R / "kasi" / f"crb_g01{V}.json").read_text())["rows"]
    N = np.array([r["photons"] for r in crb])
    for key, c, mk, lbl in [("linear_rms", AMBER, "s-", r"F-linear ($\sqrt{I}$)"),
                            ("dl_rms", TEAL, "^-", "R-network")]:
        # open markers: the dense points at m = 6.2-7.4 stay distinguishable
        ax[1].plot(N, [r[key] for r in crb], mk, color=c, ms=2.8, lw=1.3, mfc="white", mew=0.8, label=lbl)
    ax[1].plot(N, [r["crb"] for r in crb], "-", color=INK, lw=1.4, label="Cramér–Rao bound (unbiased)")
    ax[1].plot(N, [r["van_trees"] for r in crb], ":", color=INK, lw=1.1, label="van Trees bound (Gaussian prior)")
    # flux-matched networks on the same independent frames, sqrt(mean MSE) like the curves
    pts = []
    for e, m in (("e047", 3.0), ("e048", 6.0)):
        per_fold = []
        for k in range(5):                     # five folds, each scored on all 2,000 independent frames
            z = np.load(R / "kasi" / "independent_g05_fm" / e / f"dl_fold{k}.npz")
            i = [round(float(x), 2) for x in z["levels"]].index(m)
            per_fold.append(float(np.sqrt(np.mean(z["test_per_sample"][i] ** 2))))
        pts.append((photons(m), float(np.mean(per_fold))))
    ax[1].plot([p[0] for p in pts], [p[1] for p in pts], "s", color=PLUM, mfc=to_rgba(PLUM, 0.4), mec=PLUM,
               mew=1.0, ms=5.0, zorder=1, label="F-network")
    ax[1].set_xscale("log"); ax[1].set_yscale("log"); ax[1].invert_xaxis()
    lo = min(min(r["crb"] for r in crb), min(p[1] for p in pts))
    ax[1].set_ylim(lo * 0.7, 90)                 # room for the legend above the curves
    fs.plain_log_ticks(ax[1], "y", ticks=(0.1, 0.2, 0.5, 1, 2, 5, 10, 20))
    ax[1].set_xlabel("photons per frame (fainter →)")
    ax[1].set_ylabel(RMSE_LABEL)
    fs.title(ax[1], "b", "secondary dataset: estimators and the photon-noise bounds", pad=30)
    ax[1].legend(loc="upper left", fontsize=FS_NOTE - 0.4)
    m_axis(ax[1])
    out = R / f"figK_second_configuration{V}.png"
    fig.savefig(out); plt.close(fig)
    print(f"wrote {out}")
    print("(a) squares, F-linear / F-network:",
          {f"{k:g}": round(fm_b[str(k)]["linear"][0] / fm_b[str(k)]["flux_matched"][0], 4) for k in mb},
          {k: [round(v, 4) for v in fm_k[k]["ratio"]] for k in ("3.0", "6.0")})
    print("(b) F-network sqrt(mean MSE):", [(f"{p[0]:.3g}", round(p[1], 4)) for p in pts])


if __name__ == "__main__":
    main()
