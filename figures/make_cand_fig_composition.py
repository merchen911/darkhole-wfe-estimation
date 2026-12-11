#!/usr/bin/env python
"""Candidate figure: what the F-network's advantage is made of (coefficient space).

Reads only. Inputs (all five folds pooled by run_norm_diagnostic.py, 10,000 validation frames
per cell, coefficient space = 33 Noll modes j=4..36 scaled to nm):
  results/norm_diagnostic.json        linear (flux-matched, PCA(500)->ridge on sqrt(I), refit
                                      per fold and per m) and the R-network, at
                                      m = 0 (noiseless), 3, 6, 8, 9, 10
  results/norm_diagnostic_e04{4,5,6}.json   F-network at m = 3, 6, 9 (one network
                                      per m, inference only, skip_linear=True)

Writes:
  results/cand_fig_composition.png
  results/cand_fig_composition_numbers.md

Panels
  a  linear / F-network coefficient-space error at m = 3, 6, 9: as is, and after
     rescaling every prediction of BOTH estimators to the known norm (a diagnostic only)
  b  angular error sqrt(2(1 - cos theta)) vs m (log y)
  c  norm ratio <|ahat|>/<|a|> vs m

The per-fold values are not stored by run_norm_diagnostic.py (one accumulator per cell across
folds), so no fold spread is drawn. Level 0 is the noiseless passthrough and is not drawn on
the m axis.

    CUDA_VISIBLE_DEVICES="" python -B figures/make_cand_fig_composition.py
"""
from __future__ import annotations
import sys as _sys
from pathlib import Path as _Path
_ROOT = _Path(__file__).resolve().parents[1]          # the repository root (README.md, "Layout")
_sys.path[:0] = [str(_ROOT / _d) for _d in ('linear', 'analysis', 'figures')] + [str(_ROOT)]   # code folders importable by name

import json
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import figtext; figtext.install()  # Liberation Sans and sentence-case labels on every savefig (figtext.py)
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

HERE = Path(__file__).resolve().parents[1]
R = HERE / "results"
import sys
sys.path.insert(0, str(HERE))
from photon_axis import add_photon_axis, photons  # noqa: E402
import figstyle as fs  # noqa: E402  (house style: print size, text sizes, palette)

OUT_PNG = R / "cand_fig_composition.png"
OUT_MD = R / "cand_fig_composition_numbers.md"
# UL_LINEAR_V2=1: the linear cells come from the recipe-v2 run (run_norm_diagnostic.py --v2 --skip-dl; shared cache,
# shared validation draw), the network cells from the stored files (independent of the linear); outputs *_v2.
# The comparison with the printed table (recipe v1) is then informational.
import os  # noqa: E402
V2 = os.environ.get("UL_LINEAR_V2") == "1"
LIN_V2_FILE = "norm_diagnostic_v2_linear.json"
if V2:
    OUT_PNG = R / "cand_fig_composition_v2.png"
    OUT_MD = R / "cand_fig_composition_v2_numbers.md"

TEAL, AMBER, GREY, INK = "#0f766e", "#b45309", "#94a3b8", "#334155"
PLUM = "#7c3aed"
fs.apply()

FM_FILES = {3.0: "norm_diagnostic_e044.json", 4.5: "norm_diagnostic_e049.json",
            6.0: "norm_diagnostic_e045.json", 9.0: "norm_diagnostic_e046.json",
            10.0: "norm_diagnostic_e050.json"}   # 4.5, 10 added 2026-10-26 (RESULTS 8bk)
REF_FILE = "norm_diagnostic.json"
M_FM = [3.0, 4.5, 6.0, 9.0, 10.0]
M_PUB = [3.0, 6.0, 9.0]                    # levels in the Supplementary Note 7 table
M_REF = [3.0, 6.0, 8.0, 9.0, 10.0]          # level 0 = noiseless, not on the m axis

# Supplementary Note 7 table, results/ms_05_supplementary.md (m = 3, 6, 9)
PUBLISHED = {
    "linear r/R":              ([0.997, 0.986, 0.866], 3),
    "linear cos":              ([0.9984, 0.9890, 0.8621], 4),
    "network r/R":             ([0.998, 0.991, 0.953], 3),
    "network cos":             ([0.9988, 0.9930, 0.9331], 4),
    "lin/net as is":           ([1.38, 1.30, 1.41], 2),
    "lin/net both rescaled":   ([1.16, 1.25, 1.44], 2),
    "ratio of (1 - cos)":      ([1.33, 1.57, 2.06], 2),
}


# --------------------------------------------------------------------------------------- load
def load():
    ref = json.load(open(R / REF_FILE))
    cfg = ref["config"]
    assert cfg["features"] == "sqrt" and int(cfg["folds"]) == 5 and int(cfg["pca_k"]) == 500
    assert not cfg["skip_linear"] and not cfg["skip_dl"]
    pc = ref["per_cell"]
    lin = {m: pc[f"linear@{m:g}"] for m in M_REF}
    rng_net = {m: pc[f"dl@{m:g}"] for m in M_REF}
    fm = {}
    for m, fn in FM_FILES.items():
        d = json.load(open(R / fn))
        c = d["config"]
        assert not c["skip_dl"] and int(c["folds"]) == 5
        assert [float(x) for x in d["levels"]] == [m], (fn, d["levels"])
        fm[m] = d["per_cell"][f"dl@{m:g}"]
        fm[m]["_exp"] = c["exp"]
        if not c["skip_linear"]:
            # e049/e050 were run with both phases: the linear cell is recomputed with the same
            # recipe and seeds; where the reference file has it (m = 10) the two must agree.
            Lc = d["per_cell"][f"linear@{m:g}"]
            if m in lin:
                assert abs(Lc["err_nm"] - lin[m]["err_nm"]) < 1e-6, (m, Lc["err_nm"], lin[m]["err_nm"])
            else:
                lin[m] = Lc
    if V2:
        v2 = json.load(open(R / LIN_V2_FILE))
        assert v2["config"].get("v2") and v2["config"]["skip_dl"] and int(v2["config"]["folds"]) == 5
        lin = {m: v2["per_cell"][f"linear@{m:g}"] for m in sorted(set(M_REF) | set(M_FM))}
    for dct in (lin, rng_net, fm):
        for m, r in dct.items():
            assert r["n"] == 10000, (m, r["n"])
    return ref, lin, rng_net, fm


def derived(lin, fm):
    rows = {}
    for m in M_FM:
        L, N = lin[m], fm[m]
        rows[m] = {
            "lin_rR": L["norm_ratio"], "lin_cos": L["cos_theta"],
            "net_rR": N["norm_ratio"], "net_cos": N["cos_theta"],
            "lin_err": L["err_nm"], "net_err": N["err_nm"],
            "lin_err_rs": L["err_normmatched_nm"], "net_err_rs": N["err_normmatched_nm"],
            "ratio_asis": L["err_nm"] / N["err_nm"],
            "ratio_rs": L["err_normmatched_nm"] / N["err_normmatched_nm"],
            "ang_lin": 1 - L["cos_theta"], "ang_net": 1 - N["cos_theta"],
            "ang_ratio": (1 - L["cos_theta"]) / (1 - N["cos_theta"]),
            "ang_ratio_from_4dp": (1 - round(L["cos_theta"], 4)) / (1 - round(N["cos_theta"], 4)),
            "lin_gain_rs": 1 - L["err_normmatched_nm"] / L["err_nm"],
            "net_gain_rs": 1 - N["err_normmatched_nm"] / N["err_nm"],
        }
    return rows


# --------------------------------------------------------------------------------- regression
def regression(rows):
    keymap = {"linear r/R": "lin_rR", "linear cos": "lin_cos", "network r/R": "net_rR",
              "network cos": "net_cos", "lin/net as is": "ratio_asis",
              "lin/net both rescaled": "ratio_rs", "ratio of (1 - cos)": "ang_ratio"}
    out = []
    for name, (vals, nd) in PUBLISHED.items():
        for m, pub in zip(M_PUB, vals):
            got = rows[m][keymap[name]]
            ok = round(got, nd) == round(pub, nd) if not V2 else None     # v2: printed values are recipe v1
            note = ""
            if name == "ratio of (1 - cos)":
                alt = rows[m]["ang_ratio_from_4dp"]
                note = f"from 4-dp cos values: {alt:.4f} -> {round(alt, nd):.{nd}f}"
            out.append((name, m, pub, got, nd, ok, note))
    return out


# ---------------------------------------------------------------------------------------- plot
def plot(lin, rng_net, fm, rows, R_prior):
    # drawn at its 180 mm print width (figstyle.FULL); the range-trained network is drawn opaque
    # (alpha 0.9 rendered it #27837c instead of the palette teal; finding V18)
    # 2026-11-16: drawn at the manuscript's text width (figstyle.FULL = 130.7 mm) with 8 pt text; three
    # panels in one row left each 35 mm wide, so a spans the top row and b, c share the bottom row
    fig = plt.figure(figsize=(fs.FULL, 4.9))
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 1], hspace=0.78, wspace=0.62)
    axs = [fig.add_subplot(gs[0, :]), fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])]
    xlim = (2.0, 10.5)

    # ---- a: error ratio and angular-error ratio (nothing given to either estimator; 2026-10-29: the
    #      rescaled-to-known-norm bars moved to Supplementary Note 4 as a check of the fixed amplitude)
    ax = axs[0]
    w = 0.34                       # five fluxes, 1 mag apart at the faint end: narrow paired bars
    asis = [rows[m]["ratio_asis"] for m in M_FM]
    rs = [float(np.sqrt(rows[m]["ang_ratio"])) for m in M_FM]   # angular error sqrt(2(1-cos)) ratio
    xa = np.array(M_FM) - w / 2
    xb = np.array(M_FM) + w / 2
    ax.bar(xa, asis, width=w, color=PLUM, edgecolor=PLUM, lw=0.8, zorder=3)
    ax.bar(xb, rs, width=w, color="white", edgecolor=PLUM, hatch="////", lw=0.8, zorder=3)
    # (the bar values are no longer printed: at 8 pt they overlapped; they are tabulated in the
    #  Supplementary Note "Size and direction of the error")
    ax.axhline(1.0, color=INK, ls="--", lw=0.9, zorder=4)
    ax.set_ylim(0, 2.6)
    ax.set_ylabel("F-linear / F-network\n(coefficient space)")
    fs.title(ax, "a", "error ratio, coefficient space", pad=30)   # coefficient-space ratios; the matched ratio of Table 1 is a map-space ratio
    ax.legend(handles=[Patch(facecolor=PLUM, edgecolor=PLUM, label="error ‖â − a‖"),
                       Patch(facecolor="white", edgecolor=PLUM, hatch="////",
                             label="angular error √(2(1 − cos θ))"),
                       Line2D([], [], color=INK, ls="--", lw=0.9,
                              label="equal error")],
              fontsize=fs.FS_NOTE - 0.8, loc="upper left")
    ax.set_xticks(M_FM)
    ax.set_xticklabels([f"{m:g}" for m in M_FM])

    # ---- b: angular error sqrt(2(1 - cos theta)), log y
    ax = axs[1]
    M_LIN = sorted(lin)                      # M_REF plus m = 4.5 from norm_diagnostic_e049.json
    ang = lambda d, ms: [np.sqrt(2 * (1 - d[m]["cos_theta"])) for m in ms]  # noqa: E731
    ax.semilogy(M_LIN, ang(lin, M_LIN), "s-", color=AMBER, ms=3.4, lw=1.3, label="F-linear", zorder=3)
    ax.semilogy(M_REF, ang(rng_net, M_REF), "^-", color=TEAL, ms=3.6, lw=1.2, label="R-network", zorder=3)
    ax.semilogy(M_FM, ang(fm, M_FM), "o:", color=PLUM, ms=4.4, lw=1.1, label="F-network\n(one per $m$)", zorder=4)
    ax.set_ylim(0.03, 6.0)                 # headroom for the legend above the data
    ax.legend(fontsize=fs.FS_NOTE - 0.6, loc="upper left")       # keys panels b and c
    ax.set_ylabel(r"angular error $\sqrt{2(1-\cos\theta)}$" + "\n(coefficient space)")
    fs.title(ax, "b", "angular error", pad=30)

    # ---- c: norm ratio
    ax = axs[2]
    ax.plot(M_LIN, [lin[m]["norm_ratio"] for m in M_LIN], "s-", color=AMBER, ms=3.4, lw=1.3,
            label="F-linear", zorder=3)
    ax.plot(M_REF, [rng_net[m]["norm_ratio"] for m in M_REF], "^-", color=TEAL, ms=3.6, lw=1.2,
            label="R-network", zorder=3)
    ax.plot(M_FM, [fm[m]["norm_ratio"] for m in M_FM], "o:", color=PLUM, ms=4.4, lw=1.1,
            label="F-network (one per $m$)", zorder=4)
    # thin dotted: each estimator's mean cos theta, the norm ratio at which its squared error is smallest for its
    # direction error
    for d, ms_, c in ((lin, M_LIN, AMBER), (rng_net, M_REF, TEAL), (fm, M_FM, PLUM)):
        ax.plot(ms_, [d[m]["cos_theta"] for m in ms_], ls=(0, (1.2, 1.6)), color=c, lw=0.9, zorder=2)
    ax.axhline(1.0, color=INK, ls="--", lw=0.9)
    ax.text(10.4, 1.003, "no shrinkage", ha="right", va="bottom", fontsize=fs.FS_NOTE, color=INK)
    # the thin dotted lines are explained in the legend (figure_captions.md, Fig. 3c)
    ax.set_ylim(0.75, 1.03)
    ax.set_ylabel(r"norm ratio $\langle\|\hat a\|\rangle / \langle\|a\|\rangle$"
                  + "\n(coefficient space)")
    fs.title(ax, "c", "norm ratio (shrinkage)", pad=30)

    for ax in axs:
        ax.set_xlim(*xlim)
        if ax is not axs[0]:
            ax.set_xticks([3, 4, 5, 6, 7, 8, 9, 10])
        else:
            ax.set_xticks(M_FM)
            ax.set_xticklabels([f"{m:g}" for m in M_FM])
        ax.set_xlabel(fs.M_LABEL)
        fs.photon_axis(ax)
    # explicit margins: tight_layout cannot handle the photon twin axes, and the tight bbox clipped c
    fig.subplots_adjust(left=0.13, right=0.975, bottom=0.09, top=0.885)
    fig.savefig(OUT_PNG, bbox_inches=fig.bbox_inches)   # full 180 mm canvas; the tight bbox clipped panel c
    plt.close(fig)


# ------------------------------------------------------------------------------------ numbers
def write_numbers(ref, lin, rng_net, fm, rows, reg):
    L = ["# cand_fig_composition — plotted values", "",
         "Generated by `make_cand_fig_composition.py`. Coefficient space throughout (33 Noll modes, "
         "j = 4..36, in nm); every cell pools all five folds, 10,000 validation frames. These are "
         "NOT the eroded-pupil map-space numbers of Table 2 / `flux_matched_pair_5fold_summary.json`.",
         "",
         f"Known norm (training-split mean coefficient norm, `{REF_FILE}` R_prior_nm): "
         f"{ref['R_prior_nm']:.4f} nm. The flux-matched-network runs were made with "
         "`skip_linear=True` (m = 3, 6, 9), so they rescale to the hard-coded 20.328 nm for every fold; "
         "the m = 4.5 and 10 runs (e049, e050) ran both phases and rescale to each fold's training-split norm.",
         "",
         "Sources: linear and R-network = `results/norm_diagnostic.json` "
         "(`linear@m`, `dl@m`); F-network = `results/norm_diagnostic_e044.json` (m = 3), "
         "`_e045.json` (m = 6), `_e046.json` (m = 9), `_e049.json` (m = 4.5, also its `linear@4.5`), "
         "`_e050.json` (m = 10), key `dl@m`."
         + (" **Recipe v2:** every linear cell (`linear@m`, m = 0, 3, 4.5, 6, 8, 9, 10) is taken instead from "
            f"`results/{LIN_V2_FILE}` (run_norm_diagnostic.py --v2 --skip-dl: the shared fits of linear_cache.py "
            "scored on the shared validation draw); the network cells are unchanged." if V2 else ""), "",
         "## Panel a — linear / F-network error ratio", "",
         "| m | photons/frame | linear err (nm) | network err (nm) | ratio as is | linear err rescaled | "
         "network err rescaled | ratio, both rescaled | rescaling gain, linear | rescaling gain, network |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for m in M_FM:
        r = rows[m]
        L.append(f"| {m:g} | {photons(m):.3g} | {r['lin_err']:.4f} | {r['net_err']:.4f} | "
                 f"{r['ratio_asis']:.4f} | {r['lin_err_rs']:.4f} | {r['net_err_rs']:.4f} | "
                 f"{r['ratio_rs']:.4f} | {100 * r['lin_gain_rs']:+.1f}% | "
                 f"{100 * r['net_gain_rs']:+.1f}% |")
    L += ["", "(rescaling gain = 1 - rescaled/as-is; positive = rescaling helps)", "",
          "## Panels b and c — direction error and norm ratio", "",
          "| m | estimator | source key | 1 - cos theta | cos theta | r/R | s* |",
          "|---|---|---|---|---|---|---|"]
    for m in M_REF:
        for name, d, key in [("F-linear", lin, f"{REF_FILE} linear@{m:g}"),
                             ("R-network", rng_net, f"{REF_FILE} dl@{m:g}")]:
            r = d[m]
            L.append(f"| {m:g} | {name} | {key} | {1 - r['cos_theta']:.5f} | "
                     f"{r['cos_theta']:.5f} | {r['norm_ratio']:.4f} | {r['s_star']:.4f} |")
        if m in fm:
            r = fm[m]
            L.append(f"| {m:g} | F-network | {FM_FILES[m]} dl@{m:g} | "
                     f"{1 - r['cos_theta']:.5f} | {r['cos_theta']:.5f} | "
                     f"{r['norm_ratio']:.4f} | {r['s_star']:.4f} |")
    L += ["", "## Derived ratio not drawn as a number on the figure", "",
          "| m | (1 - cos) linear / (1 - cos) F-network, full precision | "
          "same, from cos rounded to 4 dp |", "|---|---|---|"]
    for m in M_FM:
        L.append(f"| {m:g} | {rows[m]['ang_ratio']:.4f} | {rows[m]['ang_ratio_from_4dp']:.4f} |")
    L += ["", "## Regression check against Supplementary Note 7 (results/ms_05_supplementary.md)",
          "", "| quantity | m | published | from files | match at published precision | note |",
          "|---|---|---|---|---|---|"]
    for name, m, pub, got, nd, ok, note in reg:
        L.append(f"| {name} | {m:g} | {pub:.{nd}f} | {got:.5f} | {'v1 value (info)' if ok is None else ('yes' if ok else 'NO')} | {note} |")
    L += ["", "The (1 - cos theta) ratio column of Supplementary Note 7 was evidently computed from cos "
          "theta rounded to 4 dp: that reproduces 1.33 / 1.57 / 2.06 exactly, while full precision "
          "gives 1.35 / 1.56 / 2.06. At m = 3, 1 - cos theta is ~1e-3, so 4-dp rounding keeps only "
          "two significant figures. The figure draws the full-precision values and does not print "
          "the ratio.", "",
          "## Raw-input regression check (2026-10-22, not re-run by this script)", "",
          "`run_norm_diagnostic.py --levels {3|6|9} --folds 5 --skip-dl` was re-run from the raw frames "
          "(CPU, output to a scratch directory, one process per level; the script re-seeds its rng per "
          "(fold, level), so a single-level run is identical to the multi-level one). Every stored "
          "`linear@3`, `linear@6`, `linear@9` cell of `results/norm_diagnostic.json` (norm_ratio, "
          "cos_theta, err_nm, err_normmatched_nm, s_star, map_rmse_e1_nm; n = 10,000) was reproduced to "
          "|diff| < 3e-11, and R_prior = 20.328083840650 nm. Selected ridge alpha per fold: m = 3 "
          "0.001/1/3.16/0.001/0.001, m = 6 1/31.6/10/10/0.001, m = 9 100 in every fold. The "
          "network-side cells (e044-e046) need GPU inference and were not re-run."]
    OUT_MD.write_text("\n".join(L) + "\n")


def main():
    ref, lin, rng_net, fm = load()
    rows = derived(lin, fm)
    reg = regression(rows)
    for name, m, pub, got, nd, ok, note in reg:
        print(f"{name:24s} m={m:g}  published {pub:.{nd}f}  files {got:.5f}  "
              f"{'INFO' if ok is None else ('OK' if ok else 'MISMATCH')}  {note}")
    plot(lin, rng_net, fm, rows, ref["R_prior_nm"])
    write_numbers(ref, lin, rng_net, fm, rows, reg)
    print("wrote", OUT_PNG)
    print("wrote", OUT_MD)


if __name__ == "__main__":
    main()
