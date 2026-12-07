#!/usr/bin/env python
"""Held-out sets of the secondary dataset against cross-validation (record for the manuscript draft of 2026-11-30).

Reads only. Set 1 = g05 (results/kasi/independent_g05_v2, one test-noise draw; F-networks from
results/kasi/fm_cv_vs_independent_5fold.json). Set 2 = the third delivery's 144 crop (results/test3_2026-11-27/t3_144,
draw 0, and t3_144_draws/r1..r9). Cross-validated values per fold: F-linear = 'cv' of independent_g05_v2/linear_fold{k}.npz;
R-network = rmse_scaled_mean_e1 of e041's noise sweep (run with best.ckpt); F-networks = fm_cv_vs_independent_5fold.json;
R-linear = linear_cache recipe-v2 fit scored on the shared validation draw (FoldData.val_noisy), as Supplementary Table S13.

For every estimator and set: largest |difference| of the five-fold means and of single folds over the 20 magnitudes
m = 3–10 of the held-out scans, and the signed mean difference (held-out minus cross-validated, %). Set 2 is given on draw 0
(the protocol of set 1) and as the range over the ten draws. Also: set 2's Table S14 cells on draw 0, its per-fold
crossings of F-linear and R-network on draw 0, and the draw spreads.

Output: results/test3_2026-11-27/cv_agreement.{json,md}
"""
from __future__ import annotations
import sys as _sys
from pathlib import Path as _Path
_ROOT = _Path(__file__).resolve().parents[1]          # the repository root (README.md, "Layout")
_sys.path[:0] = [str(_ROOT / _d) for _d in ('linear', 'analysis', 'figures')] + [str(_ROOT)]   # code folders importable by name

import csv
import glob
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
T3 = HERE / "results" / "test3_2026-11-27"
G5 = HERE / "results" / "kasi" / "independent_g05_v2"
LEV = [3.0, 5.0, 5.5, 6.0] + [round(6.2 + 0.1 * i, 1) for i in range(13)] + [8.0, 9.0, 10.0]
DRAWS = [T3 / "t3_144"] + [T3 / "t3_144_draws" / f"r{r}" for r in range(1, 10)]


def t3(est, fold, L, d):
    z = np.load(d / f"{est}_f{fold}.npz")
    lv = [round(float(x), 1) for x in z["levels"]]
    return z["per_frame_rmse_nm"][lv.index(L)]


def cv_flinear():
    out = {}
    for k in range(5):
        z = np.load(G5 / f"linear_fold{k}.npz")
        for L, v in zip(z["levels"], z["cv"]):
            out.setdefault(round(float(L), 1), {})[k] = float(v)
    return out


def g05_test(kind):
    out = {}
    for k in range(5):
        z = np.load(G5 / f"{kind}_fold{k}.npz")
        for L, v in zip(z["levels"], z["test"]):
            out.setdefault(round(float(L), 1), {})[k] = float(v)
    return out


def cv_rnet():
    out = {}
    for k in range(5):
        rd = sorted(p for p in glob.glob(str(HERE / "results" / "runs" / f"e041-f0{k}-*")) if Path(p, "checkpoints", "best.ckpt").is_file())[-1]
        for r in csv.DictReader(open(Path(rd) / "noise_sweep" / "noise_sweep_summary_by_magnitude.csv")):
            if r["noise_level"]:
                out.setdefault(round(float(r["noise_level"]), 1), {})[k] = float(r["rmse_scaled_mean_e1"]) * 1e9
    return out


def cv_rlinear():
    import linear_cache as lc
    out = {}
    for k in range(5):
        fd = lc.FoldData("g00", k)
        fit = lc.load("g00", k, "R", "log1p")
        for L in LEV:
            out.setdefault(L, {})[k] = float(fd.score(fit, fd.val_noisy(L), "log1p").mean())
    return out


def agree(test, cv, levels):
    """max |five-fold mean diff| %, max |single-fold diff| %, signed mean diff % (average over levels)"""
    mm, ff, sg = [], [], []
    for L in levels:
        t = np.array([test[L][k] for k in range(5)]); c = np.array([cv[L][k] for k in range(5)])
        mm.append(100 * abs(t.mean() / c.mean() - 1)); ff.append(100 * np.max(np.abs(t / c - 1)))
        sg.append(100 * (t.mean() / c.mean() - 1))
    i = int(np.argmax(mm)); j = int(np.argmax(np.abs(sg)))
    return {"max_mean_pct": float(max(mm)), "at_m": levels[i], "max_fold_pct": float(max(ff)),
            "signed_mean_pct_avg_over_levels": float(np.mean(sg)), "largest_signed_pct": float(sg[j]), "largest_signed_at_m": levels[j]}


def crossing(xs, a, b):
    d = np.asarray(a) - np.asarray(b)
    for i in range(1, len(xs)):
        if d[i - 1] < 0 <= d[i]:
            return float(xs[i - 1] + (xs[i] - xs[i - 1]) * (-d[i - 1]) / (d[i] - d[i - 1]))
    return None


def main():
    rec = {}
    cvF, cvR, cvRL = cv_flinear(), cv_rnet(), cv_rlinear()
    lev = [L for L in LEV if L in cvF and L in cvR]
    fm = json.loads((HERE / "results" / "kasi" / "fm_cv_vs_independent_5fold.json").read_text())
    cvFN = {m: {x["fold"]: x["cv_nm"] for x in fm[e]["per_fold"]} for e, m in (("e047", 3.0), ("e048", 6.0))}
    s1FN = {m: {x["fold"]: x["independent_nm"] for x in fm[e]["per_fold"]} for e, m in (("e047", 3.0), ("e048", 6.0))}
    # set 1
    s1F, s1R = g05_test("linear"), g05_test("dl")
    rec["set1"] = {"F-linear": agree(s1F, cvF, lev), "R-network": agree(s1R, cvR, lev),
                   "F-network": agree(s1FN, cvFN, [3.0, 6.0])}
    # set 2, per draw
    per_draw = []
    for d in DRAWS:
        tF = {L: {k: t3("F-linear", k, L, d).mean() for k in range(5)} for L in lev}
        tR = {L: {k: t3("R-network", k, L, d).mean() for k in range(5)} for L in lev}
        tRL = {L: {k: t3("R-linear", k, L, d).mean() for k in range(5)} for L in LEV}
        tFN = {m: {k: t3(f"F-network_m{m:g}", k, m, d).mean() for k in range(5)} for m in (3.0, 6.0)}
        per_draw.append({"F-linear": agree(tF, cvF, lev), "R-network": agree(tR, cvR, lev),
                         "R-linear": agree(tRL, cvRL, LEV), "F-network": agree(tFN, cvFN, [3.0, 6.0])})
    rec["set2_draw0"] = per_draw[0]
    rec["set2_range_over_draws"] = {e: {q: [float(min(p[e][q] for p in per_draw)), float(max(p[e][q] for p in per_draw))]
                                        for q in ("max_mean_pct", "max_fold_pct", "signed_mean_pct_avg_over_levels")}
                                    for e in per_draw[0]}
    # set 2 draw 0: Table S14 cells, per-fold crossings
    d0 = DRAWS[0]
    cells = {}
    for m, e in ((3.0, "F-network_m3"), (6.0, "F-network_m6")):
        fl = [t3("F-linear", k, m, d0) for k in range(5)]; fn = [t3(e, k, m, d0) for k in range(5)]
        rn = [t3("R-network", k, m, d0) for k in range(5)]; rl = [t3("R-linear", k, m, d0) for k in range(5)]
        ratio = [fl[k].mean() / fn[k].mean() for k in range(5)]
        ratio_draws = [np.mean([t3("F-linear", k, m, d).mean() / t3(e, k, m, d).mean() for k in range(5)]) for d in DRAWS]
        cells[f"{m:g}"] = {
            "F-linear": [float(np.mean([x.mean() for x in fl])), float(np.std([x.mean() for x in fl], ddof=1))],
            "R-linear": [float(np.mean([x.mean() for x in rl])), float(np.std([x.mean() for x in rl], ddof=1))],
            "R-network": [float(np.mean([x.mean() for x in rn])), float(np.std([x.mean() for x in rn], ddof=1))],
            "F-network": [float(np.mean([x.mean() for x in fn])), float(np.std([x.mean() for x in fn], ddof=1))],
            "ratio": [float(np.mean(ratio)), float(np.std(ratio, ddof=1))], "ratio_per_fold": [float(x) for x in ratio],
            "ratio_sd_over_draws": float(np.std(ratio_draws, ddof=1)),
            "frames_Fnet_better": float(np.mean([np.mean(fn[k] < fl[k]) for k in range(5)])),
            "range_ratio": float(np.mean([rl[k].mean() / rn[k].mean() for k in range(5)]))}
    rec["set2_draw0_S14"] = cells
    xs = LEV
    fold_cross = [crossing(xs, [t3("F-linear", k, L, d0).mean() for L in xs], [t3("R-network", k, L, d0).mean() for L in xs]) for k in range(5)]
    mean_cross = crossing(xs, [np.mean([t3("F-linear", k, L, d0).mean() for k in range(5)]) for L in xs],
                          [np.mean([t3("R-network", k, L, d0).mean() for k in range(5)]) for L in xs])
    draw_cross = [crossing(xs, [np.mean([t3("F-linear", k, L, d).mean() for k in range(5)]) for L in xs],
                           [np.mean([t3("R-network", k, L, d).mean() for k in range(5)]) for L in xs]) for d in DRAWS]
    fc = [c for c in fold_cross if c is not None]
    rec["set2_draw0_crossing"] = {"five_fold_mean_curves": mean_cross, "per_fold": fold_cross,
                                  "per_fold_sd": float(np.std(fc, ddof=1)), "standard_error": float(np.std(fc, ddof=1) / np.sqrt(len(fc))),
                                  "over_draws_mean": float(np.mean(draw_cross)), "over_draws_sd": float(np.std(draw_cross, ddof=1)),
                                  "over_draws_range": [float(min(draw_cross)), float(max(draw_cross))]}
    (T3 / "cv_agreement.json").write_text(json.dumps(rec, indent=1))
    L = ["# Held-out sets of the secondary dataset against cross-validation", "",
         "`summarise_test3_cv.py`. Percent differences of the held-out errors from the cross-validated ones over the 20 "
         "magnitudes m = 3–10 (F-networks: m = 3 and 6). Set 1 = g05 (one noise draw); set 2 = third delivery, draw 0 "
         "(same protocol) and the range over its ten draws.", "",
         "| estimator | set 1: max mean / max fold / signed mean | set 2 draw 0 | set 2, ten draws (range of max mean; max fold; signed) |",
         "|---|---|---|---|"]
    for e in ("F-linear", "R-network", "F-network", "R-linear"):
        a = rec["set1"].get(e); b = rec["set2_draw0"][e]; rg = rec["set2_range_over_draws"][e]
        fa = f"{a['max_mean_pct']:.2f}% / {a['max_fold_pct']:.2f}% / {a['signed_mean_pct_avg_over_levels']:+.2f}%" if a else "not scored"
        L.append(f"| {e} | {fa} | {b['max_mean_pct']:.2f}% / {b['max_fold_pct']:.2f}% / {b['signed_mean_pct_avg_over_levels']:+.2f}% "
                 f"(largest {b['largest_signed_pct']:+.2f}% at m = {b['largest_signed_at_m']:g}) | "
                 f"{rg['max_mean_pct'][0]:.2f}–{rg['max_mean_pct'][1]:.2f}%; {rg['max_fold_pct'][0]:.2f}–{rg['max_fold_pct'][1]:.2f}%; "
                 f"{rg['signed_mean_pct_avg_over_levels'][0]:+.2f} to {rg['signed_mean_pct_avg_over_levels'][1]:+.2f}% |")
    L += ["", "Set 1 largest signed differences: " + "; ".join(
        f"{e} {rec['set1'][e]['largest_signed_pct']:+.2f}% at m = {rec['set1'][e]['largest_signed_at_m']:g}" for e in rec["set1"]), "",
          "## Set 2, draw 0: Table S14 cells", "", "```", json.dumps(cells, indent=1), "```", "",
          "## Set 2, draw 0: crossing of F-linear and R-network", "", "```", json.dumps(rec["set2_draw0_crossing"], indent=1), "```"]
    (T3 / "cv_agreement.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
