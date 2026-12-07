#!/usr/bin/env python
"""Noise-draw statistics of the reported ratios on the second independent set (record for draft v3, 2026-11-30).

Reads only: results/test3_2026-11-27/t3_144 (draw 0) and t3_144_draws/r1..r9; data_kasi/g00/coeffs_kasi_opd_m.npy.
For the three ratios the paper reports (range = R-linear / R-network, mixed = F-linear / R-network, matched =
F-linear / F-network; each the mean over folds of the per-fold ratio) at every magnitude: s.d. over the ten draws, fold
s.d. within draw 0 and averaged over draws, and |draw 0 − ten-draw mean|. For each estimator's error: s.d. over draws
against fold s.d. Also the largest |cos| between 2,000 g00 directions held out at random (seed 0) and the other 8,000,
the reference for the cosine checks of the independent sets.

Output: results/test3_2026-11-27/noise_ratio_stats.{json,md}
"""
from __future__ import annotations
import sys as _sys
from pathlib import Path as _Path
_ROOT = _Path(__file__).resolve().parents[1]          # the repository root (README.md, "Layout")
_sys.path[:0] = [str(_ROOT / _d) for _d in ('linear', 'analysis', 'figures')] + [str(_ROOT)]   # code folders importable by name

import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
T3 = HERE / "results" / "test3_2026-11-27"
DRAWS = [T3 / "t3_144"] + [T3 / "t3_144_draws" / f"r{r}" for r in range(1, 10)]
LEV = [3.0, 5.0, 5.5, 6.0] + [round(6.2 + 0.1 * i, 1) for i in range(13)] + [8.0, 9.0, 10.0]


def fold_means(est, L, d):
    out = []
    for k in range(5):
        z = np.load(d / f"{est}_f{k}.npz")
        lv = [round(float(x), 1) for x in z["levels"]]
        out.append(z["per_frame_rmse_nm"][lv.index(L)].mean())
    return np.array(out)


def main():
    rec = {"ratios": {}, "errors": {}}
    pairs = {"range": ("R-linear", "R-network"), "mixed": ("F-linear", "R-network")}
    for L in LEV:
        ps = dict(pairs)
        if L in (3.0, 6.0):
            ps["matched"] = ("F-linear", f"F-network_m{L:g}")
        for name, (a, b) in ps.items():
            per = np.array([fold_means(a, L, d) / fold_means(b, L, d) for d in DRAWS])      # draws x folds
            m = per.mean(1)
            rec["ratios"].setdefault(name, {})[f"{L:g}"] = {
                "draw0": float(m[0]), "mean": float(m.mean()), "sd_draws": float(m.std(ddof=1)),
                "sd_folds_draw0": float(per[0].std(ddof=1)), "sd_folds_avg": float(per.std(1, ddof=1).mean()),
                "abs_draw0_minus_mean": float(abs(m[0] - m.mean()))}
        for est in ("F-linear", "R-linear", "R-network") + ((f"F-network_m{L:g}",) if L in (3.0, 6.0) else ()):
            fm = np.array([fold_means(est, L, d) for d in DRAWS])
            rec["errors"].setdefault(est, {})[f"{L:g}"] = {"sd_draws": float(fm.mean(1).std(ddof=1)),
                                                           "sd_folds_avg": float(fm.std(1, ddof=1).mean()),
                                                           "sd_folds_draw0": float(fm[0].std(ddof=1))}
    summ = {}
    for name, d in rec["ratios"].items():
        summ[name] = {"max_sd_draws": max(v["sd_draws"] for v in d.values()),
                      "min_sd_folds_avg": min(v["sd_folds_avg"] for v in d.values()),
                      "draws_below_folds_everywhere": all(v["sd_draws"] < v["sd_folds_avg"] for v in d.values()),
                      "max_abs_draw0_minus_mean": max(v["abs_draw0_minus_mean"] for v in d.values()),
                      "at_m": max(d, key=lambda k: d[k]["abs_draw0_minus_mean"])}
    for est, d in rec["errors"].items():
        summ[f"{est}_draw_sd_exceeds_fold_sd_at"] = sum(v["sd_draws"] > v["sd_folds_avg"] for v in d.values())
        summ[f"{est}_levels"] = len(d)
    c = np.load(HERE / "data_kasi" / "g00" / "coeffs_kasi_opd_m.npy")
    u = c / np.linalg.norm(c, axis=1, keepdims=True)
    idx = np.random.default_rng(0).permutation(len(u))
    summ["random_split_max_abs_cos_2000_vs_8000"] = float(np.abs(u[idx[:2000]] @ u[idx[2000:]].T).max())
    rec["summary"] = summ
    (T3 / "noise_ratio_stats.json").write_text(json.dumps(rec, indent=1))
    L = ["# Noise draws on the second independent set: the reported ratios", "", "`summarise_test3_noise.py`.", "",
         "| ratio | max s.d. over draws | min fold s.d. (avg over draws) | draws < folds at every m | max abs(draw 0 − mean) (at m) |",
         "|---|---|---|---|---|"]
    for n in ("range", "mixed", "matched"):
        s = summ[n]
        L.append(f"| {n} | {s['max_sd_draws']:.4f} | {s['min_sd_folds_avg']:.4f} | {s['draws_below_folds_everywhere']} | "
                 f"{s['max_abs_draw0_minus_mean']:.4f} ({s['at_m']}) |")
    L += [""] + [f"- {k}: {v}" for k, v in summ.items() if k not in ("range", "mixed", "matched")]
    (T3 / "noise_ratio_stats.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
