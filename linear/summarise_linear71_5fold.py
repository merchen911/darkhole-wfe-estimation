#!/usr/bin/env python
"""F-linear on the 71-magnitude grid: fold 0 (as published) against the five-fold mean (run of 2026-11-30/12-01).

The fits of folds 1-4 were made by linear_cache.py on GPUs 2 and 3 (lock files keep
parallel workers from fitting the same fold and magnitude); fold 0 is the cached fit used since v105.

Reads (nothing is written into them):
  results/crossover_sqrt_full_v2.csv, results/kasi/crossover_g00_full_v2.csv            fold 0 (published)
  results/crossover_sqrt_full_v2_5fold{,_linear}.csv, results/kasi/crossover_g00_full_v2_5fold{,_linear}.csv
      the same scan with --folds 5 (run_crossover_scan.py --v2), per-fold columns fold0..fold4
  results/linear_v2_fits/{primary,g00}/F_sqrt_photon_f*_m*.npz                          fit metadata (device, seconds)
Writes: results/linear71_5fold_summary.{md,json}

The manuscript is not changed. The summary lists what would change if the 71-magnitude curves became five-fold means.
"""
from __future__ import annotations
import sys as _sys
from pathlib import Path as _Path
_ROOT = _Path(__file__).resolve().parents[1]          # the repository root (README.md, "Layout")
_sys.path[:0] = [str(_ROOT / _d) for _d in ('linear', 'analysis', 'figures')] + [str(_ROOT)]   # code folders importable by name

import argparse
import csv
import json
import re
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
R = HERE / "results"
SETS = {"primary": dict(old=R / "crossover_sqrt_full_v2.csv", new=R / "crossover_sqrt_full_v2_5fold.csv", dl="dl_e021_nm",
                        published=dict(crossing=6.44, peak_m=9.3, peak_ratio=1.40, exps=(-0.36, -0.42, -0.30), growth=10.2)),
        "g00": dict(old=R / "kasi" / "crossover_g00_full_v2.csv", new=R / "kasi" / "crossover_g00_full_v2_5fold.csv",
                    dl="dl_e041_nm", published=dict(crossing=6.75, exps=(-0.46, -0.47, -0.43), growth=12.0))}
NAMES = {"primary": "primary dataset", "g00": "secondary dataset"}


def read(p):
    return list(csv.DictReader(open(p)))


def crossing(m, lin, dl):
    """Magnitude where the linearly interpolated ratio lin/dl passes one (Methods), first upward pass."""
    r = np.asarray(lin) / np.asarray(dl)
    for i in range(1, len(m)):
        if r[i - 1] < 1 <= r[i]:
            return float(m[i - 1] + (m[i] - m[i - 1]) * (1 - r[i - 1]) / (r[i] - r[i - 1]))
    return None


def exponent(N, y, sel):
    """Power p of N in RMSE ∝ N^p from a least-squares line of log10 RMSE against log10 N."""
    return float(np.polyfit(np.log10(N[sel]), np.log10(y[sel]), 1)[0])


def fit_meta(ds):
    d = R / "linear_v2_fits" / ds
    rows = {}
    for f in d.glob("F_sqrt_photon_f*_m*.npz"):
        m = re.match(r"F_sqrt_photon_f(\d)_m([\d.]+)\.npz", f.name)
        z = np.load(f, allow_pickle=True)
        meta = {}
        for k in ("meta", "info"):
            if k in z.files:
                meta = z[k].item() if z[k].dtype == object else json.loads(str(z[k]))
        rows[(int(m.group(1)), round(float(m.group(2)), 2))] = meta
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", action="store_true", help="dry run on the fold-0 files only (checks the script)")
    a = ap.parse_args()
    rec, L = {}, ["# F-linear on the 71-magnitude grid: fold 0 against the five-fold mean", "",
                  "`summarise_linear71_5fold.py`. Folds 1–4 fitted on GPUs 2 and 3 with `linear_cache.py` (recipe v2, √I), "
                  "2026-11-30/12-01; fold 0 is the fit used in the manuscript since v105. R-network is the five-fold mean "
                  "in both columns. The manuscript is not changed.", ""]
    for ds, s in SETS.items():
        old = read(s["old"])
        newp = s["old"] if a.test else s["new"]
        new = read(newp)
        lin_csv = newp.with_name(newp.stem + "_linear.csv")
        per = read(lin_csv)
        m = np.array([float(r["level"]) for r in new]); N = np.array([float(r["photons_per_frame"]) for r in new])
        dl = np.array([float(r[s["dl"]]) for r in new])
        f0 = np.array([float(r["linear_matched_nm"]) for r in old])
        mean = np.array([float(r["linear_matched_nm"]) for r in new])
        folds = [c for c in per[0] if re.fullmatch(r"fold\d", c)]
        P = np.array([[float(r[c]) for c in folds] for r in per])          # levels x folds
        sd = P.std(1, ddof=1) if P.shape[1] > 1 else np.zeros(len(m))
        assert np.allclose([float(r["level"]) for r in old], m), "grids differ"
        rel = (mean - f0) / f0 * 100
        sel = {"m >= 7": m >= 7 - 1e-9, "m = 7-8.5": (m >= 7 - 1e-9) & (m <= 8.5 + 1e-9), "m = 8.5-10": m >= 8.5 - 1e-9}
        res = {"n_levels": len(m), "folds": folds,
               "crossing_fold0": crossing(m, f0, dl), "crossing_mean": crossing(m, mean, dl),
               "crossings_fold_by_fold": [crossing(m, P[:, j], dl) for j in range(P.shape[1])],
               "max_abs_rel_diff_pct": float(np.abs(rel).max()), "at_m": float(m[np.abs(rel).argmax()]),
               "mean_rel_diff_pct": float(rel.mean()),
               "fold_sd_rel_pct_range": [float((sd / mean * 100).min()), float((sd / mean * 100).max())],
               "exponents_fold0": {k: exponent(N, f0, v) for k, v in sel.items()},
               "exponents_mean": {k: exponent(N, mean, v) for k, v in sel.items()},
               "growth_fold0": float(f0[-1] / f0[0]), "growth_mean": float(mean[-1] / mean[0]),
               "peak_lead_fold0": [float(m[(f0 / dl).argmax()]), float((f0 / dl).max())],
               "peak_lead_mean": [float(m[(mean / dl).argmax()]), float((mean / dl).max())],
               "published": s["published"]}
        meta = fit_meta(ds)
        grid = [round(x, 2) for x in m]
        res["fits"] = {f"fold{f}": sum((f, g) in meta for g in grid) for f in range(5)}
        new_meta = [meta[(f, g)] for f in range(1, 5) for g in grid if (f, g) in meta]
        res["devices"] = sorted({str(x.get("device")) for x in new_meta})
        res["fit_hours_folds1_4"] = round(sum(float(x.get("seconds") or 0) for x in new_meta) / 3600, 1)
        rec[ds] = res
        fmt = lambda x: "—" if x is None else f"{x:.2f}"  # noqa: E731
        L += [f"## {NAMES[ds]}", "",
              f"- Fits on the grid: {res['fits']} (of {len(m)} each); devices of folds 1–4: {', '.join(res['devices'])}; "
              f"fit time of folds 1–4 summed over processes: {res['fit_hours_folds1_4']} h.",
              f"- Crossing of the mixed ratio on this grid: fold 0 {fmt(res['crossing_fold0'])} → five-fold mean "
              f"{fmt(res['crossing_mean'])} (published {s['published']['crossing']}); each fold's F-linear against the five-fold mean R-network "
              f"{', '.join(fmt(x) for x in res['crossings_fold_by_fold'])}.",
              f"- Five-fold mean against fold 0: {res['mean_rel_diff_pct']:+.2f}% on average, at most "
              f"{res['max_abs_rel_diff_pct']:.2f}% (m = {res['at_m']:.1f}); fold s.d. {res['fold_sd_rel_pct_range'][0]:.2f}–"
              f"{res['fold_sd_rel_pct_range'][1]:.2f}% of the mean.",
              "- Exponent of N (F-linear; Supplementary Table S12 gives fold 0): " + "; ".join(
                  f"{k}: {res['exponents_fold0'][k]:.3f} → {res['exponents_mean'][k]:.3f}" for k in sel)
              + f" (published {s['published']['exps']}).",
              f"- Growth, error at m = 10 / m = 3: {res['growth_fold0']:.2f} → {res['growth_mean']:.2f} "
              f"(published {s['published']['growth']}).",
              f"- Largest F-linear / R-network ratio: fold 0 {res['peak_lead_fold0'][1]:.3f} at m = {res['peak_lead_fold0'][0]:.1f}"
              f" → five-fold mean {res['peak_lead_mean'][1]:.3f} at m = {res['peak_lead_mean'][0]:.1f}"
              + (f" (published {s['published']['peak_ratio']} near m = {s['published']['peak_m']})" if "peak_m" in s["published"] else "")
              + ".", "",
              "| m | photons/frame | fold 0 | five-fold mean | fold s.d. | difference | R-network | ratio (mean) |",
              "|---|---|---|---|---|---|---|---|"]
        for i in range(len(m)):
            if abs(m[i] * 2 - round(m[i] * 2)) < 1e-6:           # every 0.5 magnitude in the table; all 71 in the json
                L.append(f"| {m[i]:.1f} | {N[i]:.2g} | {f0[i]:.4f} | {mean[i]:.4f} | {sd[i]:.4f} | {rel[i]:+.2f}% | "
                         f"{dl[i]:.4f} | {mean[i] / dl[i]:.3f} |")
        res["table"] = [dict(m=float(m[i]), fold0=float(f0[i]), mean=float(mean[i]), sd=float(sd[i]), dl=float(dl[i]),
                             per_fold=[float(x) for x in P[i]]) for i in range(len(m))]
        L.append("")
    L += ["## Where the manuscript uses the fold-0 curve (to be decided; nothing changed)", "",
          "- Methods, crossing grids: \"71 magnitudes … with the linear reconstructor fitted in fold 0\".",
          "- Figure 2a amber line and the ink line of Figure 2b; Figure 4a solid and dashed lines; Supplementary Fig. S7.",
          "- Supplementary Note \"Uncertainty of the ratios\": crossing 6.44 of the 71-level scan; \"largest near m = 9.3, "
          "where F-linear's error is 1.40 times that of R-network\"; Supplementary Table S5 where it uses the fold-0 F-linear.",
          "- Supplementary Table S12 and Fig. S7: F-linear exponents, errors at m = 3 and 10, growth (both datasets).", ""]
    out = R / ("linear71_5fold_summary_TEST" if a.test else "linear71_5fold_summary")
    out.with_suffix(".json").write_text(json.dumps(rec, indent=1))
    out.with_suffix(".md").write_text("\n".join(L) + "\n")
    print("\n".join(L[:40]))


if __name__ == "__main__":
    main()
