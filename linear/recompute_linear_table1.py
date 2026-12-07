#!/usr/bin/env python
"""Table 1 and Supplementary Table S2 with the linear reconstructor of recipe v2 (`linear_recipe.py`).

The fits come from the shared cache (`linear_cache.py`; fitted there if missing): F-linear at each magnitude,
R-linear once per fold across m = 3-10. Each is scored on the validation frames and the single validation
noise draw per fold and magnitude of the paired evaluation (`verify_flux_matched_pair.py`: seed
20261019 + 10 m), which is also the draw every other v2 script uses. The networks are not rerun: their
per-frame errors on exactly those noisy frames are read from results/flux_matched_pair_5fold.json.

CPU only:
    python -B linear/recompute_linear_table1.py --compute     -> results/table1_v2_scores.json
    python -B linear/recompute_linear_table1.py --merge       -> results/flux_matched_pair_5fold_v2{,_summary}.json, .md
"""
from __future__ import annotations
import sys as _sys
from pathlib import Path as _Path
_ROOT = _Path(__file__).resolve().parents[1]          # the repository root (README.md, "Layout")
_sys.path[:0] = [str(_ROOT / _d) for _d in ('linear', 'analysis', 'figures')] + [str(_ROOT)]   # code folders importable by name

import argparse
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
R = HERE / "results"
from run_baselines import log  # noqa: E402
import linear_cache as lc  # noqa: E402

LEVELS = (3.0, 4.5, 6.0, 9.0, 10.0)
SCORES = R / "table1_v2_scores.json"


def compute(folds):
    res = json.loads(SCORES.read_text()) if SCORES.exists() else {}
    for fold in folds:
        fd = lc.FoldData("primary", fold)
        rfit = lc.fit(fd, "R", "log1p")
        for L in LEVELS:
            f = lc.fit(fd, "F", "sqrt", L)
            nv = fd.val_noisy(L)
            r = fd.score(f, nv, "sqrt")
            rr = fd.score(rfit, nv, "log1p")
            res[f"F:{fold}:{L}"] = {"rmse_nm": float(r.mean()), "k": f["k"], "alpha": f["alpha"], "per_sample": r.tolist()}
            res[f"R:{fold}:{L}"] = {"rmse_nm": float(rr.mean()), "k": rfit["k"], "alpha": rfit["alpha"], "per_sample": rr.tolist()}
            log(f"fold {fold} m={L}: F-linear v2 {r.mean():.4f} nm (k={f['k']}, alpha={f['alpha']:g}); "
                f"R-linear v2 {rr.mean():.4f} nm (k={rfit['k']}, alpha={rfit['alpha']:g})")
        SCORES.write_text(json.dumps(res))
        del fd


def merge():
    parts = json.loads(SCORES.read_text())
    old = json.loads((R / "flux_matched_pair_5fold.json").read_text())
    old_s = json.loads((R / "flux_matched_pair_5fold_summary.json").read_text())
    new, summ = {}, {}
    folds = sorted({int(k.split(":")[1]) for k in parts if k.startswith("F:")})
    rms = lambda x: float(np.sqrt(np.mean(np.square(x))))  # noqa: E731
    for L in LEVELS:
        lin, fm, e21, rl, d_all, ps_lin, ps_fm, ps_e21 = [], [], [], [], [], [], [], []
        fmk = None
        for f in folds:
            o = old[f"{f}:{L}"]
            fmk = [k for k in o if k.endswith("_nm") and k.startswith("e0") and k != "e021_nm"][0][:-3]
            p = parts[f"F:{f}:{L}"]; q = parts[f"R:{f}:{L}"]
            a_lin = np.array(p["per_sample"]); a_fm = np.array(o["per_sample"][fmk]); a_e21 = np.array(o["per_sample"]["e021"])
            assert abs(a_fm.mean() - o[f"{fmk}_nm"]) < 1e-9 and abs(a_e21.mean() - o["e021_nm"]) < 1e-9
            d = a_lin - a_fm
            row = {"photons": o["photons"], "linear_nm": p["rmse_nm"], "linear_k": p["k"], "linear_alpha": p["alpha"],
                   "r_linear_nm": q["rmse_nm"], "e021_nm": o["e021_nm"], f"{fmk}_nm": o[f"{fmk}_nm"],
                   "linear_over_e021": p["rmse_nm"] / o["e021_nm"], f"linear_over_{fmk}": p["rmse_nm"] / o[f"{fmk}_nm"],
                   f"paired_diff_linear_minus_{fmk}_nm": float(d.mean()), "paired_diff_se_nm": float(d.std(ddof=1) / np.sqrt(len(d))),
                   f"frac_samples_{fmk}_better": float((d > 0).mean()),
                   "per_sample": {"linear": p["per_sample"], "r_linear": q["per_sample"], "e021": o["per_sample"]["e021"],
                                  fmk: o["per_sample"][fmk]}}
            new[f"{f}:{L}"] = row
            lin.append(p["rmse_nm"]); fm.append(o[f"{fmk}_nm"]); e21.append(o["e021_nm"]); rl.append(q["rmse_nm"])
            d_all.append(d); ps_lin.append(a_lin); ps_fm.append(a_fm); ps_e21.append(a_e21)
        lin, fm, e21, rl = map(np.array, (lin, fm, e21, rl)); d = np.concatenate(d_all)
        PL, PF, PE = (np.concatenate(x) for x in (ps_lin, ps_fm, ps_e21))
        summ[str(L)] = {"photons": old_s[str(L)]["photons"], "fm": fmk,
                        "linear": [float(lin.mean()), float(lin.std(ddof=1))],
                        "e021": [float(e21.mean()), float(e21.std(ddof=1))],
                        "flux_matched": [float(fm.mean()), float(fm.std(ddof=1))],
                        "r_linear": [float(rl.mean()), float(rl.std(ddof=1))],
                        "paired": [float(d.mean()), float(d.std(ddof=1) / np.sqrt(len(d)))],
                        "frac_fm_better": float((d > 0).mean()),
                        "per_fold_lin_over_fm": (lin / fm).tolist(),
                        "ratio_of_means": float(lin.mean() / fm.mean()),
                        "pooled_rms_ratio_vs_fm": rms(PL) / rms(PF),
                        "pooled_rms_ratio_vs_best_net": rms(PL) / min(rms(PF), rms(PE)),
                        "best_net_by_rms": fmk if rms(PF) <= rms(PE) else "e021",
                        "mixed_ratio_e021_over_flinear": float(e21.mean() / lin.mean()),
                        "range_ratio_rlinear_over_e021": float(rl.mean() / e21.mean()),
                        "k_per_fold": [parts[f"F:{f}:{L}"]["k"] for f in folds],
                        "alpha_per_fold": [parts[f"F:{f}:{L}"]["alpha"] for f in folds],
                        "r_linear_k_per_fold": [parts[f"R:{f}:{L}"]["k"] for f in folds],
                        "r_linear_alpha_per_fold": [parts[f"R:{f}:{L}"]["alpha"] for f in folds]}
    (R / "flux_matched_pair_5fold_v2.json").write_text(json.dumps(new))
    (R / "flux_matched_pair_5fold_v2_summary.json").write_text(json.dumps(summ, indent=1))
    pm = lambda v: f"{v[0]:.3f} ± {v[1]:.3f}"  # noqa: E731
    lines = ["# Table 1 with the linear reconstructor of recipe v2", "",
             "Same validation frames and validation noise draw as the stored network errors. Five-fold mean ± fold "
             "s.d. (nm). R-linear is scored on the same frames as the others. `recompute_linear_table1.py`.", "",
             "| m | R-linear | F-linear | R-network | F-network | F-linear / F-network | per-fold ratios | "
             "F-network better | paired Δ (nm) | pooled RMS ratio (vs better network) | k per fold | α per fold |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for L in LEVELS:
        s = summ[str(L)]
        lines.append(f"| {L:g} | {pm(s['r_linear'])} | {pm(s['linear'])} | {pm(s['e021'])} | {pm(s['flux_matched'])} | "
                     f"{s['ratio_of_means']:.3f} | {', '.join(f'{x:.2f}' for x in s['per_fold_lin_over_fm'])} | "
                     f"{s['frac_fm_better']:.1%} | {s['paired'][0]:+.3f} ± {s['paired'][1]:.3f} | "
                     f"{s['pooled_rms_ratio_vs_best_net']:.2f} ({s['best_net_by_rms']}) | "
                     f"{', '.join(str(k) for k in s['k_per_fold'])} | {', '.join(f'{a:g}' for a in s['alpha_per_fold'])} |")
    lines += ["", "R-linear k, α per fold: " + ", ".join(f"{k}/{a:g}" for k, a in zip(summ['3.0']['r_linear_k_per_fold'],
                                                                                    summ['3.0']['r_linear_alpha_per_fold'])),
              "", "| m | R-network / F-linear (mixed) | R-linear / R-network (range) |", "|---|---|---|"]
    for L in LEVELS:
        s = summ[str(L)]
        lines.append(f"| {L:g} | {s['mixed_ratio_e021_over_flinear']:.3f} | {s['range_ratio_rlinear_over_e021']:.3f} |")
    (R / "flux_matched_pair_5fold_v2.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", default="0,1,2,3,4")
    ap.add_argument("--compute", action="store_true")
    ap.add_argument("--merge", action="store_true")
    a = ap.parse_args()
    if a.compute:
        compute([int(f) for f in a.folds.split(",")])
    if a.merge:
        merge()
