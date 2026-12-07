#!/usr/bin/env python
"""Noise-free linear reconstructors for the Supplementary noise-free table, recipe v2 (`linear_cache.py`).

Replaces the scratch script verify-noisefree/v2_nf_features.py (linear on I and on √(I/ΣI)) and the level-0 rows
of run_linear_matched_fit.py. Primary dataset, five folds, F-linear fitted at magnitude 0 (no noise, K = 1),
scored on the clean validation frames. Feature maps:
    sqrt    √I/10                      (make_features "sqrt")
    log1p   log(1 + I)/10              (make_features "log1p")
    raw     I/ΣI · 10³                 (make_features "raw": each frame divided by its own total)
    rawI    I/N0 · 10³                 (N0 = mean frame total of the dataset; no per-frame division)
    sqrtn   √(I/ΣI · N0)/10            (square root of the per-frame-normalised frame)
and R-linear (the cached fit across m = 3-10) applied to the clean frames.
Also: the zero predictor's error (all coefficients zero), for the variance explained, 1 − (error/zero)².

    python -B linear/run_linear_v2_noisefree.py [--device cuda:0]   -> results/noisefree_v2.{json,md}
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
from run_baselines import log, masked_rmse  # noqa: E402
import linear_cache as lc  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default=None)
    ap.add_argument("--folds", default="0,1,2,3,4")
    a = ap.parse_args()
    import yaml
    cfg = yaml.safe_load((HERE / "base.yaml").read_text())
    cam = np.load(Path(cfg["data_dir"]) / cfg["cam_file"], mmap_mode="r")
    tot = np.concatenate([np.asarray(cam[s:s + 2000], np.float64).reshape(min(2000, len(cam) - s), -1).sum(1)
                          for s in range(0, len(cam), 2000)])
    N0 = float(tot.mean())

    def f_rawI(x):
        return (x.reshape(len(x), -1).astype(np.float64) / N0 * 1e3).astype(np.float32)

    def f_sqrtn(x):
        y = x.reshape(len(x), -1).astype(np.float64)
        return (np.sqrt(np.maximum(y / y.sum(1, keepdims=True) * N0, 0.0)) / 10.0).astype(np.float32)

    FE = {"sqrt": None, "log1p": None, "raw": None, "rawI": f_rawI, "sqrtn": f_sqrtn}
    res = {k: [] for k in list(FE) + ["R-linear", "zero"]}
    meta = {k: [] for k in FE}
    for fold in [int(f) for f in a.folds.split(",")]:
        fd = lc.FoldData("primary", fold)
        clean = fd.val_noisy(0.0)
        zero = masked_rmse(np.zeros_like(fd.y_va), fd.y_va, fd.mask_e1) * fd.to_nm
        res["zero"].append(float(zero.mean()))
        for name, ff in FE.items():
            fit = lc.fit(fd, "F", name, 0.0, feats_fn=ff, device=a.device)
            r = masked_rmse(fd.basis.expand(lc.coeffs(fit, clean, name, feats_fn=ff)), fd.y_va, fd.mask_e1) * fd.to_nm
            res[name].append(float(r.mean())); meta[name].append({"k": fit["k"], "alpha": fit["alpha"]})
            log(f"fold {fold} {name}: {r.mean():.4f} nm (k={fit['k']}, alpha={fit['alpha']:g})")
        rfit = lc.fit(fd, "R", "log1p", device=a.device)
        res["R-linear"].append(float(fd.score(rfit, clean, "log1p").mean()))
        log(f"fold {fold} R-linear on clean frames: {res['R-linear'][-1]:.4f} nm; zero predictor {zero.mean():.4f} nm")
        del fd
    zero_mean = float(np.mean(res["zero"]))
    summ = {k: {"mean": float(np.mean(v)), "sd": float(np.std(v, ddof=1)) if len(v) > 1 else 0.0, "per_fold": v,
                "variance_explained": 1 - (float(np.mean(v)) / zero_mean) ** 2}
            for k, v in res.items()}
    for k in FE:
        summ[k]["fits"] = meta[k]
    (R / "noisefree_v2.json").write_text(json.dumps({"recipe": "v2", "N0": N0, "summary": summ}, indent=1))
    lines = ["# Noise-free linear reconstructors, recipe v2", "",
             "Primary dataset, five folds, clean validation frames; mean ± fold s.d. (nm); variance explained "
             f"1 − (error / zero-predictor error)², zero predictor {zero_mean:.3f} nm. `run_linear_v2_noisefree.py`.", "",
             "| estimator | error (nm) | variance explained | k per fold | α per fold |", "|---|---|---|---|---|"]
    for k, s in summ.items():
        ks = ", ".join(str(m["k"]) for m in s.get("fits", [])) or "—"
        al = ", ".join(f"{m['alpha']:g}" for m in s.get("fits", [])) or "—"
        lines.append(f"| {k} | {s['mean']:.3f} ± {s['sd']:.3f} | {s['variance_explained']:.2%} | {ks} | {al} |")
    (R / "noisefree_v2.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
