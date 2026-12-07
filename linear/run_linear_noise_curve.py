#!/usr/bin/env python
"""Linear-baseline masked-e1 RMSE as a function of stellar magnitude (for paper Fig 3).

run_baselines.py evaluates the linear reconstructor on the whole S.M. grid internally but
only persists the clean / sweep-mean / faint aggregates. The manuscript's faint-end figure
needs the full curve so the DL and linear degradation can be plotted together (and the
measured faint-end exponent read off both). This recomputes exactly the same linear model
(identical folds / PCA recipe / ridge alpha grid / noise stream) and saves every level.

Output: results/linear_noise_curve.csv  (level, rmse_e1_nm mean/std over folds)
"""
from __future__ import annotations
import sys as _sys
from pathlib import Path as _Path
_ROOT = _Path(__file__).resolve().parents[1]          # the repository root (README.md, "Layout")
_sys.path[:0] = [str(_ROOT / _d) for _d in ('linear', 'analysis', 'figures')] + [str(_ROOT)]   # code folders importable by name

import argparse
import csv
import time
from pathlib import Path

import numpy as np
import yaml

HERE = Path(__file__).resolve().parents[1]

from run_baselines import (
    log, fold_split, add_photon_noise_batch, feats_from_psf, build_pca, ridge_fit, masked_rmse,
)
from photon_axis import photons


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--pca-k", type=int, default=500)
    ap.add_argument("--pca-fit", type=int, default=3000)
    ap.add_argument("--sm-step", type=float, default=0.5)
    ap.add_argument("--chunk", type=int, default=1000)
    ap.add_argument("--out", default=str(HERE / "results" / "linear_noise_curve.csv"))
    ap.add_argument("--data-dir", default=None, help="dataset dir (default: base.yaml data_dir)")
    ap.add_argument("--v2", action="store_true",
                    help="linear recipe v2: the shared R-linear fit of linear_cache.py, scored on the shared validation "
                         "noise draw at each level (seed 20261019 + 10 m)")
    args = ap.parse_args()

    from ulbench.zernike import build_basis
    from scipy.ndimage import binary_erosion

    cfg = yaml.safe_load((HERE / "base.yaml").read_text())
    if args.data_dir:
        cfg["data_dir"] = args.data_dir
    divisor = float(cfg.get("val_metric_divisor", 2.0e-7))
    seed = int(cfg.get("seed", 42))
    data_dir = Path(cfg["data_dir"])
    zmf = float(cfg.get("zero_mag_flux", 3.9e10))
    exps = float(cfg.get("exposure_time", 1e-3))
    min_sm, max_sm = float(cfg["min_sm"]), float(cfg["max_sm"])

    cam = np.load(data_dir / cfg["cam_file"], mmap_mode="r")
    mir = np.load(data_dir / cfg["mir_file"], mmap_mode="r")
    n_samples = cam.shape[0]
    mask_full = np.load(data_dir / cfg["mask_file"]).astype(bool)
    mask_e1 = binary_erosion(mask_full, iterations=1)
    basis = build_basis(mask_full, jmin=int(cfg["zernike_jmin"]),
                        jmax=int(cfg["zernike_jmax"]), erode_px=int(cfg["zernike_erode_px"]))
    grid = np.concatenate([[0.0], np.arange(min_sm, max_sm, args.sm_step), [max_sm]])
    log(f"grid={len(grid)} levels (step {args.sm_step}); folds={args.folds} k={args.pca_k}")

    per_fold = {float(L): [] for L in grid}
    if args.v2:
        import linear_cache as lc
        tag = "primary" if args.data_dir is None else Path(args.data_dir).name
        for fold in range(args.folds):
            t0 = time.time()
            fd = lc.FoldData(tag, fold)
            fit = lc.fit(fd, "R", "log1p")
            for L in grid:
                per_fold[float(L)].append(float(fd.score(fit, fd.val_noisy(float(L)), "log1p").mean()))
            log(f"fold {fold}: R-linear v2 k={fit['k']}, alpha={fit['alpha']:g}: "
                f"m=3 {per_fold[3.0][-1]:.3f} nm, m=10 {per_fold[10.0][-1]:.3f} nm ({time.time()-t0:.0f}s)")
            del fd
    for fold in ([] if args.v2 else range(args.folds)):
        t0 = time.time()
        train_idx, val_idx = fold_split(n_samples, 5, seed, fold)
        rng = np.random.default_rng(seed * 7919 + fold)     # SAME stream as run_baselines
        cam_tr = np.asarray(cam[np.sort(train_idx)], dtype=np.float32)
        va = np.sort(val_idx)
        cam_va = np.asarray(cam[va], dtype=np.float32)
        y_va = np.asarray(mir[va], dtype=np.float64) / divisor
        C_train = np.concatenate([
            basis.fit_coeffs(np.asarray(mir[np.sort(train_idx)[s:s + 2000]], np.float64) / divisor)
            for s in range(0, len(train_idx), 2000)], axis=0)

        sub = rng.permutation(len(cam_tr))[:args.pca_fit]
        sm_sub = rng.uniform(min_sm, max_sm, len(sub))
        noisy = add_photon_noise_batch(cam_tr[sub], sm_sub, rng, zmf, exps)
        mean_feat, V = build_pca(feats_from_psf(noisy).astype(np.float64),
                                 min(args.pca_k, len(sub) - 1))
        mean_feat = mean_feat.astype(np.float32); V = V.astype(np.float32)
        del noisy
        Z = np.empty((len(cam_tr), V.shape[1]))
        for s in range(0, len(cam_tr), args.chunk):
            e = min(s + args.chunk, len(cam_tr))
            sm_c = rng.uniform(min_sm, max_sm, e - s)
            noi = add_photon_noise_batch(cam_tr[s:e], sm_c, rng, zmf, exps)
            Z[s:e] = (feats_from_psf(noi) - mean_feat) @ V
        zmean, zstd, cmean, Wr, alpha, inner = ridge_fit(Z, C_train, rng, np.logspace(-3, 5, 17))
        del Z
        log(f"fold {fold}: fit alpha={alpha:.3g} ({time.time()-t0:.0f}s)")

        for L in grid:
            se = 0.0; cnt = 0
            for s in range(0, len(cam_va), args.chunk):
                e = min(s + args.chunk, len(cam_va))
                noi = add_photon_noise_batch(cam_va[s:e], float(L), rng, zmf, exps)
                proj = (feats_from_psf(noi) - mean_feat) @ V
                coeffs = ((proj - zmean) / zstd) @ Wr + cmean
                pred = basis.expand(coeffs).astype(np.float64)
                se += masked_rmse(pred, y_va[s:e], mask_e1).sum(); cnt += (e - s)
            per_fold[float(L)].append(se / cnt * divisor * 1e9)
        del cam_tr, cam_va
        log(f"fold {fold}: DONE ({time.time()-t0:.0f}s)")

    outp = Path(args.out); outp.parent.mkdir(parents=True, exist_ok=True)
    with open(outp, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["level", "photons_per_frame", "rmse_e1_nm_mean",
                                       "rmse_e1_nm_std", "n_folds"])
        for L in grid:
            v = np.array(per_fold[float(L)])
            w.writerow([f"{L:g}", f"{float(photons(L)):.4e}", round(float(v.mean()), 4),
                        round(float(v.std(ddof=1)) if len(v) > 1 else 0.0, 4), len(v)])
    log(f"wrote {outp}")
    for L in (0.0, 3.0, 10.0):
        if float(L) in per_fold and per_fold[float(L)]:
            log(f"  S.M.{L:g}: {np.mean(per_fold[float(L)]):.3f} nm")


if __name__ == "__main__":
    main()
