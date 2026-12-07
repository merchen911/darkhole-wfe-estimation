#!/usr/bin/env python
"""Fairness check: is the linear baseline handicapped by being fit ACROSS magnitudes?

Fig 3 revealed that the linear curve is NON-monotonic (S.M.3 = 6.84 nm, dipping to 5.43 nm
at S.M.4.5, then rising). The DL curve is monotonic. The likely cause: one global affine map
cannot absorb the ~600x photon-scaling dynamic range spanned by the training distribution
S.M. ~ U(3,10), so it is optimised for the middle and is biased at the ends.

That matters for the headline: the reported clean premium (linear 5.899 vs DL 1.807 = 3.26x)
uses a linear model trained across all magnitudes. A referee will ask whether a linear model
trained AT the evaluation magnitude does better -- if so, the premium is inflated and must
be restated.

This fits the SAME linear recipe (PCA -> ridge, same folds/seed) but MATCHED to a single
magnitude: train features and test features both at that magnitude. Compared against the
mixed-fit number at the same magnitude.

Note the DL side keeps the mixed-magnitude protocol (one network for all flux levels), so a
matched-fit linear win would be a protocol advantage for linear, not a like-for-like loss for
DL -- report both and say which protocol each number uses.
"""
from __future__ import annotations
import sys as _sys
from pathlib import Path as _Path
_ROOT = _Path(__file__).resolve().parents[1]          # the repository root (README.md, "Layout")
_sys.path[:0] = [str(_ROOT / _d) for _d in ('linear', 'analysis', 'figures')] + [str(_ROOT)]   # code folders importable by name

import argparse
import json
import time
from pathlib import Path

import numpy as np
import yaml

HERE = Path(__file__).resolve().parents[1]

from run_baselines import (
    log, fold_split, add_photon_noise_batch, feats_from_psf, build_pca, ridge_fit, masked_rmse,
)


def make_features(kind):
    """Feature map for the linear estimator.

    'log1p' (default) reproduces feats_from_psf exactly -- the network's own input, so both
    estimators see byte-identical features. But the physically canonical linear response is
    first order *in intensity* (dI = 2 Re(E0* E1)), and log compresses the bright speckles that
    carry most of that signal, so 'raw' is the textbook comparator and 'sqrt' is the
    variance-stabilising middle ground for Poisson counts. See methods_linear_baseline.md 1.1.
    Scales are chosen so the feature magnitudes stay O(1) for the float32 projection.
    """
    if kind == "log1p":
        return feats_from_psf
    if kind == "raw":
        def f(noisy):
            B = noisy.shape[0]
            x = noisy.reshape(B, -1).astype(np.float64)
            # per-image normalisation by total counts: removes the flux offset that the
            # affine map cannot represent, without touching the linear-in-intensity structure.
            s = x.sum(axis=1, keepdims=True)
            return np.divide(x, s, out=np.zeros_like(x), where=s > 0).astype(np.float32) * 1e3
        return f
    if kind == "sqrt":
        def f(noisy):
            B = noisy.shape[0]
            return (np.sqrt(np.maximum(noisy, 0.0)).reshape(B, -1) / 10.0).astype(np.float32)
        return f
    raise ValueError(f"unknown --features {kind!r}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--pca-k", type=int, default=500)
    ap.add_argument("--pca-fit", type=int, default=3000)
    ap.add_argument("--levels", default="0,3,10")
    ap.add_argument("--chunk", type=int, default=1000)
    ap.add_argument("--features", default="log1p", choices=["log1p", "raw", "sqrt"],
                    help="feature map for the linear estimator (default log1p = CNN-matched)")
    ap.add_argument("--out", default=str(HERE / "results" / "linear_matched_fit"))
    ap.add_argument("--v2", action="store_true",
                    help="linear recipe v2: the shared fits of linear_cache.py (primary dataset), scored on the shared "
                         "validation noise draw (seed 20261019 + 10 m); --pca-k/--pca-fit unused")
    args = ap.parse_args()
    feats_from_psf = make_features(args.features)   # shadows the import on purpose

    from ulbench.zernike import build_basis
    from scipy.ndimage import binary_erosion

    cfg = yaml.safe_load((HERE / "base.yaml").read_text())
    divisor = float(cfg.get("val_metric_divisor", 2.0e-7))
    seed = int(cfg.get("seed", 42))
    data_dir = Path(cfg["data_dir"])
    zmf = float(cfg.get("zero_mag_flux", 3.9e10))
    exps = float(cfg.get("exposure_time", 1e-3))
    levels = [float(x) for x in args.levels.split(",")]

    cam = np.load(data_dir / cfg["cam_file"], mmap_mode="r")
    mir = np.load(data_dir / cfg["mir_file"], mmap_mode="r")
    n_samples = cam.shape[0]
    mask_full = np.load(data_dir / cfg["mask_file"]).astype(bool)
    mask_e1 = binary_erosion(mask_full, iterations=1)
    basis = build_basis(mask_full, jmin=int(cfg["zernike_jmin"]),
                        jmax=int(cfg["zernike_jmax"]), erode_px=int(cfg["zernike_erode_px"]))
    log(f"matched-fit linear at levels={levels}; folds={args.folds} k={args.pca_k} "
        f"features={args.features}")

    per_fold = {L: [] for L in levels}
    for fold in range(args.folds):
        t0 = time.time()
        train_idx, val_idx = fold_split(n_samples, 5, seed, fold)
        cam_tr = np.asarray(cam[np.sort(train_idx)], dtype=np.float32)
        va = np.sort(val_idx)
        cam_va = np.asarray(cam[va], dtype=np.float32)
        y_va = np.asarray(mir[va], dtype=np.float64) / divisor
        C_train = np.concatenate([
            basis.fit_coeffs(np.asarray(mir[np.sort(train_idx)[s:s + 2000]], np.float64) / divisor)
            for s in range(0, len(train_idx), 2000)], axis=0)

        for L in levels:
            if args.v2:
                import linear_cache as lc
                fit = (lc.load("primary", fold, "F", args.features, L)
                       or lc.fit(lc.FoldData("primary", fold), "F", args.features, L))
                noi = add_photon_noise_batch(cam_va, L, np.random.default_rng(lc.VAL_SEED + int(round(L * 10))), zmf, exps)
                pred = basis.expand(lc.coeffs(fit, noi, args.features)).astype(np.float64)
                per_fold[L].append(float(masked_rmse(pred, y_va, mask_e1).mean() * divisor * 1e9))
                log(f"fold {fold} S.M.{L:g}: linear v2 {per_fold[L][-1]:.3f} nm (k={fit['k']}, alpha={fit['alpha']:g})")
                continue
            rng = np.random.default_rng(seed * 7919 + fold)   # same stream per level
            # ---- PCA on training features AT THIS MAGNITUDE ----
            sub = rng.permutation(len(cam_tr))[:args.pca_fit]
            noisy = add_photon_noise_batch(cam_tr[sub], L, rng, zmf, exps)
            mean_feat, V = build_pca(feats_from_psf(noisy).astype(np.float64),
                                     min(args.pca_k, len(sub) - 1))
            mean_feat = mean_feat.astype(np.float32); V = V.astype(np.float32)
            del noisy
            Z = np.empty((len(cam_tr), V.shape[1]))
            for s in range(0, len(cam_tr), args.chunk):
                e = min(s + args.chunk, len(cam_tr))
                noi = add_photon_noise_batch(cam_tr[s:e], L, rng, zmf, exps)
                Z[s:e] = (feats_from_psf(noi) - mean_feat) @ V
            zmean, zstd, cmean, Wr, alpha, _ = ridge_fit(Z, C_train, rng, np.logspace(-3, 5, 17))
            del Z
            # ---- evaluate at the SAME magnitude ----
            se = 0.0; cnt = 0
            for s in range(0, len(cam_va), args.chunk):
                e = min(s + args.chunk, len(cam_va))
                noi = add_photon_noise_batch(cam_va[s:e], L, rng, zmf, exps)
                proj = (feats_from_psf(noi) - mean_feat) @ V
                coeffs = ((proj - zmean) / zstd) @ Wr + cmean
                pred = basis.expand(coeffs).astype(np.float64)
                se += masked_rmse(pred, y_va[s:e], mask_e1).sum(); cnt += (e - s)
            per_fold[L].append(se / cnt * divisor * 1e9)
            log(f"fold {fold} S.M.{L:g}: matched-fit {per_fold[L][-1]:.3f} nm "
                f"(alpha={alpha:.3g}, {time.time()-t0:.0f}s)")
        del cam_tr, cam_va

    # mixed-fit reference (run_baselines / linear_noise_curve) for the same levels
    mixed = {}
    f = HERE / "results" / "linear_noise_curve.csv"
    if f.is_file():
        import csv as _csv
        for r in _csv.DictReader(open(f)):
            mixed[float(r["level"])] = float(r["rmse_e1_nm_mean"])
    # e021 e1, for context. 5-fold MEANS over runs/e021-f0*/noise_sweep/ — recomputed 2026-08-21
    # (RESULTS §8x). The old 3.0 entry 1.882 was fold 0, not the mean, and made this file print 3.63x
    # where the manuscript correctly prints 3.60x.
    DL = {0.0: 1.807, 3.0: 1.9013, 10.0: 8.0456}

    out = {}
    for L in levels:
        v = np.array(per_fold[L])
        out[str(L)] = {"matched_mean": round(float(v.mean()), 4),
                       "matched_std": round(float(v.std(ddof=1)) if len(v) > 1 else 0.0, 4),
                       "mixed_mean": mixed.get(L),
                       "dl_e021": DL.get(L)}
    p = Path(args.out)
    json.dump({"per_level": out, "per_fold": {str(k): v for k, v in per_fold.items()},
               "config": {"folds": args.folds, "pca_k": args.pca_k}},
              open(p.with_suffix(".json"), "w"), indent=2)

    md = ["# Fairness check — linear baseline fit MATCHED to the evaluation magnitude", "",
          "Motivation: the linear noise curve is non-monotonic (best near S.M.4.5), suggesting one",
          "global affine map cannot span the ~600x photon-scaling range of the training",
          "distribution S.M.~U(3,10). If a magnitude-matched linear fit is much better, the",
          "reported DL premium is inflated.", "",
          "| S.M. | linear MIXED-fit [nm] | linear MATCHED-fit [nm] | DL e021 [nm] | premium (mixed) | premium (matched) |",
          "|---|---|---|---|---|---|"]
    for L in levels:
        o = out[str(L)]
        mx = o["mixed_mean"]; mt = o["matched_mean"]; dl = o["dl_e021"]
        pm = f"{mx/dl:.2f}x" if (mx and dl) else "-"
        pt = f"**{mt/dl:.2f}x**" if dl else "-"
        md.append(f"| {L:g} | {mx if mx is not None else '-'} | {mt:.3f} ± {o['matched_std']:.3f} "
                  f"| {dl if dl else '-'} | {pm} | {pt} |")
    md += ["",
           "Read: if MATCHED ~ MIXED, the mixed-fit protocol does not handicap the linear baseline and",
           "the headline premium stands. If MATCHED is substantially better, the headline premium must be",
           "restated using the matched number (the conservative choice), noting that DL still uses ONE",
           "network for all magnitudes while matched-fit linear gets a separate model per magnitude —",
           "i.e. matched-fit FAVOURS the baseline."]
    p.with_suffix(".md").write_text("\n".join(md))
    log("=" * 72)
    for L in levels:
        o = out[str(L)]
        log(f"S.M.{L:g}: matched {o['matched_mean']:.3f} vs mixed {o['mixed_mean']} "
            f"| DL {o['dl_e021']}")
    log(f"wrote {p.with_suffix('.md')}")


if __name__ == "__main__":
    main()
