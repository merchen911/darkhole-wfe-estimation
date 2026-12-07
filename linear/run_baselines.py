#!/usr/bin/env python
"""Classical / non-DL baselines on the IDENTICAL data, splits, noise sweep and
masked-RMSE metric as the deep-learning leaderboard.

Why this exists
---------------
Every result so far is deep-net-vs-deep-net. A publishable benchmark
needs at least one non-DL comparator on the same data, or reviewers dismiss it
as "a network fit to a simulator". Three reference points, scored through the
same protocol as ``ulbench.evaluate.run_noise_sweep`` (same 5-fold split from
seed=42, same photon-noise grid S.M. 3->10 step 0.1, same 1px-eroded + full
pupil masked RMSE, reported in nm):

  * predict-zero  : all-zero WFE map -> masked RMSE = WFE signal RMS (~20 nm),
                    the "do nothing" floor.
  * predict-mean  : per-fold training-mean WFE map.
  * linear        : truncated-PCA(clean-of-noisy) -> ridge LINEAR reconstructor
                    mapping the (log1p/10) PSF to the 33 Noll Zernike coeffs, fit
                    per fold on the training split (alpha via inner holdout). The
                    classical modal / matrix-vector estimator; answers "does the
                    deep net beat a linear reconstructor?".

GS/Fienup iterative phase retrieval is deliberately NOT included: the targets are
coronagraphic dark-hole PSFs whose forward model (the upstream generator) is not
available here, so a clear-aperture |FFT|^2 GS would be an unfair strawman. The
data-driven linear estimator needs no forward model and is the defensible
classical comparator on the fixed dataset.

Implementation note: each fold's PSFs are loaded into RAM ONCE and all photon
noise is generated in-process, vectorized (no torch DataLoader / repeated NAS
reads) -- fast and robust to network-filesystem hiccups.

All new files stay under the repository. Output: results/baselines_leaderboard.csv (+ .json).
"""
from __future__ import annotations
import sys as _sys
from pathlib import Path as _Path
_ROOT = _Path(__file__).resolve().parents[1]          # the repository root (README.md, "Layout")
_sys.path[:0] = [str(_ROOT / _d) for _d in ('linear', 'analysis', 'figures')] + [str(_ROOT)]   # code folders importable by name

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import yaml

HERE = Path(__file__).resolve().parents[1]


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def fold_split(n_samples, n_folds, seed, fold):
    """EXACT replica of BenchDataModule.setup k-fold logic."""
    perm = np.random.default_rng(int(seed)).permutation(n_samples)
    parts = np.array_split(perm, n_folds)
    val_idx = parts[fold]
    train_idx = np.concatenate([parts[j] for j in range(n_folds) if j != fold])
    return np.asarray(train_idx), np.asarray(val_idx)


def photons_per_frame(sm, zero_mag_flux, exposure_time):
    return zero_mag_flux * 10 ** (-0.4 * np.asarray(sm, dtype=np.float64)) * exposure_time


def add_photon_noise_batch(psf, sm, rng, zero_mag_flux, exposure_time, thresh=1e6, ref_sum=None):
    """Vectorized replica of CamMirDatasetWithNoise.addPhotonNoise over a batch.
    psf: [B,H,W] clean; sm: scalar or [B]. Returns noisy [B,H,W] (float64).
    sm<=0 -> clean passthrough. ref_sum=None: every frame scaled to N(m) photons (benchmark default);
    ref_sum=S: fixed conversion N(m)*I/S, the ``photon_fixed`` noise model (KASI amplitude sets)."""
    psf = np.asarray(psf, dtype=np.float64)
    B = psf.shape[0]
    sm_arr = np.full(B, float(sm)) if np.isscalar(sm) else np.asarray(sm, dtype=np.float64)
    out = psf.copy()
    noisy_rows = sm_arr > 0
    if not noisy_rows.any():
        return out
    ph = photons_per_frame(sm_arr[noisy_rows], zero_mag_flux, exposure_time)   # [b]
    sub = psf[noisy_rows]
    tot = (sub.reshape(sub.shape[0], -1).sum(axis=1) if ref_sum is None
           else np.full(sub.shape[0], float(ref_sum)))                          # [b]
    scaled = sub / tot[:, None, None] * ph[:, None, None]                      # [b,H,W]
    scaled = np.clip(scaled, 0, None)
    n = rng.poisson(scaled).astype(np.float64)
    large = scaled > thresh
    if large.any():   # Gaussian approx only where counts exceed thresh (rare at these S.M.)
        g = np.round(scaled + rng.standard_normal(scaled.shape) * np.sqrt(scaled))
        n = np.where(large, g, n)
    out[noisy_rows] = np.clip(n, 0, None)
    return out


def feats_from_psf(noisy):
    """log1p(x)/10 features, flattened -> [B, H*W]. Same as reference input_tf.
    float32 for fast BLAS in the projection (precision ample for the linear map)."""
    B = noisy.shape[0]
    return (np.log1p(noisy) / 10.0).reshape(B, -1).astype(np.float32)


def build_pca(feats, k):
    """PCA via Gram trick (n<d). feats [n,d]. Returns mean[d], V[d,k]."""
    mean = feats.mean(axis=0)
    F = feats - mean
    G = F @ F.T
    w, U = np.linalg.eigh(G)
    order = np.argsort(w)[::-1][:k]
    w_k = np.clip(w[order], 1e-12, None)
    V = (F.T @ U[:, order]) / np.sqrt(w_k)
    return mean.astype(np.float64), V.astype(np.float64)


def ridge_fit(Z, C, rng, alpha_grid, inner_frac=0.1):
    n = Z.shape[0]
    zmean = Z.mean(0); zstd = Z.std(0) + 1e-8
    Zs = (Z - zmean) / zstd
    cmean = C.mean(0); Cc = C - cmean
    perm = rng.permutation(n); n_val = max(1, int(n * inner_frac))
    vi, ti = perm[:n_val], perm[n_val:]
    Zt, Ct, Zv, Cv = Zs[ti], Cc[ti], Zs[vi], Cc[vi]
    A = Zt.T @ Zt; Bm = Zt.T @ Ct; eye = np.eye(Zs.shape[1])
    best = (None, np.inf)
    for alpha in alpha_grid:
        W = np.linalg.solve(A + alpha * eye, Bm)
        rmse = float(np.sqrt(np.mean((Zv @ W - Cv) ** 2)))
        if rmse < best[1]:
            best = (alpha, rmse)
    W = np.linalg.solve(Zs.T @ Zs + best[0] * eye, Zs.T @ Cc)
    return zmean, zstd, cmean, W, best[0], best[1]


def masked_rmse(pred, true, mask):
    """pred/true [B,H,W]; mask [H,W]. per-image RMSE in tensor scale -> [B]."""
    d2 = (pred.astype(np.float64) - true.astype(np.float64)) ** 2
    return np.sqrt(d2[:, mask].mean(axis=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--folds", type=int, default=None)
    ap.add_argument("--pca-k", type=int, default=500)
    ap.add_argument("--pca-fit", type=int, default=3000)
    ap.add_argument("--eval-cap", type=int, default=0, help="cap val samples/fold (0=all)")
    ap.add_argument("--sm-step", type=float, default=0.5,
                    help="sweep grid step for the mean (0.5 gives same sweep-mean as 0.1, ~5x faster)")
    ap.add_argument("--chunk", type=int, default=1000, help="batch size for vectorized noise")
    ap.add_argument("--out", default=str(HERE / "results" / "baselines_leaderboard.csv"))
    args = ap.parse_args()

    from ulbench.zernike import build_basis
    from scipy.ndimage import binary_erosion

    cfg = yaml.safe_load((HERE / "base.yaml").read_text())
    cfg["n_folds"] = 5
    divisor = float(cfg.get("val_metric_divisor", 2.0e-7))
    seed = int(cfg.get("seed", 42))
    data_dir = Path(cfg["data_dir"])
    zmf = float(cfg.get("zero_mag_flux", 3.9e10))
    exps = float(cfg.get("exposure_time", 1e-3))
    min_sm, max_sm, sm_step = float(cfg["min_sm"]), float(cfg["max_sm"]), float(cfg["sm_step"])

    n_folds = args.folds if args.folds else (1 if args.smoke else 5)
    eval_cap = 200 if args.smoke else args.eval_cap
    pca_k = 120 if args.smoke else args.pca_k
    pca_fit = 800 if args.smoke else args.pca_fit
    if args.smoke:
        sm_step = 1.0
    elif args.sm_step:
        sm_step = float(args.sm_step)
    # sweep grid = reference sweep_levels(): [0] + arange(min,max,step) + [max]
    grid = np.concatenate([[0.0], np.arange(min_sm, max_sm, sm_step), [max_sm]])
    log(f"config: folds={n_folds} pca_k={pca_k} pca_fit={pca_fit} eval_cap={eval_cap or 'all'} "
        f"grid={len(grid)} levels (step {sm_step})")

    cam = np.load(data_dir / cfg["cam_file"], mmap_mode="r")
    mir = np.load(data_dir / cfg["mir_file"], mmap_mode="r")
    n_samples, H, W = cam.shape
    mask_full = np.load(data_dir / cfg["mask_file"]).astype(bool)
    mask_e1 = binary_erosion(mask_full, iterations=1)
    basis = build_basis(mask_full, jmin=int(cfg["zernike_jmin"]),
                        jmax=int(cfg["zernike_jmax"]), erode_px=int(cfg["zernike_erode_px"]))
    log(f"data {n_samples}x{H}x{W}; pupil={mask_full.sum()} e1={mask_e1.sum()} K={basis.K}")

    alpha_grid = np.logspace(-3, 5, 17)
    methods = ["zero", "mean", "linear"]
    fold_rows = {m: [] for m in methods}
    fold_meta = []
    noisy_levels = [L for L in grid if L > 0]
    faint = max(noisy_levels)

    for fold in range(n_folds):
        t0 = time.time()
        train_idx, val_idx = fold_split(n_samples, 5, seed, fold)
        rng = np.random.default_rng(seed * 7919 + fold)
        log(f"fold {fold}: train={len(train_idx)} val={len(val_idx)} -- loading into RAM")

        cam_tr = np.asarray(cam[np.sort(train_idx)], dtype=np.float32)   # [n_tr,H,W]
        va = np.sort(val_idx)[:eval_cap] if eval_cap else np.sort(val_idx)
        cam_va = np.asarray(cam[va], dtype=np.float32)
        y_va = np.asarray(mir[va], dtype=np.float64) / divisor           # normalized target maps

        # target coeffs of normalized training maps (chunked mmap read)
        C_train = np.concatenate([
            basis.fit_coeffs(np.asarray(mir[np.sort(train_idx)[s:s + 2000]], np.float64) / divisor)
            for s in range(0, len(train_idx), 2000)], axis=0)
        mean_map = basis.expand(C_train.mean(0)).astype(np.float64)      # [H,W] normalized
        log(f"fold {fold}: RAM loaded ({time.time()-t0:.0f}s)")

        # ---- PCA basis on noisy (random-S.M.) training features ----
        sub = rng.permutation(len(cam_tr))[:pca_fit]
        sm_sub = rng.uniform(min_sm, max_sm, len(sub))
        noisy = add_photon_noise_batch(cam_tr[sub], sm_sub, rng, zmf, exps)
        mean_feat, V = build_pca(feats_from_psf(noisy).astype(np.float64), min(pca_k, len(sub) - 1))
        mean_feat = mean_feat.astype(np.float32); V = V.astype(np.float32)   # fast f32 projection
        del noisy
        log(f"fold {fold}: PCA k={V.shape[1]} ({time.time()-t0:.0f}s)")

        # ---- project all train (fresh noisy realization) -> Z ----
        Z = np.empty((len(cam_tr), V.shape[1]))
        for s in range(0, len(cam_tr), args.chunk):
            e = min(s + args.chunk, len(cam_tr))
            sm_c = rng.uniform(min_sm, max_sm, e - s)
            noisy = add_photon_noise_batch(cam_tr[s:e], sm_c, rng, zmf, exps)
            Z[s:e] = (feats_from_psf(noisy) - mean_feat) @ V
        zmean, zstd, cmean, Wr, alpha, inner = ridge_fit(Z, C_train, rng, alpha_grid)
        del Z
        log(f"fold {fold}: ridge alpha={alpha:.3g} inner_coeff_rmse={inner:.4g} ({time.time()-t0:.0f}s)")

        # ---- eval: zero/mean are level-INDEPENDENT (compute once); linear swept ----
        def const_metric(kind):
            sf = se = 0.0; cnt = 0
            for s in range(0, len(cam_va), args.chunk):
                e = min(s + args.chunk, len(cam_va)); yb = y_va[s:e]
                pr = np.zeros_like(yb) if kind == "zero" else np.broadcast_to(mean_map, yb.shape)
                sf += masked_rmse(pr, yb, mask_full).sum()
                se += masked_rmse(pr, yb, mask_e1).sum(); cnt += len(yb)
            return (sf / cnt) * divisor * 1e9, (se / cnt) * divisor * 1e9
        for m in ("zero", "mean"):
            vf, ve = const_metric(m)   # clean == sweep == faint (PSF-independent)
            fold_rows[m].append(dict(clean_full=vf, clean_e1=ve, faint_full=vf,
                                     faint_e1=ve, sweep_full=vf, sweep_e1=ve))

        lin = {}   # level -> [sum_full, sum_e1, count]
        for L in grid:
            sf = se = 0.0; cnt = 0
            for s in range(0, len(cam_va), args.chunk):
                e = min(s + args.chunk, len(cam_va))
                noisy = add_photon_noise_batch(cam_va[s:e], L, rng, zmf, exps)
                proj = (feats_from_psf(noisy) - mean_feat) @ V
                coeffs = ((proj - zmean) / zstd) @ Wr + cmean
                pred = basis.expand(coeffs).astype(np.float64)
                yb = y_va[s:e]
                sf += masked_rmse(pred, yb, mask_full).sum()
                se += masked_rmse(pred, yb, mask_e1).sum(); cnt += len(yb)
            lin[float(L)] = [sf, se, cnt]
        fold_rows["linear"].append(dict(
            clean_full=(lin[0.0][0] / lin[0.0][2]) * divisor * 1e9,
            clean_e1=(lin[0.0][1] / lin[0.0][2]) * divisor * 1e9,
            faint_full=(lin[float(faint)][0] / lin[float(faint)][2]) * divisor * 1e9,
            faint_e1=(lin[float(faint)][1] / lin[float(faint)][2]) * divisor * 1e9,
            sweep_full=float(np.mean([lin[float(L)][0] / lin[float(L)][2] for L in noisy_levels])) * divisor * 1e9,
            sweep_e1=float(np.mean([lin[float(L)][1] / lin[float(L)][2] for L in noisy_levels])) * divisor * 1e9,
        ))
        fold_meta.append(dict(fold=fold, alpha=float(alpha), pca_k=int(V.shape[1]),
                              inner_coeff_rmse=float(inner), n_val=int(len(va)),
                              secs=round(time.time() - t0, 1)))
        r = fold_rows["linear"][-1]
        log(f"fold {fold}: DONE {time.time()-t0:.0f}s | linear sweep_e1={r['sweep_e1']:.3f} "
            f"clean_e1={r['clean_e1']:.3f} faint_full={r['faint_full']:.3f} | "
            f"zero sweep_e1={fold_rows['zero'][-1]['sweep_e1']:.3f}")

    # ---- aggregate mean +/- std across folds ----
    cols = ["clean_e1", "sweep_e1", "faint_full", "clean_full", "sweep_full", "faint_e1"]
    summary = []
    for m in methods:
        row = {"method": m, "n_folds": len(fold_rows[m])}
        for c in cols:
            vals = np.array([fr[c] for fr in fold_rows[m]])
            row[f"{c}_mean"] = round(float(vals.mean()), 4)
            row[f"{c}_std"] = round(float(vals.std(ddof=1)) if len(vals) > 1 else 0.0, 4)
        summary.append(row)

    out_csv = Path(args.out); out_csv.parent.mkdir(parents=True, exist_ok=True)
    fields = ["method", "n_folds"] + [f"{c}_{s}" for c in cols for s in ("mean", "std")]
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(summary)
    with open(out_csv.with_suffix(".json"), "w") as f:
        json.dump({"summary": summary, "per_fold": fold_rows, "fold_meta": fold_meta,
                   "config": {"pca_k": pca_k, "pca_fit": pca_fit, "eval_cap": eval_cap,
                              "sm_step": sm_step, "n_folds": n_folds, "grid_levels": len(grid)}}, f, indent=2)
    log("=" * 72)
    for row in summary:
        log(f"  {row['method']:7s} | sweep_e1={row['sweep_e1_mean']:.3f}+-{row['sweep_e1_std']:.3f} "
            f"| clean_e1={row['clean_e1_mean']:.3f} | faint_full={row['faint_full_mean']:.3f} nm")
    log("(DL: e021 pixel sweep_e1 3.80, e017 coeff 3.74, clean_e1 ~1.62, faint_full ~8.26)")
    log(f"wrote {out_csv}")


if __name__ == "__main__":
    main()
