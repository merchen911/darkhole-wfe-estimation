#!/usr/bin/env python
"""Detector-noise check (RESULTS §8az, item 4): does the flux-matched comparison survive read noise?

Noise model (ulbench/plugins/photon_read.py): frame = max(Poisson(N(m) I / S) + 𝒩(0, σ²), 0), σ = 1 e⁻.
Fold 0, m = 3, 6, 9. One validation noise draw per magnitude, shared by every estimator:
photon sampling exactly as verify_flux_matched_pair.py (seed 20261019 + 10 m), then read noise from a
second generator (seed 20261022 + 10 m), so the photon part of these frames is byte-identical to the
paper's paired photon-only frames.

Estimators, all scored on those frames (masked RMSE over the eroded pupil, nm):
  * flux-matched linear, refit at each m on read-noise frames, PCA(500) -> ridge, two transforms:
      GA   = sqrt(max(I + 3/8 + σ², 0)) / 10    (generalised Anscombe; the variance-stabilising choice)
      sqrt = sqrt(I) / 10                        (the paper's photon-only transform)
  * flux-matched networks trained WITH read noise: e051 (m=3), e052 (m=6), e053 (m=9), fold 0
  * flux-matched networks trained WITHOUT it (photon only): e044, e045, e046, fold 0 — mismatched
  * the range-trained network e021, fold 0 (photon only)
and, as the photon-only reference, the paper's flux-matched linear and e044–e046 on the photon-only
frames (must reproduce flux_matched_pair_5fold.json fold 0 — the built-in regression check).

Usage:  python -B analysis/verify_read_noise.py [--gpu 0] [--levels 3,6,9]
        -> results/read_noise_check.{json,md}
"""
from __future__ import annotations
import sys as _sys
from pathlib import Path as _Path
_ROOT = _Path(__file__).resolve().parents[1]          # the repository root (README.md, "Layout")
_sys.path[:0] = [str(_ROOT / _d) for _d in ('linear', 'analysis', 'figures')] + [str(_ROOT)]   # code folders importable by name

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import yaml

HERE = Path(__file__).resolve().parents[1]
R = HERE / "results"
from run_baselines import log, fold_split, add_photon_noise_batch, build_pca, ridge_fit, masked_rmse  # noqa: E402
from run_linear_matched_fit import make_features  # noqa: E402

SIGMA = 1.0
READ_TRAINED = {3.0: "e051", 6.0: "e052", 9.0: "e053"}
PHOTON_TRAINED = {3.0: "e044", 6.0: "e045", 9.0: "e046"}


def read_noise(frames, rng, sigma=SIGMA):
    return np.clip(frames + sigma * rng.standard_normal(frames.shape), 0.0, None)


def ga_features(sigma=SIGMA):
    def f(noisy):
        B = noisy.shape[0]
        return (np.sqrt(np.maximum(noisy + 0.375 + sigma ** 2, 0.0)).reshape(B, -1) / 10.0).astype(np.float32)
    return f


def run_dir(exp, fold=0):
    d = sorted(d for d in (R / "runs").glob(f"{exp}-f{fold:02d}-*") if (d / "checkpoints" / "best.ckpt").is_file())
    return d[-1] if d else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", default="")
    ap.add_argument("--levels", default="3,6,9")
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--v2", action="store_true", help="linear recipe v2 (shared fits of linear_cache.py)")
    ap.add_argument("--out", default=None, help="output stem (default results/read_noise_check)")
    a = ap.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = a.gpu
    import torch
    from scipy.ndimage import binary_erosion
    from ulbench.evaluate import _load_model
    from ulbench.registry import load_plugins
    from ulbench.zernike import build_basis
    load_plugins()
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    cfg = yaml.safe_load((HERE / "base.yaml").read_text())
    div = float(cfg.get("val_metric_divisor", 2.0e-7)); seed = int(cfg.get("seed", 42))
    zmf = float(cfg.get("zero_mag_flux", 3.9e10)); exps = float(cfg.get("exposure_time", 1e-3))
    dd = Path(cfg["data_dir"])
    cam = np.load(dd / cfg["cam_file"], mmap_mode="r"); mir = np.load(dd / cfg["mir_file"], mmap_mode="r")
    mask = np.load(dd / cfg["mask_file"]).astype(bool); e1 = binary_erosion(mask, iterations=1)
    basis = build_basis(mask, jmin=int(cfg["zernike_jmin"]), jmax=int(cfg["zernike_jmax"]), erode_px=int(cfg["zernike_erode_px"]))
    fold = a.fold
    tr, va = fold_split(cam.shape[0], 5, seed, fold); tr = np.sort(tr); va = np.sort(va)
    cam_tr = np.asarray(cam[tr], np.float32); cam_va = np.asarray(cam[va], np.float32)
    y_va = np.asarray(mir[va], np.float64) / div
    C = np.concatenate([basis.fit_coeffs(np.asarray(mir[tr[s:s + 2000]], np.float64) / div) for s in range(0, len(tr), 2000)])
    nm = lambda r: r * div * 1e9  # noqa: E731

    nets = {}

    def net(exp):
        if exp not in nets:
            rd = run_dir(exp, fold)
            if rd is None:
                return None
            c = yaml.safe_load((rd / "resolved_config.yaml").read_text())
            nets[exp] = _load_model(str(rd / "checkpoints" / "best.ckpt"), c).to(dev).eval().float()
        return nets[exp]

    def net_err(model, noisy, pad=6, batch=32):
        per = np.empty(len(noisy))
        with torch.no_grad():
            for s in range(0, len(noisy), batch):
                x = (np.log1p(noisy[s:s + batch]) / 10.0).astype(np.float32)
                x = np.pad(x, ((0, 0), (pad, pad), (pad, pad)), mode="reflect")
                o = model(torch.from_numpy(x[:, None]).to(dev))
                o = (o["map"] if isinstance(o, dict) else o).float().cpu().numpy()[:, 0, pad:-pad, pad:-pad]
                per[s:s + len(o)] = masked_rmse(o.astype(np.float64), y_va[s:s + len(o)], e1)
        return nm(per)

    fd_v2 = []

    def linear(L, feats, with_read, name=None):
        if a.v2:            # recipe v2: shared cache; the photon-only fit is the Table 1 fit of fold 0
            import linear_cache as lc
            if not fd_v2:
                fd_v2.append(lc.FoldData("primary", fold))
            fd = fd_v2[0]
            nf = ((lambda f, r: read_noise(add_photon_noise_batch(f, L, r, zmf, exps), r)) if with_read
                  else (lambda f, r: add_photon_noise_batch(f, L, r, zmf, exps)))
            fit = lc.fit(fd, "F", name, L, noise=f"read{SIGMA:g}" if with_read else "photon", noise_fn=nf,
                         feats_fn=None if name == "sqrt" else feats)
            return (lambda noisy: nm(masked_rmse(basis.expand(lc.coeffs(fit, noisy, name, feats_fn=feats)).astype(np.float64),
                                                 y_va, e1)), fit["alpha"])
        rng = np.random.default_rng(seed * 7919 + fold)
        noise = (lambda x: read_noise(add_photon_noise_batch(x, L, rng, zmf, exps), rng)) if with_read \
            else (lambda x: add_photon_noise_batch(x, L, rng, zmf, exps))
        sub = rng.permutation(len(cam_tr))[:3000]
        mean, V = build_pca(feats(noise(cam_tr[sub])).astype(np.float64), 500)
        mean = mean.astype(np.float32); V = V.astype(np.float32)
        Z = np.empty((len(cam_tr), V.shape[1]))
        for s in range(0, len(cam_tr), 2000):
            e = min(s + 2000, len(cam_tr))
            Z[s:e] = (feats(noise(cam_tr[s:e])) - mean) @ V
        zm, zs, cm, W, alpha, _ = ridge_fit(Z, C, rng, np.logspace(-3, 5, 17))
        return lambda noisy: nm(masked_rmse(basis.expand(((((feats(noisy) - mean) @ V) - zm) / zs) @ W + cm).astype(np.float64), y_va, e1)), alpha

    out = {}
    for L in [round(float(x), 2) for x in a.levels.split(",")]:
        t0 = time.time()
        photon = add_photon_noise_batch(cam_va, L, np.random.default_rng(20261019 + int(round(L * 10))), zmf, exps)
        withread = read_noise(photon, np.random.default_rng(20261022 + int(round(L * 10))))
        per = {}
        # photon-only regression check (must reproduce flux_matched_pair_5fold.json fold 0)
        lin_p, _ = linear(L, make_features("sqrt"), with_read=False, name="sqrt")
        per["photon_only/linear_sqrt"] = lin_p(photon)
        if net(PHOTON_TRAINED[L]) is not None:
            per[f"photon_only/{PHOTON_TRAINED[L]}"] = net_err(net(PHOTON_TRAINED[L]), photon)
        # read-noise frames
        lin_ga, a_ga = linear(L, ga_features(), with_read=True, name=f"ga{SIGMA:g}")
        lin_sq, a_sq = linear(L, make_features("sqrt"), with_read=True, name="sqrt")
        per["read/linear_GA"] = lin_ga(withread)
        per["read/linear_sqrt"] = lin_sq(withread)
        for tag, exp in (("read/net_read_trained", READ_TRAINED[L]), ("read/net_photon_trained", PHOTON_TRAINED[L]),
                         ("read/range_trained_e021", "e021")):
            m = net(exp)
            if m is not None:
                per[tag] = net_err(m, withread)
        row = {k: float(v.mean()) for k, v in per.items()}
        row["alpha_GA"] = float(a_ga); row["alpha_sqrt"] = float(a_sq)
        best_lin = min(("read/linear_GA", "read/linear_sqrt"), key=lambda k: row[k])
        row["best_linear"] = best_lin
        if "read/net_read_trained" in per:
            d = per[best_lin] - per["read/net_read_trained"]
            row["ratio_best_linear_over_read_trained_net"] = row[best_lin] / row["read/net_read_trained"]
            row["paired_diff_nm"] = [float(d.mean()), float(d.std(ddof=1) / np.sqrt(len(d)))]
            row["frac_frames_net_better"] = float((d > 0).mean())
        out[str(L)] = row
        log(f"m={L}: " + ", ".join(f"{k}={v:.4g}" for k, v in row.items() if isinstance(v, float)) + f" ({time.time()-t0:.0f}s)")

    outp = Path(a.out) if a.out else R / "read_noise_check"
    outp.with_suffix(".json").write_text(json.dumps(out, indent=1))
    md = ["# Detector-noise check — photon + 1 e⁻ read noise, fold 0 (RESULTS §8az, item 4)", "",
          "Masked RMSE over the eroded pupil, nm, on one shared noise draw per magnitude. `verify_read_noise.py`.", "",
          "| m | photon-only: linear √I | photon-only: flux-matched net | read: linear GA | read: linear √I | read: net trained with read noise | read: net trained photon-only | read: range-trained net | best linear / read-trained net | frames net better |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    g = lambda r, k: f"{r[k]:.3f}" if k in r else "—"  # noqa: E731
    for L, r in out.items():
        md.append(f"| {float(L):g} | {g(r,'photon_only/linear_sqrt')} | {g(r, 'photon_only/' + PHOTON_TRAINED[float(L)])} | "
                  f"{g(r,'read/linear_GA')} | {g(r,'read/linear_sqrt')} | {g(r,'read/net_read_trained')} | {g(r,'read/net_photon_trained')} | "
                  f"{g(r,'read/range_trained_e021')} | {g(r,'ratio_best_linear_over_read_trained_net')} | {g(r,'frac_frames_net_better')} |")
    outp.with_suffix(".md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
