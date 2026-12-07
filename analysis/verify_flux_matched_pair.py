#!/usr/bin/env python
"""Paired check of the flux-matched networks (RESULTS §8av).

e044 (trained at m = 3 only) and e045 (m = 6 only) were scored by the training harness on
its own noise realisations, while the linear estimator's numbers come from
`run_crossover_scan.py`, which draws its own. This script removes both differences: for
fold 0 it draws ONE set of noisy validation frames per magnitude and scores, on exactly
those frames,

  * the flux-matched linear estimator (PCA(500) -> ridge on sqrt(I), refit here exactly as
    in `run_crossover_scan.py`),
  * the noise-range network e021-f00 (trained on m ~ U(3, 10)),
  * the flux-matched network for that magnitude (e044-f00 at m = 3, e045-f00 at m = 6).

The noise path (`add_photon_noise_batch`) and the metric (`masked_rmse`, eroded pupil) are
the linear side's code, not the harness's `evaluate.py`; the harness is used only to load
checkpoints. e021-f00 reproducing its harness numbers (1.882 nm at m = 3, 2.932 at m = 6)
is the check that the network input/target handling here is right.

Usage:  python -B analysis/verify_flux_matched_pair.py [--gpu 0] [--levels 3,6]
        -> results/flux_matched_pair.{json,md}
"""
from __future__ import annotations
import sys as _sys
from pathlib import Path as _Path
_ROOT = _Path(__file__).resolve().parents[1]          # the repository root (README.md, "Layout")
_sys.path[:0] = [str(_ROOT / _d) for _d in ('linear', 'analysis', 'figures')] + [str(_ROOT)]   # code folders importable by name

import argparse
import glob
import json
import time
from pathlib import Path

import numpy as np
import yaml

HERE = Path(__file__).resolve().parents[1]
R = HERE / "results"

from run_baselines import (  # noqa: E402
    log, fold_split, add_photon_noise_batch, build_pca, ridge_fit, masked_rmse,
)
from run_linear_matched_fit import make_features  # noqa: E402

FLUX_MATCHED = {3.0: "e044", 4.5: "e049", 6.0: "e045", 9.0: "e046", 10.0: "e050"}   # 4.5, 10: RESULTS §8az item 3


def run_dir(exp, fold=0):
    d = sorted(glob.glob(str(R / "runs" / f"{exp}-f{fold:02d}-*")))
    if not d:
        raise SystemExit(f"no run directory for {exp}-f{fold:02d}")
    return Path(d[-1])


def load_net(exp, cfg, device, fold=0):
    import torch
    from ulbench.evaluate import _load_model
    m = _load_model(str(run_dir(exp, fold) / "checkpoints" / "best.ckpt"), cfg)
    return m.to(device).eval().float()


def net_predict(model, noisy, device, pad=6, batch=32):
    """noisy [B,180,180] photons -> predicted map [B,180,180] in target units (map / divisor)."""
    import torch
    out = np.empty(noisy.shape, dtype=np.float64)
    with torch.no_grad():
        for s in range(0, len(noisy), batch):
            x = (np.log1p(noisy[s:s + batch]) / 10.0).astype(np.float32)        # log1p_div10
            x = np.pad(x, ((0, 0), (pad, pad), (pad, pad)), mode="reflect")    # 180 -> 192
            y = model(torch.from_numpy(x[:, None]).to(device))
            if isinstance(y, dict):
                y = y["map"]
            y = y.float().cpu().numpy()[:, 0, pad:-pad, pad:-pad]
            out[s:s + batch] = y
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--levels", default="3,6")
    ap.add_argument("--folds", default="0", help="comma list; 0,1,2,3,4 for all five (§8aw)")
    ap.add_argument("--out", default="flux_matched_pair")
    ap.add_argument("--pca-k", type=int, default=500)
    ap.add_argument("--pca-fit", type=int, default=3000)
    ap.add_argument("--chunk", type=int, default=2000)
    a = ap.parse_args()
    import os
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", a.gpu)
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"

    from ulbench.zernike import build_basis
    from scipy.ndimage import binary_erosion

    cfg = yaml.safe_load((HERE / "base.yaml").read_text())
    run_cfg = yaml.safe_load((run_dir("e044") / "resolved_config.yaml").read_text())
    divisor = float(cfg.get("val_metric_divisor", 2.0e-7))
    seed = int(cfg.get("seed", 42))
    dd = Path(cfg["data_dir"])
    zmf = float(cfg.get("zero_mag_flux", 3.9e10))
    exps = float(cfg.get("exposure_time", 1e-3))
    feats = make_features("sqrt")

    cam = np.load(dd / cfg["cam_file"], mmap_mode="r")
    mir = np.load(dd / cfg["mir_file"], mmap_mode="r")
    mask_full = np.load(dd / cfg["mask_file"]).astype(bool)
    mask_e1 = binary_erosion(mask_full, iterations=1)
    basis = build_basis(mask_full, jmin=int(cfg["zernike_jmin"]),
                        jmax=int(cfg["zernike_jmax"]), erode_px=int(cfg["zernike_erode_px"]))

    results = {}
    for fold in [int(f) for f in a.folds.split(",")]:
        tr, va_ = fold_split(cam.shape[0], 5, seed, fold)
        tr = np.sort(tr); va = np.sort(va_)
        cam_tr = np.asarray(cam[tr], dtype=np.float32)
        cam_va = np.asarray(cam[va], dtype=np.float32)
        y_va = np.asarray(mir[va], dtype=np.float64) / divisor
        C_train = np.concatenate([basis.fit_coeffs(np.asarray(mir[tr[s:s + 2000]], np.float64) / divisor)
                                  for s in range(0, len(tr), 2000)], axis=0)
        nm = lambda se: float(se) * divisor * 1e9  # noqa: E731

        nets = {"e021": load_net("e021", run_cfg, device, fold)}
        for L in [round(float(x), 2) for x in a.levels.split(",")]:
            t0 = time.time()
            # one validation noise draw per level, shared by every estimator
            rng_va = np.random.default_rng(20261019 + int(round(L * 10)))
            noisy_va = add_photon_noise_batch(cam_va, L, rng_va, zmf, exps)

            # flux-matched linear, fitted exactly as run_crossover_scan.py does
            rng = np.random.default_rng(seed * 7919 + fold)
            sub = rng.permutation(len(cam_tr))[:a.pca_fit]
            mean_feat, V = build_pca(feats(add_photon_noise_batch(cam_tr[sub], L, rng, zmf, exps))
                                     .astype(np.float64), min(a.pca_k, len(sub) - 1))
            mean_feat = mean_feat.astype(np.float32); V = V.astype(np.float32)
            Z = np.empty((len(cam_tr), V.shape[1]))
            for s in range(0, len(cam_tr), a.chunk):
                e = min(s + a.chunk, len(cam_tr))
                Z[s:e] = (feats(add_photon_noise_batch(cam_tr[s:e], L, rng, zmf, exps)) - mean_feat) @ V
            zmean, zstd, cmean, Wr, alpha, _ = ridge_fit(Z, C_train, rng, np.logspace(-3, 5, 17))
            del Z
            proj = (feats(noisy_va) - mean_feat) @ V
            pred_lin = basis.expand(((proj - zmean) / zstd) @ Wr + cmean).astype(np.float64)
            r_lin = masked_rmse(pred_lin, y_va, mask_e1)

            row = {"photons": float(zmf * 10 ** (-0.4 * L) * exps), "linear_nm": nm(r_lin.mean())}
            per = {"linear": r_lin}
            for exp in ("e021", FLUX_MATCHED.get(L)):
                if exp is None:
                    continue
                if exp not in nets:
                    nets[exp] = load_net(exp, run_cfg, device, fold)
                r = masked_rmse(net_predict(nets[exp], noisy_va, device), y_va, mask_e1)
                row[f"{exp}_nm"] = nm(r.mean()); per[exp] = r
            fm = FLUX_MATCHED.get(L)
            row["linear_over_e021"] = row["linear_nm"] / row["e021_nm"]
            if fm:
                row[f"linear_over_{fm}"] = row["linear_nm"] / row[f"{fm}_nm"]
                d = (per["linear"] - per[fm]) * divisor * 1e9                 # paired, per sample
                row[f"paired_diff_linear_minus_{fm}_nm"] = float(d.mean())
                row[f"paired_diff_se_nm"] = float(d.std(ddof=1) / np.sqrt(len(d)))
                row[f"frac_samples_{fm}_better"] = float((d > 0).mean())
            row['per_sample'] = {k: (v * divisor * 1e9).tolist() for k, v in per.items()}
            results[f"{fold}:{L}"] = row
            log(f"fold {fold} m={L}: " + ", ".join(f"{k}={v:.4g}" for k, v in row.items() if not isinstance(v, dict)) + f" ({time.time()-t0:.0f}s)")

    stem = R / a.out
    (stem.with_suffix(".json")).write_text(json.dumps(results))
    levels = sorted({float(k.split(":")[1]) for k in results})
    folds = sorted({int(k.split(":")[0]) for k in results})
    lines = [f"# Flux-matched networks vs the flux-matched linear estimator (paired, folds {folds})", "",
             "Per fold, one validation noise draw per magnitude shared by all estimators; linear-side noise "
             "path and metric (masked RMSE, eroded pupil). Means over folds ± fold sd; the paired difference "
             "pools every validation frame of every fold. `verify_flux_matched_pair.py`, RESULTS §8aw.", "",
             "| m | photons | linear [nm] | e021 U(3,10) [nm] | flux-matched [nm] | linear / e021 | "
             "linear / flux-matched | e021 / flux-matched | paired diff linear − fm ± SE [nm] | frames fm better |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    summary = {}
    for L in levels:
        fm = FLUX_MATCHED.get(L)
        rows = [results[f"{f}:{L}"] for f in folds]
        g = lambda key: np.array([r[key] for r in rows])  # noqa: E731
        lin, e21 = g("linear_nm"), g("e021_nm")
        s = {"photons": rows[0]["photons"], "linear": [lin.mean(), lin.std(ddof=1) if len(lin) > 1 else 0.0],
             "e021": [e21.mean(), e21.std(ddof=1) if len(e21) > 1 else 0.0]}
        if fm:
            f_ = g(f"{fm}_nm")
            d = np.concatenate([np.array(r["per_sample"]["linear"]) - np.array(r["per_sample"][fm]) for r in rows])
            s.update(fm=fm, flux_matched=[f_.mean(), f_.std(ddof=1) if len(f_) > 1 else 0.0],
                     paired=[float(d.mean()), float(d.std(ddof=1) / np.sqrt(len(d)))],
                     frac_fm_better=float((d > 0).mean()),
                     per_fold_lin_over_fm=(lin / f_).tolist())
        summary[str(L)] = {k: (list(map(float, v)) if isinstance(v, (list, np.ndarray)) else v) for k, v in s.items()}
        pm = lambda v: f"{v[0]:.3f} ± {v[1]:.3f}"  # noqa: E731
        lines.append(f"| {L:g} | {s['photons']:.2e} | {pm(s['linear'])} | {pm(s['e021'])} | "
                     + (f"{pm(s['flux_matched'])} ({fm}) | " if fm else "— | ")
                     + f"{s['linear'][0] / s['e021'][0]:.3f} | "
                     + (f"{s['linear'][0] / s['flux_matched'][0]:.3f} | {s['e021'][0] / s['flux_matched'][0]:.3f} | "
                        f"{s['paired'][0]:+.3f} ± {s['paired'][1]:.3f} | {s['frac_fm_better']:.3f} |" if fm else "— | — | — | — |"))
    (stem.parent / (stem.name + "_summary.json")).write_text(json.dumps(summary, indent=1))
    (stem.with_suffix(".md")).write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    log(f"wrote {stem}.{{json,md}}")

if __name__ == "__main__":
    main()
