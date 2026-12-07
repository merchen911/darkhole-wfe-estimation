#!/usr/bin/env python
"""Tolerance to a flux error, second configuration (RESULTS §8aw).

A flux-matched estimator is fitted or trained at one magnitude m0. A deployed instrument knows its
flux only approximately, so how much does each estimator lose when the frames arrive at m0 + δ?

For m0 in {3, 6}, on the independent set g05 (2,000 wavefronts) with test noise drawn once per
magnitude (same seed recipe as run_kasi_independent.py, so the m0 frames are identical to those
scored there):
  * linear  — fold 0's flux-matched PCA(500)->ridge on sqrt(I), fitted at m0 with exactly the
              random stream of run_kasi_independent.py / run_crossover_scan.py, applied at m0 + δ
  * the flux-matched network trained at m0 (e047 for 3, e048 for 6), fold 0
  * the noise-range network e041 fold 0 (trained on m ~ U(3, 10); no flux to mismatch)
Errors: masked RMSE over the eroded pupil, nm.

Usage:  python -B analysis/run_flux_mismatch.py [--gpu 0]  ->  results/kasi/flux_mismatch_g05.{json,md}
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

HERE = Path(__file__).resolve().parents[1]
from run_baselines import log, fold_split, add_photon_noise_batch, build_pca, ridge_fit, masked_rmse  # noqa: E402
from run_linear_matched_fit import make_features  # noqa: E402
from run_kasi_independent import load, test_noise_rng, SEED, DIV, ZMF, EXPS  # noqa: E402

DELTAS = [-0.5, -0.2, -0.1, 0.0, 0.1, 0.2, 0.5]
NETS = {3.0: "e047", 6.0: "e048"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--train-dir", default=str(HERE / "data_kasi" / "g00"))
    ap.add_argument("--test-dir", default=str(HERE / "data_kasi" / "g05"))
    ap.add_argument("--v2", action="store_true", help="linear recipe v2: the shared fit of linear_cache.py")
    ap.add_argument("--fold", type=int, default=0, help="fold of the training split and of every estimator (2026-12-01: "
                    "folds 1-4 added so the figure can show five-fold means)")
    ap.add_argument("--out", default=str(HERE / "results" / "kasi" / "flux_mismatch_g05"))
    a = ap.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = str(a.gpu)
    import torch
    import yaml
    from scipy.ndimage import binary_erosion
    from ulbench.evaluate import _load_model
    from ulbench.registry import load_plugins
    from ulbench.zernike import build_basis
    load_plugins()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    feats = make_features("sqrt")

    cam, mir, mask = load(a.train_dir)
    tcam, tmir, _ = load(a.test_dir)
    e1 = binary_erosion(mask, iterations=1)
    basis = build_basis(mask, jmin=4, jmax=36, erode_px=1)
    fold = a.fold
    tr, _ = fold_split(cam.shape[0], 5, SEED, fold)
    tr = np.sort(tr)
    cam_tr = np.asarray(cam[tr], np.float32)
    C_train = np.concatenate([basis.fit_coeffs(np.asarray(mir[tr[s:s + 2000]], np.float64) / DIV)
                              for s in range(0, len(tr), 2000)], axis=0)
    cam_te = np.asarray(tcam, np.float32); y_te = np.asarray(tmir, np.float64) / DIV
    H = cam_te.shape[1]; P = ((H + 31) // 32) * 32; pb = (P - H) // 2

    def net(exp):
        rd = sorted((HERE / "results" / "runs").glob(f"{exp}-f{fold:02d}-*"))[-1]
        cfg = yaml.safe_load((rd / "resolved_config.yaml").read_text())
        return _load_model(str(rd / "checkpoints" / "best.ckpt"), cfg).to(dev).eval()

    def net_err(model, noisy):
        per = np.empty(len(noisy))
        with torch.no_grad():
            for s in range(0, len(noisy), 64):
                x = (np.log1p(noisy[s:s + 64]) / 10.0).astype(np.float32)
                x = np.pad(x, ((0, 0), (pb, P - H - pb), (pb, P - H - pb)), mode="reflect")
                o = model(torch.from_numpy(x[:, None]).to(dev))
                o = (o["map"] if isinstance(o, dict) else o).float().cpu().numpy()[:, 0, pb:pb + H, pb:pb + H]
                per[s:s + len(o)] = masked_rmse(o.astype(np.float64), y_te[s:s + len(o)], e1)
        return per * DIV * 1e9

    e041 = net("e041")
    res = {}
    for m0, fm_exp in NETS.items():
        t0 = time.time()
        if a.v2:
            import linear_cache as lc
            tag = Path(a.train_dir).name
            fit_v2 = lc.load(tag, fold, "F", "sqrt", m0) or lc.fit(lc.FoldData(tag, fold), "F", "sqrt", m0)
            log(f"m0={m0}: linear v2 k={fit_v2['k']}, alpha={fit_v2['alpha']:g}")
        else:
            rng = np.random.default_rng(SEED * 7919 + fold)          # run_crossover_scan.py's stream
            sub = rng.permutation(len(cam_tr))[:3000]
            mean_feat, V = build_pca(feats(add_photon_noise_batch(cam_tr[sub], m0, rng, ZMF, EXPS)).astype(np.float64), 500)
            mean_feat = mean_feat.astype(np.float32); V = V.astype(np.float32)
            Z = np.empty((len(cam_tr), V.shape[1]))
            for s in range(0, len(cam_tr), 2000):
                e = min(s + 2000, len(cam_tr))
                Z[s:e] = (feats(add_photon_noise_batch(cam_tr[s:e], m0, rng, ZMF, EXPS)) - mean_feat) @ V
            zmean, zstd, cmean, Wr, alpha, _ = ridge_fit(Z, C_train, rng, np.logspace(-3, 5, 17))
            del Z
        fm = net(fm_exp)
        rows = {}
        for d in DELTAS:
            L = round(m0 + d, 2)
            noisy = add_photon_noise_batch(cam_te, L, test_noise_rng(L), ZMF, EXPS)
            if a.v2:
                pred = basis.expand(lc.coeffs(fit_v2, noisy, "sqrt")).astype(np.float64)
            else:
                proj = (feats(noisy) - mean_feat) @ V
                pred = basis.expand(((proj - zmean) / zstd) @ Wr + cmean).astype(np.float64)
            lin = masked_rmse(pred, y_te, e1) * DIV * 1e9
            rows[str(d)] = {"m": L, "linear_fit_at_m0": float(lin.mean()),
                            f"{fm_exp}_trained_at_m0": float(net_err(fm, noisy).mean()),
                            "e041_noise_range": float(net_err(e041, noisy).mean())}
            log(f"m0={m0} δ={d:+.1f}: " + ", ".join(f"{k}={v:.3f}" for k, v in rows[str(d)].items()))
        res[str(m0)] = rows
        log(f"m0={m0} done ({time.time()-t0:.0f}s)")
    out = Path(a.out)
    out.with_suffix(".json").write_text(json.dumps(res, indent=1))
    md = [f"# Tolerance to a flux error — second configuration, independent set g05, fold {fold}", "",
          "Each flux-matched estimator is fitted/trained at m0 and applied to frames at m0 + δ; the noise-range network "
          "e041 needs no flux. Masked RMSE, eroded pupil, nm. `run_flux_mismatch.py`, RESULTS §8aw.", ""]
    for m0, rows in res.items():
        fm_exp = NETS[float(m0)]
        md += [f"## m0 = {float(m0):g}", "", f"| δ (mag) | m | linear fitted at m0 | {fm_exp} trained at m0 | e041 (U(3,10)) |",
               "|---|---|---|---|---|"]
        for d, r in rows.items():
            md.append(f"| {float(d):+.1f} | {r['m']:g} | {r['linear_fit_at_m0']:.3f} | {r[f'{fm_exp}_trained_at_m0']:.3f} | "
                      f"{r['e041_noise_range']:.3f} |")
        md.append("")
    out.with_suffix(".md").write_text("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
