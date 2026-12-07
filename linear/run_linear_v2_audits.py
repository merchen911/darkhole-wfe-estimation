#!/usr/bin/env python
"""The two normalisation audits of 2026-10-22 (audit_norm_mismatch.py, audit_norm_mixed.py), with the linear
reconstructor of recipe v2 (`linear_cache.py`). CPU only.

1. mismatch: secondary dataset g00, fold 0, F-linear fitted at m0 = 3 and 6, applied on the independent set g05
   at m0 + δ (δ in ±0.2; test noise test_noise_rng of run_kasi_independent.py, as run_flux_mismatch.py):
     U  √I/10                         (the F-linear of the paper; the cached fit)
     N  √(I/ΣI · N(m0))/10            (each frame divided by its own total, rescaled to m0's photon budget)
   -> results/audit/norm_mismatch_v2.json  {"rows": {m0: {"U": {δ: nm}, "N": {δ: nm}}}}
2. mixed: primary dataset, fold 0, one map across m ~ U(3, 10):
     B  √(I/ΣI · 10⁶)                 (each frame divided by its own total)
     C  log(1 + I)/10                  (R-linear; the cached fit)
   scored at m = 3, 4.5, 6, 9, 10 on the shared validation noise draw.
   -> results/audit/norm_mixed_v2.json

    python -B linear/run_linear_v2_audits.py [--only mismatch|mixed]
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
from run_baselines import log, add_photon_noise_batch, masked_rmse, photons_per_frame  # noqa: E402
from run_kasi_independent import load, test_noise_rng, DIV, ZMF, EXPS  # noqa: E402
import linear_cache as lc  # noqa: E402

DELTAS = [-0.2, -0.1, 0.0, 0.1, 0.2]
LEVELS = [3.0, 4.5, 6.0, 9.0, 10.0]


def feats_norm_m0(n0):
    def f(x):
        x = np.maximum(np.asarray(x, np.float64), 0.0).reshape(len(x), -1)
        return (np.sqrt(x / x.sum(1, keepdims=True) * n0) / 10.0).astype(np.float32)
    return f


def feats_norm_mixed(x):
    return np.sqrt(x / x.reshape(len(x), -1).sum(1)[:, None, None] * 1e6).reshape(len(x), -1).astype(np.float32)


def mismatch(fold=0):
    from scipy.ndimage import binary_erosion
    fd = lc.FoldData("g00", fold)
    tcam, tmir, _ = load(HERE / "data_kasi" / "g05")
    cam_te = np.asarray(tcam, np.float32); y_te = np.asarray(tmir, np.float64) / DIV
    e1 = binary_erosion(np.load(HERE / "data_kasi" / "g05" / "mask.npy").astype(bool), iterations=1)
    assert np.array_equal(e1, fd.mask_e1)
    rows = {}
    for m0 in (3.0, 6.0):
        n0 = float(photons_per_frame(np.array([m0]), ZMF, EXPS)[0])
        fN = feats_norm_m0(n0)
        fits = {"U": (lc.fit(fd, "F", "sqrt", m0), None),
                "N": (lc.fit(fd, "F", "sqrtnormN", m0, feats_fn=fN), fN)}
        rows[str(m0)] = {}
        for kind, (fit, ff) in fits.items():
            row = {}
            for d in DELTAS:
                L = round(m0 + d, 2)
                noisy = add_photon_noise_batch(cam_te, L, test_noise_rng(L), ZMF, EXPS)
                pred = fd.basis.expand(lc.coeffs(fit, noisy, "sqrt" if kind == "U" else "sqrtnormN", feats_fn=ff))
                row[f"{d:.1f}"] = float(masked_rmse(pred.astype(np.float64), y_te, e1).mean() * DIV * 1e9)
            rows[str(m0)][kind] = row
            log(f"mismatch m0={m0:g} {kind}: k={fit['k']}, alpha={fit['alpha']:g}: "
                + ", ".join(f"δ={d}: {v:.3f}" for d, v in row.items()))
    out = R / "audit" / ("norm_mismatch_v2.json" if fold == 0 else f"norm_mismatch_v2_f{fold}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"recipe": "v2", "fold": fold, "rows": rows}, indent=1))
    log(f"wrote {out}")


def mixed():
    fd = lc.FoldData("primary", 0)
    fits = {"B_sqrt_norm": (lc.fit(fd, "R", "sqrtnormR", feats_fn=feats_norm_mixed), "sqrtnormR", feats_norm_mixed),
            "C_log1p": (lc.fit(fd, "R", "log1p"), "log1p", None)}
    out = {}
    for name, (fit, label, ff) in fits.items():
        out[name] = {"k": fit["k"], "alpha": fit["alpha"],
                     "rmse_nm": {str(L): float(masked_rmse(fd.basis.expand(lc.coeffs(fit, fd.val_noisy(L), label, feats_fn=ff)),
                                                           fd.y_va, fd.mask_e1).mean() * fd.to_nm) for L in LEVELS}}
        log(f"mixed {name}: k={fit['k']}, alpha={fit['alpha']:g}: "
            + ", ".join(f"m={L}: {v:.3f}" for L, v in out[name]["rmse_nm"].items()))
    p = R / "audit" / "norm_mixed_v2.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({"recipe": "v2", "fold": 0, **out}, indent=1))
    log(f"wrote {p}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default=None, choices=[None, "mismatch", "mixed"])
    ap.add_argument("--fold", type=int, default=0, help="fold of the mismatch audit (2026-12-01: folds 1-4 added)")
    a = ap.parse_args()
    if a.only in (None, "mismatch"):
        mismatch(a.fold)
    if a.only in (None, "mixed"):
        mixed()
