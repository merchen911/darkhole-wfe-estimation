#!/usr/bin/env python
"""Shared cache of linear-reconstructor fits, recipe v2 (`linear_recipe.py`; RESULTS §8dr).

Every linear result in the manuscript comes from these fits, so a (dataset, fold, magnitude, features) fit
is computed once and read by every script. A fit is stored as its affine map,
    coefficients (tensor scale) = features(noisy frame) @ M + b,
with M [d, 33] and b [33] in float64, plus the chosen rank k, penalty alpha and inner-holdout RMSE.

Conventions (fixed here, used by every script):
- Training rng: F-linear (fixed magnitude m) default_rng([seed, fold, round(10 m), 2]); R-linear (magnitude
  drawn uniformly in 3-10 per frame and draw) default_rng([seed, fold, 999, 2]). Other noise models add their
  name to the file name only; the rng stream is the same.
- K = 4 noise draws per training frame; K = 1 at magnitude 0 (no noise).
- Validation frames are scored with ONE noise draw per (dataset, fold, magnitude), shared by every estimator
  and script: default_rng(20261019 + round(10 m)) over the whole validation fold, as in Table 1.

Files: results/linear_v2_fits/<dataset>/<protocol>_<features>_<noise>_f<fold>_m<level>.npz
(protocol F: m is the fit magnitude; protocol R: m is written "range").

CLI (build fits; skips those already present; one process loads each fold once):
    python -B linear/linear_cache.py --dataset primary --protocol F --features sqrt --folds 0 --levels 3:10:0.1
    python -B linear/linear_cache.py --dataset primary --protocol R --features log1p --folds 0,1,2,3,4
    python -B linear/linear_cache.py ... --shard 1/3        (every third job, for parallel processes)
Parallel processes may also be given the same job list: each job is claimed with a lock file
(<fit>.npz.lock, removed when the fit is saved; a crash leaves it behind, delete it before rerunning).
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
FITS = R / "linear_v2_fits"
RECIPE = "v2"

from run_baselines import log, fold_split, add_photon_noise_batch, masked_rmse  # noqa: E402
from run_linear_matched_fit import make_features  # noqa: E402
import linear_recipe  # noqa: E402

VAL_SEED = 20261019
R_LO, R_HI = 3.0, 10.0


def data_dir(tag):
    cfg = yaml.safe_load((HERE / "base.yaml").read_text())
    return Path(cfg["data_dir"]) if tag == "primary" else HERE / "data_kasi" / tag


def lvl(L):
    return round(float(L), 2)


def key(tag, fold, protocol, features, level=None, noise="photon"):
    m = "range" if protocol == "R" else f"{lvl(level):.1f}"
    return f"{tag}/{protocol}_{features}_{noise}_f{fold}_m{m}"


def path(*a, **kw):
    return FITS / (key(*a, **kw) + ".npz")


class FoldData:
    """One dataset fold: clean training and validation frames, target coefficients, basis, constants."""

    def __init__(self, tag, fold):
        from ulbench.zernike import build_basis
        from scipy.ndimage import binary_erosion
        cfg = yaml.safe_load((HERE / "base.yaml").read_text())
        self.tag, self.fold = tag, fold
        self.divisor = float(cfg.get("val_metric_divisor", 2.0e-7)); self.seed = int(cfg.get("seed", 42))
        self.zmf = float(cfg.get("zero_mag_flux", 3.9e10)); self.exps = float(cfg.get("exposure_time", 1e-3))
        self.to_nm = self.divisor * 1e9
        dd = data_dir(tag)
        cam = np.load(dd / cfg["cam_file"], mmap_mode="r"); mir = np.load(dd / cfg["mir_file"], mmap_mode="r")
        mask_full = np.load(dd / cfg["mask_file"]).astype(bool)
        self.mask_e1 = binary_erosion(mask_full, iterations=1)
        self.basis = build_basis(mask_full, jmin=int(cfg["zernike_jmin"]), jmax=int(cfg["zernike_jmax"]),
                                 erode_px=int(cfg["zernike_erode_px"]))
        tr, va_ = fold_split(cam.shape[0], 5, self.seed, fold)
        self.tr, self.va = np.sort(tr), np.sort(va_)
        self._cam, self._mir = cam, mir
        self.cam_va = np.asarray(cam[self.va], np.float32)
        self.y_va = np.asarray(mir[self.va], np.float64) / self.divisor
        self._train = None
        self._val = {}

    def _load_train(self):       # training frames and targets, loaded only when a fit is needed
        if self._train is None:
            cam_tr = np.asarray(self._cam[self.tr], np.float32)
            C = np.concatenate([self.basis.fit_coeffs(np.asarray(self._mir[self.tr[s:s + 2000]], np.float64) / self.divisor)
                                for s in range(0, len(self.tr), 2000)], axis=0)
            self._train = (cam_tr, C)
        return self._train

    @property
    def cam_tr(self):
        return self._load_train()[0]

    @property
    def C_train(self):
        return self._load_train()[1]

    def noise_fn(self, protocol, level=None, noise="photon"):
        zmf, exps = self.zmf, self.exps
        if noise != "photon":
            raise ValueError(f"noise model {noise!r}: give the caller's own noise_fn to fit()")
        if protocol == "R":
            return lambda f, r: add_photon_noise_batch(f, r.uniform(R_LO, R_HI, size=len(f)), r, zmf, exps)
        L = lvl(level)
        return lambda f, r: add_photon_noise_batch(f, L, r, zmf, exps)

    def val_noisy(self, L):
        """The single validation noise draw at magnitude L (0 = clean), shared by every estimator."""
        L = lvl(L)
        if L not in self._val:
            self._val[L] = add_photon_noise_batch(self.cam_va, L, np.random.default_rng(VAL_SEED + int(round(L * 10))),
                                                  self.zmf, self.exps)
        return self._val[L]

    def score(self, fit, noisy, features):
        """Per-frame map RMSE (nm) over the eroded pupil."""
        return masked_rmse(self.basis.expand(coeffs(fit, noisy, features)), self.y_va, self.mask_e1) * self.to_nm


def coeffs(fit, noisy, features, chunk=2000, feats_fn=None):
    feats = feats_fn or make_features(features)
    return np.concatenate([feats(noisy[s:s + chunk]).astype(np.float64) @ fit["M"] + fit["b"]
                           for s in range(0, len(noisy), chunk)], axis=0)


def load(tag, fold, protocol, features, level=None, noise="photon"):
    p = path(tag, fold, protocol, features, level, noise=noise)
    if not p.exists():
        return None
    z = np.load(p, allow_pickle=False)
    out = {k: z[k] for k in ("M", "b")}
    out.update(json.loads(str(z["meta"])))
    return out


def fit(fd, protocol, features, level=None, noise="photon", noise_fn=None, K=None, rng_tag=None, feats_fn=None,
        device=None):
    """Fit (or load) one linear reconstructor on FoldData fd; saves it to the cache.
    A noise model other than "photon" needs its noise_fn; features not known to make_features need feats_fn
    (the name is then only the file-name label, and the caller passes the same feats_fn to coeffs)."""
    got = load(fd.tag, fd.fold, protocol, features, level, noise=noise)
    if got is not None:
        return got
    device = device or os.environ.get("LC_DEVICE") or None      # LC_DEVICE=cuda:0: scripts that call fit() use the GPU
    t0 = time.time()
    if protocol == "R":
        rng = np.random.default_rng([fd.seed, fd.fold, 999, 2])
    else:
        rng = np.random.default_rng([fd.seed, fd.fold, int(round(lvl(level) * 10)), 2] + ([] if rng_tag is None else [rng_tag]))
    if K is None:
        K = 1 if (protocol == "F" and lvl(level) <= 0) else linear_recipe.K_DRAWS
    nf = noise_fn or fd.noise_fn(protocol, level, noise)
    pred = linear_recipe.fit(fd.cam_tr, fd.C_train, nf, feats_fn or make_features(features), rng, K=K, log=log,
                             device=device)
    M, b = pred.affine()
    meta = {"recipe": RECIPE, "dataset": fd.tag, "fold": fd.fold, "protocol": protocol, "features": features,
            "level": None if protocol == "R" else lvl(level), "noise": noise, "K": K, "k": int(pred.k),
            "alpha": float(pred.alpha), "holdout_rmse": float(pred.holdout_rmse), "n_train": int(len(fd.cam_tr)),
            "k_grid": list(linear_recipe.K_GRID), "alpha_grid": [float(a) for a in linear_recipe.ALPHA_GRID],
            "seconds": round(time.time() - t0, 1), "rng_tag": rng_tag, "device": device or "cpu",
            "grid_ks": None if pred.grid_ks is None else [int(x) for x in pred.grid_ks],
            "grid_rmse": None if pred.grid_rmse is None else np.asarray(pred.grid_rmse).tolist()}
    p = path(fd.tag, fd.fold, protocol, features, level, noise=noise)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + f".tmp{os.getpid()}.npz")
    np.savez(tmp, M=M, b=b, meta=json.dumps(meta))
    os.replace(tmp, p)
    out = {"M": M, "b": b}; out.update(meta)
    return out


def parse_levels(spec):
    if ":" in spec:
        lo, hi, st = (float(x) for x in spec.split(":"))
        return [lvl(x) for x in np.arange(lo, hi + 1e-9, st)]
    return [lvl(x) for x in spec.split(",")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="primary")
    ap.add_argument("--protocol", default="F", choices=["F", "R"])
    ap.add_argument("--features", default="sqrt")
    ap.add_argument("--folds", default="0,1,2,3,4")
    ap.add_argument("--levels", default="3,4.5,6,9,10", help="comma list or lo:hi:step (F only)")
    ap.add_argument("--shard", default="0/1", help="i/N: this process takes every N-th job starting at i")
    ap.add_argument("--score", action="store_true", help="also log the validation RMSE of each fit")
    ap.add_argument("--device", default=None, help="torch device for steps 2-5 of the fit, e.g. cuda:0 (default CPU)")
    a = ap.parse_args()
    folds = [int(f) for f in a.folds.split(",")]
    levels = [None] if a.protocol == "R" else parse_levels(a.levels)
    jobs = [(f, L) for f in folds for L in levels]
    i, N = (int(x) for x in a.shard.split("/"))
    jobs = jobs[i::N]
    todo = [(f, L) for f, L in jobs if not path(a.dataset, f, a.protocol, a.features, L).exists()]
    log(f"linear_cache: {a.dataset} {a.protocol} {a.features}: {len(jobs)} jobs in shard {a.shard}, {len(todo)} to fit")
    fd = None
    for f, L in todo:
        p = path(a.dataset, f, a.protocol, a.features, L)
        lock = p.with_name(p.name + ".lock")
        if p.exists():
            continue
        p.parent.mkdir(parents=True, exist_ok=True)
        try:                     # claim the job, so parallel processes with overlapping job lists do not repeat it
            fdl = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(fdl, f"{os.getpid()} {a.device or 'cpu'}\n".encode()); os.close(fdl)
        except FileExistsError:
            continue
        log(f"claimed {key(a.dataset, f, a.protocol, a.features, L)}")
        try:
            if fd is None or fd.fold != f:
                fd = None
                fd = FoldData(a.dataset, f)
            r = fit(fd, a.protocol, a.features, L, device=a.device)
        finally:
            lock.unlink(missing_ok=True)
        msg = (f"fit {key(a.dataset, f, a.protocol, a.features, L)}: k={r['k']}, alpha={r['alpha']:g}, "
               f"holdout={r['holdout_rmse']:.4g}, {r['seconds']:.0f}s")
        if a.score and a.protocol == "F":
            msg += f", val {fd.score(r, fd.val_noisy(L), a.features).mean():.4f} nm"
        log(msg)
    log("linear_cache: shard done")


if __name__ == "__main__":
    main()
