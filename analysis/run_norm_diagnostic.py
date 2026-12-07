#!/usr/bin/env python
"""Radial/angular decomposition of the reconstruction error — does the FIXED 20 nm amplitude
explain the faint-end deep-learning advantage?

Reviewer attack B (RESULTS 8g): every sample in this dataset has the same wavefront RMS
(20.094 nm nominal, 20.33 nm in coefficient quadrature). An estimator therefore only has to
find a DIRECTION on a 33-sphere of known radius, never the radius. A network can learn that
radius; a ridge-regularised linear map provably cannot — its selected alpha rises from 1 at
S.M. 6 to 316 at S.M. 10 (results/rank_faint.md), i.e. it shrinks towards zero exactly where
the deep-learning premium is largest. So the faint-end premium may be prior exploitation
rather than "low-flux robustness", which is our stated causal claim.

The error splits exactly into a radial and an angular part. With ahat = r*uhat and
a = R*u (both in physically-scaled coefficient space, nm):

    ||ahat - a||^2 = r^2 + R^2 - 2*r*R*cos(theta),   cos(theta) = uhat . u

cos(theta) is the part the fixed-radius prior CANNOT help with. That is the number that
answers the attack: if the network also wins on cos(theta), the advantage is a genuinely
better direction estimate; if its whole lead is radial, the causal claim must be rewritten.

We additionally give each estimator the prior for free — rescale every prediction to the
norm R_prior measured on the TRAINING split — and re-measure. That is a DIAGNOSTIC, not a
competing estimator: it uses knowledge (all samples share one amplitude) that no real
instrument has, so it must never be folded into the reported crossover.

Reads only; writes results/norm_diagnostic.{json,md,csv,png} under the repository.

    python analysis/run_norm_diagnostic.py --levels 0,3,6,8,9,10 --folds 5 --gpu 2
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
from collections import defaultdict
from itertools import product
from pathlib import Path

import numpy as np
import yaml

HERE = Path(__file__).resolve().parents[1]

from run_baselines import (
    log, fold_split, add_photon_noise_batch, build_pca, ridge_fit, masked_rmse,
)
from run_linear_matched_fit import make_features


# --------------------------------------------------------------------------------------
# accumulator: one per (estimator, level)
# --------------------------------------------------------------------------------------
class Acc:
    __slots__ = ("n", "sum_r", "sum_R", "sum_cos", "S_aa", "S_ac", "S_cc",
                 "sq", "sq_rs", "map_rmse", "map_rmse_rs")

    def __init__(self):
        self.n = 0
        self.sum_r = self.sum_R = self.sum_cos = 0.0
        self.S_aa = self.S_ac = self.S_cc = 0.0
        self.sq = self.sq_rs = 0.0            # sum ||ahat - a||^2, and after norm-matching
        self.map_rmse = self.map_rmse_rs = 0.0

    def add(self, ahat, a, R_prior, map_rmse=None, map_rmse_rs=None):
        """ahat, a: [B, K] physically-scaled coefficients in nm."""
        r = np.linalg.norm(ahat, axis=1)
        R = np.linalg.norm(a, axis=1)
        dot = (ahat * a).sum(axis=1)
        safe = np.maximum(r * R, 1e-30)
        d = ahat - a
        scale = (R_prior / np.maximum(r, 1e-30))[:, None]
        d_rs = ahat * scale - a
        self.n += len(r)
        self.sum_r += float(r.sum()); self.sum_R += float(R.sum())
        self.sum_cos += float((dot / safe).sum())
        self.S_aa += float((r ** 2).sum()); self.S_ac += float(dot.sum())
        self.S_cc += float((R ** 2).sum())
        self.sq += float((d ** 2).sum()); self.sq_rs += float((d_rs ** 2).sum())
        if map_rmse is not None:
            self.map_rmse += float(np.sum(map_rmse))
        if map_rmse_rs is not None:
            self.map_rmse_rs += float(np.sum(map_rmse_rs))

    def reduce(self):
        n = max(self.n, 1)
        s_star = self.S_ac / max(self.S_aa, 1e-30)          # argmin_s sum ||s*ahat - a||^2
        sq_star = self.S_cc - (self.S_ac ** 2) / max(self.S_aa, 1e-30)
        return {
            "n": self.n,
            "norm_ratio": self.sum_r / max(self.sum_R, 1e-30),   # <||ahat||> / <||a||>
            "cos_theta": self.sum_cos / n,
            "err_nm": float(np.sqrt(self.sq / n)),               # RMS over samples of ||ahat-a||
            "err_normmatched_nm": float(np.sqrt(self.sq_rs / n)),
            "s_star": s_star,
            "err_at_s_star_nm": float(np.sqrt(max(sq_star, 0.0) / n)),
            "map_rmse_e1_nm": self.map_rmse / n,
            "map_rmse_e1_normmatched_nm": self.map_rmse_rs / n,
        }


# --------------------------------------------------------------------------------------
def linear_phase(a, cfg, basis, rms_col, mask_e1, levels, acc):
    """Magnitude-matched PCA(k)->ridge linear estimator, one fit per (fold, level)."""
    divisor = float(cfg.get("val_metric_divisor", 2.0e-7))
    seed = int(cfg.get("seed", 42))
    data_dir = Path(cfg["data_dir"])
    zmf = float(cfg.get("zero_mag_flux", 3.9e10))
    exps = float(cfg.get("exposure_time", 1e-3))
    feats = make_features(a.features)

    cam = np.load(data_dir / cfg["cam_file"], mmap_mode="r")
    mir = np.load(data_dir / cfg["mir_file"], mmap_mode="r")
    n_samples = cam.shape[0]
    to_nm = divisor * 1e9
    R_priors = {}

    for fold in range(a.folds):
        t0 = time.time()
        tr, va = fold_split(n_samples, 5, seed, fold)
        tr = np.sort(tr); va = np.sort(va)
        if a.val_cap:
            va = va[:a.val_cap]
        cam_tr = np.asarray(cam[tr], dtype=np.float32)
        cam_va = np.asarray(cam[va], dtype=np.float32)
        y_va = np.asarray(mir[va], dtype=np.float64) / divisor
        C_train = np.concatenate([
            basis.fit_coeffs(np.asarray(mir[tr[s:s + 2000]], np.float64) / divisor)
            for s in range(0, len(tr), 2000)], axis=0)
        C_va = basis.fit_coeffs(y_va)
        # the prior an estimator could legitimately learn: mean coefficient-space norm on TRAIN
        R_prior = float(np.linalg.norm(C_train * rms_col * to_nm, axis=1).mean())
        R_priors[fold] = R_prior

        for L in levels:
            if a.v2:
                import linear_cache as lc
                assert not a.val_cap, "--v2 scores the whole validation fold"
                tag = "primary" if a.data_dir is None else Path(a.data_dir).name
                fit = lc.load(tag, fold, "F", a.features, L) or lc.fit(lc.FoldData(tag, fold), "F", a.features, L)
                noisy_all = add_photon_noise_batch(cam_va, L, np.random.default_rng(lc.VAL_SEED + int(round(L * 10))),
                                                   zmf, exps)
                for s in range(0, len(cam_va), a.chunk):
                    e = min(s + a.chunk, len(cam_va))
                    chat = lc.coeffs(fit, noisy_all[s:e], a.features)
                    ahat = chat * rms_col * to_nm; atru = C_va[s:e] * rms_col * to_nm
                    r = np.linalg.norm(ahat, axis=1)
                    sc = (R_prior / np.maximum(r, 1e-30))[:, None]
                    m_as = masked_rmse(basis.expand(chat), y_va[s:e], mask_e1) * to_nm
                    m_rs = masked_rmse(basis.expand(chat * sc), y_va[s:e], mask_e1) * to_nm
                    acc[("linear", L)].add(ahat, atru, R_prior, m_as, m_rs)
                log(f"  linear v2 fold {fold} S.M.{L:g}: k={fit['k']}, alpha={fit['alpha']:g} "
                    f"({time.time() - t0:.0f}s cumulative)")
                continue
            rng = np.random.default_rng(seed * 7919 + fold)      # same stream as matched-fit
            sub = rng.permutation(len(cam_tr))[:a.pca_fit]
            noisy = add_photon_noise_batch(cam_tr[sub], L, rng, zmf, exps)
            mean_feat, V = build_pca(feats(noisy).astype(np.float64),
                                     min(a.pca_k, len(sub) - 1))
            mean_feat = mean_feat.astype(np.float32); V = V.astype(np.float32)
            del noisy
            Z = np.empty((len(cam_tr), V.shape[1]))
            for s in range(0, len(cam_tr), a.chunk):
                e = min(s + a.chunk, len(cam_tr))
                Z[s:e] = (feats(add_photon_noise_batch(cam_tr[s:e], L, rng, zmf, exps))
                          - mean_feat) @ V
            zmean, zstd, cmean, Wr, alpha, _ = ridge_fit(Z, C_train, rng, np.logspace(-3, 5, 17))
            del Z

            for s in range(0, len(cam_va), a.chunk):
                e = min(s + a.chunk, len(cam_va))
                proj = (feats(add_photon_noise_batch(cam_va[s:e], L, rng, zmf, exps))
                        - mean_feat) @ V
                chat = ((proj - zmean) / zstd) @ Wr + cmean          # [B,K] tensor scale
                ctru = C_va[s:e]
                ahat = chat * rms_col * to_nm                        # [B,K] nm
                atru = ctru * rms_col * to_nm
                r = np.linalg.norm(ahat, axis=1)
                sc = (R_prior / np.maximum(r, 1e-30))[:, None]
                m_as = masked_rmse(basis.expand(chat), y_va[s:e], mask_e1) * to_nm
                m_rs = masked_rmse(basis.expand(chat * sc), y_va[s:e], mask_e1) * to_nm
                acc[("linear", L)].add(ahat, atru, R_prior, m_as, m_rs)
            log(f"  linear fold {fold} S.M.{L:g}: alpha={alpha:.3g} "
                f"({time.time() - t0:.0f}s cumulative)")
        del cam_tr, cam_va, y_va
    return R_priors


def dl_phase(a, cfg0, basis, rms_col, mask_e1, levels, acc, R_priors):
    """e021 checkpoints, inference only — no retraining."""
    import os
    os.environ["CUDA_VISIBLE_DEVICES"] = str(a.gpu)
    import torch
    from torch.utils.data import DataLoader
    from ulbench.datamodule import BenchDataModule
    from ulbench.evaluate import _load_model
    from ulbench.registry import load_plugins
    load_plugins()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    divisor = float(cfg0.get("val_metric_divisor", 2.0e-7))
    to_nm = divisor * 1e9

    for fold in range(a.folds):
        cands = sorted((HERE / "results" / "runs").glob(f"{a.exp}-f{fold:02d}-*"))
        cands = [c for c in cands if (c / "checkpoints" / "best.ckpt").is_file()]
        if not cands:
            log(f"  dl fold {fold}: no checkpoint, skip")
            continue
        rd = cands[-1]
        cfg = yaml.safe_load((rd / "resolved_config.yaml").read_text())
        cfg["fold"] = fold
        if a.cap:
            cfg["eval_max_samples"] = int(a.cap)
        model = _load_model(str(rd / "checkpoints" / "best.ckpt"), cfg).to(dev).eval()
        dm = BenchDataModule(cfg); dm.setup("test")
        ds = dm.test_dataset
        ds.levels = np.asarray(levels, dtype=np.float64)
        ds.stellar_mags = ds.levels
        ds.idxs = list(product(range(len(ds.levels)), range(ds.n_samples)))
        pbh, pah, pbw, paw = ds.pad
        loader = DataLoader(ds, batch_size=a.batch, shuffle=False, num_workers=4)
        R_prior = R_priors.get(fold, float(np.mean(list(R_priors.values()))))
        t0 = time.time()

        with torch.no_grad():
            for x, y, idxflat in loader:
                out = model(x.to(dev))
                if isinstance(out, dict):
                    out = out["map"]
                pred = out.cpu().numpy()[:, 0]
                yb = y.numpy()[:, 0]
                if (pbh, pah, pbw, paw) != (0, 0, 0, 0):
                    pred = pred[:, pbh:pred.shape[1] - pah, pbw:pred.shape[2] - paw]
                    yb = yb[:, pbh:yb.shape[1] - pah, pbw:yb.shape[2] - paw]
                pred = pred.astype(np.float64); yb = yb.astype(np.float64)
                chat = basis.fit_coeffs(pred)
                ctru = basis.fit_coeffs(yb)
                ahat = chat * rms_col * to_nm
                atru = ctru * rms_col * to_nm
                r = np.linalg.norm(ahat, axis=1)
                sc = (R_prior / np.maximum(r, 1e-30))[:, None]
                # as-is uses the RAW predicted map (comparable to the crossover numbers);
                # the rescaled variant necessarily goes through the coefficient projection.
                m_as = masked_rmse(pred, yb, mask_e1) * to_nm
                m_rs = masked_rmse(basis.expand(chat * sc), yb, mask_e1) * to_nm
                lv = np.array([ds.levels[ds.idxs[int(j)][0]] for j in idxflat])
                for L in levels:
                    sel = lv == L
                    if sel.any():
                        acc[("dl", L)].add(ahat[sel], atru[sel], R_prior,
                                           m_as[sel], m_rs[sel])
        log(f"  dl fold {fold}: done ({rd.name}, {time.time() - t0:.0f}s)")


# --------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--levels", default="0,3,6,8,9,10")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--pca-k", type=int, default=500)
    ap.add_argument("--pca-fit", type=int, default=3000)
    ap.add_argument("--chunk", type=int, default=1000)
    ap.add_argument("--features", default="sqrt", choices=["log1p", "raw", "sqrt"])
    ap.add_argument("--exp", default="e021")
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--cap", type=int, default=0, help="cap val samples/fold on the DL side (0=all)")
    ap.add_argument("--val-cap", type=int, default=0, help="cap val samples/fold on the linear side")
    ap.add_argument("--skip-linear", action="store_true")
    ap.add_argument("--skip-dl", action="store_true")
    ap.add_argument("--v2", action="store_true",
                    help="linear recipe v2: the shared fits of linear_cache.py, scored on the shared validation noise "
                         "draw (seed 20261019 + 10 m); --pca-k/--pca-fit unused")
    ap.add_argument("--out", default=str(HERE / "results" / "norm_diagnostic"))
    ap.add_argument("--data-dir", default=None,
                    help="dataset dir for the linear side (default: base.yaml data_dir); the network "
                         "side always reads the data_dir stored in each run's resolved_config.yaml")
    a = ap.parse_args()

    from ulbench.zernike import build_basis
    from scipy.ndimage import binary_erosion

    cfg = yaml.safe_load((HERE / "base.yaml").read_text())
    if a.data_dir:
        cfg["data_dir"] = a.data_dir
    data_dir = Path(cfg["data_dir"])
    mask_full = np.load(data_dir / cfg["mask_file"]).astype(bool)
    mask_e1 = binary_erosion(mask_full, iterations=1)
    basis = build_basis(mask_full, jmin=int(cfg["zernike_jmin"]),
                        jmax=int(cfg["zernike_jmax"]), erode_px=int(cfg["zernike_erode_px"]))
    rms_col = np.sqrt((basis.B_full ** 2).mean(axis=0))    # [K] pupil-RMS of each basis column
    levels = [float(x) for x in a.levels.split(",")]
    acc = defaultdict(Acc)

    log(f"norm diagnostic: levels={levels} folds={a.folds} features={a.features} "
        f"k={a.pca_k} exp={a.exp}")
    R_priors = {}
    if not a.skip_linear:
        log("phase 1/2 — linear (matched fit, CPU)")
        R_priors = linear_phase(a, cfg, basis, rms_col, mask_e1, levels, acc)
    if not a.skip_dl:
        log("phase 2/2 — deep learning (checkpoint inference, GPU)")
        if not R_priors:
            R_priors = {f: 20.328 for f in range(a.folds)}
        dl_phase(a, cfg, basis, rms_col, mask_e1, levels, acc, R_priors)

    res = {f"{est}@{L:g}": Acc.reduce(acc[(est, L)])
           for (est, L) in acc if acc[(est, L)].n}
    R_bar = float(np.mean(list(R_priors.values()))) if R_priors else float("nan")
    emit(a, levels, acc, res, R_bar)


def emit(a, levels, acc, res, R_bar):
    p = Path(a.out)
    ests = [e for e in ("linear", "dl") if any(k[0] == e for k in acc)]

    with open(p.with_suffix(".csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["estimator", "level", "n", "norm_ratio", "cos_theta", "err_nm",
                    "err_normmatched_nm", "s_star", "err_at_s_star_nm",
                    "map_rmse_e1_nm", "map_rmse_e1_normmatched_nm"])
        for est in ests:
            for L in levels:
                k = f"{est}@{L:g}"
                if k not in res:
                    continue
                r = res[k]
                w.writerow([est, L, r["n"], f"{r['norm_ratio']:.4f}", f"{r['cos_theta']:.4f}",
                            f"{r['err_nm']:.4f}", f"{r['err_normmatched_nm']:.4f}",
                            f"{r['s_star']:.4f}", f"{r['err_at_s_star_nm']:.4f}",
                            f"{r['map_rmse_e1_nm']:.4f}", f"{r['map_rmse_e1_normmatched_nm']:.4f}"])

    json.dump({"levels": levels, "R_prior_nm": R_bar, "config": vars(a), "per_cell": res},
              open(p.with_suffix(".json"), "w"), indent=2)

    md = ["# Radial / angular decomposition — does the fixed 20 nm amplitude explain the",
          "# faint-end deep-learning advantage? (reviewer attack B, RESULTS 8g)", "",
          f"Every sample shares one wavefront amplitude; the coefficient-space norm measured on",
          f"the training split is **R_prior = {R_bar:.3f} nm**. An estimator therefore only has to",
          "find a direction on a 33-sphere of known radius.", "",
          "With `ahat = r*uhat`, `a = R*u` in physically-scaled coefficient space (nm):",
          "`||ahat-a||^2 = r^2 + R^2 - 2 r R cos(theta)`. **`cos(theta)` is the part the",
          "fixed-radius prior cannot help with** — it is the prior-free comparison.", "",
          f"Linear = magnitude-matched PCA({a.pca_k})->ridge on `{a.features}` features, alpha",
          f"re-tuned per (fold, magnitude). DL = `{a.exp}`, inference only, one network for all",
          f"magnitudes. {a.folds}-fold, all validation samples.", "",
          "| S.M. | estimator | \\|\\|ahat\\|\\|/\\|\\|a\\|\\| | cos(theta) | err [nm] | err, norm-matched [nm] | best global scale s* | err at s* [nm] |",
          "|---|---|---|---|---|---|---|---|"]
    for L in levels:
        for est in ests:
            k = f"{est}@{L:g}"
            if k not in res:
                continue
            r = res[k]
            md.append(f"| {L:g} | {est} | {r['norm_ratio']:.3f} | {r['cos_theta']:.4f} | "
                      f"{r['err_nm']:.3f} | {r['err_normmatched_nm']:.3f} | "
                      f"{r['s_star']:.3f} | {r['err_at_s_star_nm']:.3f} |")

    md += ["", "## Premium, before and after giving BOTH estimators the norm prior", "",
           "| S.M. | linear/DL as-is | linear/DL norm-matched | 1 - cos(theta) linear | 1 - cos(theta) DL | angular ratio |",
           "|---|---|---|---|---|---|"]
    for L in levels:
        kl, kd = f"linear@{L:g}", f"dl@{L:g}"
        if kl not in res or kd not in res:
            continue
        rl, rd = res[kl], res[kd]
        ang_l = 1.0 - rl["cos_theta"]; ang_d = 1.0 - rd["cos_theta"]
        md.append(f"| {L:g} | {rl['err_nm']/rd['err_nm']:.3f} | "
                  f"{rl['err_normmatched_nm']/rd['err_normmatched_nm']:.3f} | "
                  f"{ang_l:.4f} | {ang_d:.4f} | {ang_l/max(ang_d,1e-12):.2f} |")

    md += ["", "## How to read this", "",
           "- **`||ahat||/||a||` far below 1** = the estimator is shrinking towards zero. This is",
           "  the generic behaviour of a minimum-MSE linear predictor whose R^2 is low (regression",
           "  toward the mean), NOT a ridge artefact: the measured effective degrees of freedom",
           "  show the penalty removes only ~5% of them even at its largest selected value",
           "  (`results/ridge_spectrum.md`). A network is under no such constraint.",
           "- **`cos(theta)`** is the prior-free comparison. If DL also leads here, the faint-end",
           "  advantage is a genuinely better direction estimate and the causal claim stands. If",
           "  DL's whole lead is radial, the claim must be rewritten as prior exploitation.",
           "- **`s*`** is the single global rescale that minimises the error. `s* ~ 1` means the",
           "  estimator's own shrinkage was already near-optimal, so the norm prior buys nothing;",
           "  `s* > 1` means it over-shrank.",
           "- **norm-matched columns are a DIAGNOSTIC, not a competing estimator** — they use the",
           "  fact that all samples share one amplitude, which no real instrument knows. They must",
           "  never be folded into the reported crossover.", ""]
    p.with_suffix(".md").write_text("\n".join(md))

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from photon_axis import add_photon_axis
        fig, ax = plt.subplots(1, 3, figsize=(13.5, 4.0))
        col = {"linear": "#1f77b4", "dl": "#d62728"}
        lab = {"linear": "linear (matched, sqrt)", "dl": f"DL {a.exp}"}
        for est in ests:
            xs = [L for L in levels if f"{est}@{L:g}" in res]
            g = lambda key: [res[f"{est}@{L:g}"][key] for L in xs]
            ax[0].plot(xs, g("norm_ratio"), "o-", color=col[est], label=lab[est])
            ax[1].plot(xs, g("cos_theta"), "o-", color=col[est], label=lab[est])
            ax[2].plot(xs, g("err_nm"), "o-", color=col[est], label=lab[est] + " as-is")
            ax[2].plot(xs, g("err_normmatched_nm"), "s--", color=col[est], alpha=0.55,
                       label=lab[est] + " norm-matched")
        ax[0].axhline(1.0, color="0.6", lw=0.8, ls=":")
        ax[0].set_ylabel(r"$\|\hat a\| / \|a\|$"); ax[0].set_title("radial: is it shrinking?")
        ax[1].set_ylabel(r"$\cos\theta$")
        ax[1].set_title("angular: the prior-free comparison")
        ax[2].set_ylabel("coefficient-space error [nm]")
        ax[2].set_title("error, before / after the free prior")
        for b in ax:
            b.set_xlabel("stellar magnitude"); b.grid(alpha=0.25)
            b.legend(fontsize=7.5); add_photon_axis(b)
        fig.tight_layout(rect=[0, 0, 1, 0.90])
        fig.savefig(p.with_suffix(".png"), dpi=130)
        log(f"wrote {p.with_suffix('.png')}")
    except Exception as e:                                    # plotting must never kill the run
        log(f"plot skipped: {e}")

    log("=" * 78)
    for L in levels:
        for est in ests:
            k = f"{est}@{L:g}"
            if k in res:
                r = res[k]
                log(f"S.M.{L:<4g} {est:<7s} |ahat|/|a|={r['norm_ratio']:.3f} "
                    f"cos={r['cos_theta']:.4f} err={r['err_nm']:.3f} "
                    f"-> norm-matched {r['err_normmatched_nm']:.3f} nm (s*={r['s_star']:.3f})")
    log(f"wrote {p.with_suffix('.md')}")


if __name__ == "__main__":
    main()
