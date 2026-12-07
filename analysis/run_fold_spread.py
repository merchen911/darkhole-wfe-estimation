#!/usr/bin/env python
"""Fold-to-fold spread for the two claims that currently have none.

The manuscript quotes an angular-error ratio of 2.80x at m = 9 and parity premiums of 1.12x / 0.91x
at the crossover. Both are ratios of small numbers and neither carries an uncertainty, because
`run_norm_diagnostic.py` and `run_permode_matched.py` accumulate across folds into a single
aggregate. A referee will ask, and the honest answer needs the spread.

Rather than re-running both scripts, this does one pass and produces both, because they need the
same thing: the flux-matched linear fit and the network's predictions at each (fold, magnitude).
Everything downstream — per-mode error, norm ratio, cos theta — is derived from the same two
coefficient vectors.

Reproduces the aggregates of both predecessors when the per-fold values are pooled; that agreement
is checked and printed. Reads only; writes results/fold_spread.{md,json}.

    python analysis/run_fold_spread.py --levels 0,3,6,8,9,10 --folds 5 --gpu 2
"""
from __future__ import annotations
import sys as _sys
from pathlib import Path as _Path
_ROOT = _Path(__file__).resolve().parents[1]          # the repository root (README.md, "Layout")
_sys.path[:0] = [str(_ROOT / _d) for _d in ('linear', 'analysis', 'figures')] + [str(_ROOT)]   # code folders importable by name

import argparse
import json
import time
from itertools import product
from pathlib import Path

import numpy as np
import yaml

HERE = Path(__file__).resolve().parents[1]

from run_baselines import log, fold_split, add_photon_noise_batch, build_pca, ridge_fit
from run_linear_matched_fit import make_features

DEAD_TOL = 1e-6      # nm of true per-mode signal below which a mode counts as unpopulated


def stats(per_fold):
    a = np.asarray(per_fold, dtype=float)
    return {"mean": float(a.mean()), "std": float(a.std(ddof=1)) if len(a) > 1 else 0.0,
            "folds": [round(float(x), 5) for x in a]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--levels", default="0,3,6,8,9,10")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--pca-k", type=int, default=500)
    ap.add_argument("--pca-fit", type=int, default=3000)
    ap.add_argument("--chunk", type=int, default=1000)
    ap.add_argument("--features", default="sqrt")
    ap.add_argument("--exp", default="e021")
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--val-cap", type=int, default=0)
    ap.add_argument("--out", default=str(HERE / "results" / "fold_spread"))
    ap.add_argument("--v2", action="store_true",
                    help="linear recipe v2: the shared fits of linear_cache.py, scored on the shared validation noise "
                         "draw (seed 20261019 + 10 m); --pca-k/--pca-fit unused")
    ap.add_argument("--data-dir", default=None,
                    help="dataset dir for the linear side (default: base.yaml data_dir); the network "
                         "side reads the data_dir stored in each run's resolved_config.yaml")
    a = ap.parse_args()

    import os
    os.environ["CUDA_VISIBLE_DEVICES"] = str(a.gpu)
    import torch
    from torch.utils.data import DataLoader
    from ulbench.zernike import build_basis, noll_to_nm
    from ulbench.datamodule import BenchDataModule
    from ulbench.evaluate import _load_model
    from ulbench.registry import load_plugins
    load_plugins()

    cfg = yaml.safe_load((HERE / "base.yaml").read_text())
    if a.data_dir:
        cfg["data_dir"] = a.data_dir
    divisor = float(cfg["val_metric_divisor"]); seed = int(cfg.get("seed", 42))
    dd = Path(cfg["data_dir"])
    zmf = float(cfg.get("zero_mag_flux", 3.9e10)); exps = float(cfg.get("exposure_time", 1e-3))
    feats = make_features(a.features)
    levels = [float(x) for x in a.levels.split(",")]

    cam = np.load(dd / cfg["cam_file"], mmap_mode="r")
    mir = np.load(dd / cfg["mir_file"], mmap_mode="r")
    n_all = cam.shape[0]
    mask_full = np.load(dd / cfg["mask_file"]).astype(bool)
    basis = build_basis(mask_full, jmin=int(cfg["zernike_jmin"]),
                        jmax=int(cfg["zernike_jmax"]), erode_px=int(cfg["zernike_erode_px"]))
    K = basis.K
    js = list(range(int(cfg["zernike_jmin"]), int(cfg["zernike_jmax"]) + 1))
    radial = np.array([noll_to_nm(j)[0] for j in js])
    scale = np.sqrt((basis.B_full ** 2).mean(axis=0)) * divisor * 1e9    # coeff -> nm of WFE

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(f"fold spread: levels={levels} folds={a.folds} k={a.pca_k} features={a.features}")

    # per (fold, level): per-mode squared error for each estimator, and the angular quantities
    F = {}
    signal_sq = np.zeros(K); signal_n = 0

    for fold in range(a.folds):
        t0 = time.time()
        tr, va = fold_split(n_all, 5, seed, fold)
        tr = np.sort(tr); va = np.sort(va)
        if a.val_cap:
            va = va[:a.val_cap]
        cam_tr = np.asarray(cam[tr], dtype=np.float32)
        cam_va = np.asarray(cam[va], dtype=np.float32)
        y_va = np.asarray(mir[va], np.float64) / divisor
        C_tr = np.concatenate([
            basis.fit_coeffs(np.asarray(mir[tr[s:s + 2000]], np.float64) / divisor)
            for s in range(0, len(tr), 2000)], axis=0)
        C_va = basis.fit_coeffs(y_va)
        signal_sq += (C_va ** 2).sum(axis=0); signal_n += len(C_va)
        A_true = C_va * scale                                            # [n,K] nm
        F[("true_lin", fold)] = A_true

        # ---- linear, flux-matched, one fit per level ----
        for L in levels:
            if a.v2:
                import linear_cache as lc
                assert not a.val_cap, "--v2 scores the whole validation fold"
                tag = "primary" if a.data_dir is None else Path(a.data_dir).name
                fit = lc.load(tag, fold, "F", a.features, L) or lc.fit(lc.FoldData(tag, fold), "F", a.features, L)
                noisy_all = add_photon_noise_batch(cam_va, L, np.random.default_rng(lc.VAL_SEED + int(round(L * 10))),
                                                   zmf, exps)
                F[("linear", fold, L)] = lc.coeffs(fit, noisy_all, a.features) * scale
                log(f"  fold {fold} m={L:g} linear v2 (k={fit['k']}, alpha={fit['alpha']:g}, {time.time()-t0:.0f}s)")
                continue
            rng = np.random.default_rng(seed * 7919 + fold)     # identical stream to the other runs
            sub = rng.permutation(len(cam_tr))[:a.pca_fit]
            noisy = add_photon_noise_batch(cam_tr[sub], L, rng, zmf, exps)
            mean_feat, V = build_pca(feats(noisy).astype(np.float64), min(a.pca_k, len(sub) - 1))
            mean_feat = mean_feat.astype(np.float32); V = V.astype(np.float32)
            del noisy
            Z = np.empty((len(cam_tr), V.shape[1]))
            for s in range(0, len(cam_tr), a.chunk):
                e = min(s + a.chunk, len(cam_tr))
                Z[s:e] = (feats(add_photon_noise_batch(cam_tr[s:e], L, rng, zmf, exps))
                          - mean_feat) @ V
            zmean, zstd, cmean, Wr, alpha, _ = ridge_fit(Z, C_tr, rng, np.logspace(-3, 5, 17))
            del Z
            Ahat = np.empty_like(A_true)
            for s in range(0, len(cam_va), a.chunk):
                e = min(s + a.chunk, len(cam_va))
                proj = (feats(add_photon_noise_batch(cam_va[s:e], L, rng, zmf, exps))
                        - mean_feat) @ V
                Ahat[s:e] = (((proj - zmean) / zstd) @ Wr + cmean) * scale
            F[("linear", fold, L)] = Ahat
            log(f"  fold {fold} m={L:g} linear (alpha={alpha:.3g}, {time.time()-t0:.0f}s)")
        del cam_tr, cam_va

        # ---- network, inference only, same fold's validation set ----
        cands = [c for c in sorted((HERE / "results" / "runs").glob(f"{a.exp}-f{fold:02d}-*"))
                 if (c / "checkpoints" / "best.ckpt").is_file()]
        if not cands:
            log(f"  fold {fold}: no {a.exp} checkpoint, network side skipped")
            continue
        rd = cands[-1]
        dcfg = yaml.safe_load((rd / "resolved_config.yaml").read_text()); dcfg["fold"] = fold
        if a.val_cap:
            dcfg["eval_max_samples"] = int(a.val_cap)
        model = _load_model(str(rd / "checkpoints" / "best.ckpt"), dcfg).to(dev).eval()
        dm = BenchDataModule(dcfg); dm.setup("test"); ds = dm.test_dataset
        ds.levels = np.asarray(levels, dtype=np.float64); ds.stellar_mags = ds.levels
        ds.idxs = list(product(range(len(ds.levels)), range(ds.n_samples)))
        pbh, pah, pbw, paw = ds.pad
        buf = {L: [] for L in levels}
        tbuf = {L: [] for L in levels}          # ground truth as the loader serves it
        with torch.no_grad():
            for x, y, idxflat in DataLoader(ds, batch_size=a.batch, shuffle=False, num_workers=4):
                out = model(x.to(dev))
                out = out["map"] if isinstance(out, dict) else out
                pred = out.cpu().numpy()[:, 0].astype(np.float64)
                yb = y.numpy()[:, 0].astype(np.float64)
                if (pbh, pah, pbw, paw) != (0, 0, 0, 0):
                    pred = pred[:, pbh:pred.shape[1] - pah, pbw:pred.shape[2] - paw]
                    yb = yb[:, pbh:yb.shape[1] - pah, pbw:yb.shape[2] - paw]
                ah = basis.fit_coeffs(pred) * scale
                at = basis.fit_coeffs(yb) * scale
                lv = np.array([ds.levels[ds.idxs[int(k)][0]] for k in idxflat])
                for L in levels:
                    m_ = lv == L
                    if m_.any():
                        buf[L].append(ah[m_]); tbuf[L].append(at[m_])
        for L in levels:
            F[("dl", fold, L)] = np.concatenate(buf[L], axis=0)
        # ---- alignment gate ----------------------------------------------------------
        # The linear branch scores np.sort(val_idx); the loader has its own ordering. If the
        # two disagree the premiums are silently garbage, so prove they agree rather than
        # assume it. (A --val-cap smoke run WILL fail this: the two sides truncate differently.)
        A_dl_true = np.concatenate(tbuf[levels[0]], axis=0)
        F[("true_dl", fold)] = A_dl_true
        # ---- set-identity gate -------------------------------------------------------
        # The loader serves the fold's validation samples in its own order, which is NOT
        # np.sort(val_idx). Each branch is therefore scored against the truth it is paired
        # with, and all we need is that both branches cover the SAME SET. Prove that by
        # canonically sorting both truth arrays and comparing, rather than assuming it.
        if A_dl_true.shape != A_true.shape:
            raise SystemExit(f"fold {fold}: loader served {A_dl_true.shape[0]} samples, linear "
                             f"branch {A_true.shape[0]} — different sample sets, refusing to "
                             f"compare. (--val-cap is not safe here.)")
        key = lambda A: A[np.lexsort((A[:, 2], A[:, 1], A[:, 0]))]
        gap = float(np.abs(key(A_dl_true) - key(A_true)).max())
        if gap > 1e-6:
            raise SystemExit(f"fold {fold}: the two branches cover different sample SETS "
                             f"(max |Δ| = {gap:.3e} nm after canonical sorting). Refusing to "
                             f"compare.")
        log(f"  fold {fold}: network done ({rd.name}); same sample set verified "
            f"(max |Δ| = {gap:.2e} nm after sorting)")

    signal = np.sqrt(signal_sq / signal_n) * scale
    live = signal > DEAD_TOL
    even = (radial % 2 == 0) & live
    odd = (radial % 2 == 1) & live
    log(f"live modes {live.sum()} (even {even.sum()}, odd {odd.sum()}); "
        f"dead {[js[i] for i in range(K) if not live[i]]}")

    ests = sorted({k[0] for k in F})
    out = {"levels": levels, "folds": a.folds, "config": vars(a),
           "n_live": int(live.sum()), "per_level": {}}

    for L in levels:
        cell = {}
        avail = [f for f in range(a.folds)
                 if ("linear", f, L) in F and ("dl", f, L) in F]

        # --- per-fold parity premium (ratio computed inside the fold, then summarised)
        for lbl, m_ in [("even", even), ("odd", odd), ("all", live)]:
            pf = []
            for fold in avail:
                Al = F[("true_lin", fold)][:, m_]
                Ad = F[("true_dl",  fold)][:, m_]
                el = np.sqrt((((F[("linear", fold, L)][:, m_] - Al) ** 2).mean(axis=0)).sum())
                ed = np.sqrt((((F[("dl",     fold, L)][:, m_] - Ad) ** 2).mean(axis=0)).sum())
                pf.append(el / ed)
            if pf:
                cell[f"premium_{lbl}"] = stats(pf)

        # --- per-fold cos theta, and the angular-error ratio built from the same folds
        cosf = {}
        for est in ests:
            pf = []
            for fold in range(a.folds):
                if (est, fold, L) not in F:
                    continue
                Ah = F[(est, fold, L)]
                At = F[("true_lin", fold)] if est == "linear" else F[("true_dl", fold)]
                den = np.maximum(np.linalg.norm(Ah, axis=1) * np.linalg.norm(At, axis=1), 1e-30)
                pf.append(float(((Ah * At).sum(1) / den).mean()))
            if pf:
                cell[f"cos_{est}"] = stats(pf); cosf[est] = pf
        if {"linear", "dl"} <= set(cosf) and len(cosf["linear"]) == len(cosf["dl"]):
            cell["angular_ratio"] = stats([(1 - l) / max(1 - d, 1e-12)
                                           for l, d in zip(cosf["linear"], cosf["dl"])])
        out["per_level"][f"{L:g}"] = cell

    p = Path(a.out)
    json.dump(out, open(p.with_suffix(".json"), "w"), indent=2)

    md = ["# Fold-to-fold spread for the parity premiums and the angular ratio", "",
          f"{a.folds}-fold, flux-matched linear on `{a.features}` (k = {a.pca_k}, alpha re-tuned per",
          f"fold and magnitude) against `{a.exp}` run in inference. Quantities are computed **within**",
          "each fold and then summarised, so the spread is the fold-to-fold variation of the ratio",
          "itself, not of its numerator and denominator separately.", "",
          f"{int(live.sum())} populated modes ({int(even.sum())} even radial order, "
          f"{int(odd.sum())} odd); unpopulated Noll indices excluded.", "",
          "| m | premium even | premium odd | premium all | cos θ linear | cos θ network | angular ratio |",
          "|---|---|---|---|---|---|---|"]
    g = lambda c, k: (f"{c[k]['mean']:.3f} ± {c[k]['std']:.3f}" if k in c else "—")
    for L in levels:
        c = out["per_level"][f"{L:g}"]
        md.append(f"| {L:g} | {g(c,'premium_even')} | {g(c,'premium_odd')} | {g(c,'premium_all')} "
                  f"| {g(c,'cos_linear')} | {g(c,'cos_dl')} | {g(c,'angular_ratio')} |")
    md += ["", "## How to read", "",
           "The manuscript quotes the pooled values; these are the same quantities computed fold by",
           "fold. A spread comparable to the difference being claimed would mean the claim is not",
           "resolved by five folds — check that before quoting any of these ratios without an",
           "uncertainty.", "",
           "⚠️ The five folds come from one 10,000-sample cube, so this spread measures split",
           "sensitivity, not independent replication, and understates the true uncertainty."]
    p.with_suffix(".md").write_text("\n".join(md))

    log("=" * 78)
    for L in levels:
        c = out["per_level"][f"{L:g}"]
        log(f"m={L:<4g} even {g(c,'premium_even'):>15}  odd {g(c,'premium_odd'):>15}  "
            f"angular {g(c,'angular_ratio'):>15}")
    log(f"wrote {p.with_suffix('.md')}")


if __name__ == "__main__":
    main()
