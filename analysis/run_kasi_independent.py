#!/usr/bin/env python
"""Independent test on KASI group 05 (2,000 fresh 20 nm wavefronts, never seen by any fold) — RESULTS §8am.

Question: the five cross-validation folds all come from one 10,000-sample cube. Do the CV numbers —
and the crossover — hold on samples drawn independently by the provider?

Each fold's models are applied UNCHANGED to all 2,000 test samples:
  network  e041 fold k (best.ckpt), inference only
  linear   fold k's flux-matched PCA(500)->ridge on sqrt(I), refit per magnitude with EXACTLY the random
           stream of run_crossover_scan.py (so its CV value on fold k's validation split is re-derived
           here and must equal crossover_g00_*_linear.csv — a built-in regression check)
Test noise is generated ONCE per magnitude from a fixed seed and shared by every fold and both
estimators, so all comparisons on the test set are paired on byte-identical noisy frames. The network
input is built exactly as the benchmark dataset does (log1p(I)/10, reflect-padded 144 -> 160).

Phases (so the CPU-heavy linear fits can run one process per fold):
  --phase linear --fold k   -> <out>/linear_fold{k}.npz
  --phase dl [--gpu 0]      -> <out>/dl_fold{k}.npz for all folds
  --phase report            -> <out>.md / .json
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

HERE = Path(__file__).resolve().parents[1]
from run_baselines import log, fold_split, add_photon_noise_batch, build_pca, ridge_fit, masked_rmse  # noqa: E402
from run_linear_matched_fit import make_features  # noqa: E402

LEVELS = [0.0, 3.0, 5.0, 5.5] + [round(5.8 + 0.1 * i, 1) for i in range(13)] + [8.0, 9.0, 10.0]
SEED, DIV, ZMF, EXPS = 42, 2.0e-7, 3.9e10, 1e-3


def test_noise_rng(L):
    return np.random.default_rng(20261015 * 100 + int(round(L * 10)))


def load(dirpath):
    d = Path(dirpath)
    cam = np.load(d / "raw_cam.npy", mmap_mode="r")
    mir = np.load(d / "raw_mir.npy", mmap_mode="r")
    mask = np.load(d / "mask.npy").astype(bool)
    return cam, mir, mask


def phase_linear(a):
    from ulbench.zernike import build_basis
    from scipy.ndimage import binary_erosion
    feats = make_features(a.features)
    cam, mir, mask = load(a.train_dir)
    tcam, tmir, tmask = load(a.test_dir)
    assert np.array_equal(mask, tmask)
    e1 = binary_erosion(mask, iterations=1)
    basis = build_basis(mask, 4, 36, 1)
    fold = a.fold
    tr, va = fold_split(cam.shape[0], 5, SEED, fold)
    tr, va = np.sort(tr), np.sort(va)
    cam_tr = np.asarray(cam[tr], np.float32); cam_va = np.asarray(cam[va], np.float32)
    y_va = np.asarray(mir[va], np.float64) / DIV
    cam_te = np.asarray(tcam, np.float32); y_te = np.asarray(tmir, np.float64) / DIV
    C_tr = np.concatenate([basis.fit_coeffs(np.asarray(mir[tr[s:s + 2000]], np.float64) / DIV)
                           for s in range(0, len(tr), 2000)], axis=0)
    cv, te_mean, te_per, alphas = [], [], [], []
    t0 = time.time()
    if a.v2:                     # recipe v2: the shared fits of linear_cache.py; CV on the shared validation draw
        import linear_cache as lc
        fd = lc.FoldData(Path(a.train_dir).name, fold)
        assert np.array_equal(fd.va, va)
        ks = []
        for L in LEVELS:
            fit = lc.fit(fd, "F", a.features, L)
            cv.append(float(fd.score(fit, fd.val_noisy(L), a.features).mean()))
            noisy_te = add_photon_noise_batch(cam_te, L, test_noise_rng(L), ZMF, EXPS)
            per = masked_rmse(basis.expand(lc.coeffs(fit, noisy_te, a.features)), y_te, e1) * DIV * 1e9
            te_per.append(per); te_mean.append(float(per.mean())); alphas.append(float(fit["alpha"])); ks.append(fit["k"])
            log(f"fold {fold} m={L:g}: CV {cv[-1]:.4f}  test {te_mean[-1]:.4f} nm  k={fit['k']} alpha={fit['alpha']:g} "
                f"({time.time()-t0:.0f}s)")
        out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
        np.savez(out / f"linear_fold{fold}.npz", levels=np.array(LEVELS), cv=np.array(cv), test=np.array(te_mean),
                 test_per_sample=np.array(te_per), alpha=np.array(alphas), k=np.array(ks))
        return
    for L in LEVELS:
        rng = np.random.default_rng(SEED * 7919 + fold)                # == run_crossover_scan.py
        sub = rng.permutation(len(cam_tr))[:a.pca_fit]
        mean_feat, V = build_pca(feats(add_photon_noise_batch(cam_tr[sub], L, rng, ZMF, EXPS)).astype(np.float64),
                                 min(a.pca_k, len(sub) - 1))
        mean_feat = mean_feat.astype(np.float32); V = V.astype(np.float32)
        Z = np.empty((len(cam_tr), V.shape[1]))
        for s in range(0, len(cam_tr), a.chunk):
            e = min(s + a.chunk, len(cam_tr))
            Z[s:e] = (feats(add_photon_noise_batch(cam_tr[s:e], L, rng, ZMF, EXPS)) - mean_feat) @ V
        zmean, zstd, cmean, Wr, alpha, _ = ridge_fit(Z, C_tr, rng, np.logspace(-3, 5, 17))
        del Z
        predict = lambda x: basis.expand(((((feats(x) - mean_feat) @ V) - zmean) / zstd) @ Wr + cmean)
        se = 0.0
        for s in range(0, len(cam_va), a.chunk):                      # CV value, same stream as the scan
            e = min(s + a.chunk, len(cam_va))
            se += masked_rmse(predict(add_photon_noise_batch(cam_va[s:e], L, rng, ZMF, EXPS)), y_va[s:e], e1).sum()
        cv.append(se / len(cam_va) * DIV * 1e9)
        noisy_te = add_photon_noise_batch(cam_te, L, test_noise_rng(L), ZMF, EXPS)
        per = masked_rmse(predict(noisy_te), y_te, e1) * DIV * 1e9
        te_per.append(per); te_mean.append(float(per.mean())); alphas.append(float(alpha))
        log(f"fold {fold} m={L:g}: CV {cv[-1]:.4f}  test {te_mean[-1]:.4f} nm  alpha={alpha:.3g} ({time.time()-t0:.0f}s)")
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    np.savez(out / f"linear_fold{fold}.npz", levels=np.array(LEVELS), cv=np.array(cv), test=np.array(te_mean),
             test_per_sample=np.array(te_per), alpha=np.array(alphas))


def phase_dl(a):
    import os
    os.environ["CUDA_VISIBLE_DEVICES"] = str(a.gpu)
    import torch
    import yaml
    from scipy.ndimage import binary_erosion
    from ulbench.evaluate import _load_model
    from ulbench.registry import load_plugins
    load_plugins()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tcam, tmir, mask = load(a.test_dir)
    e1 = binary_erosion(mask, iterations=1)
    cam_te = np.asarray(tcam, np.float32); y_te = np.asarray(tmir, np.float64) / DIV
    H = cam_te.shape[1]; P = ((H + 31) // 32) * 32; pb = (P - H) // 2; pa = P - H - pb
    noisy = {L: add_photon_noise_batch(cam_te, L, test_noise_rng(L), ZMF, EXPS) for L in LEVELS}
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    for fold in [int(f) for f in a.folds.split(",")]:
        rd = sorted(d for d in (HERE / "results" / "runs").glob(f"{a.exp}-f{fold:02d}-*")
                    if (d / "checkpoints" / "best.ckpt").is_file())[-1]
        cfg = yaml.safe_load((rd / "resolved_config.yaml").read_text())
        assert cfg["input_transform"] == "log1p_div10" and int(cfg["pad_to_multiple"]) == 32
        model = _load_model(str(rd / "checkpoints" / "best.ckpt"), cfg).to(dev).eval()
        te_mean, te_per = [], []
        t0 = time.time()
        for L in LEVELS:
            per = np.empty(len(cam_te))
            with torch.no_grad():
                for s in range(0, len(cam_te), a.batch):
                    x = (np.log1p(noisy[L][s:s + a.batch]) / 10.0).astype(np.float32)
                    x = np.pad(x, ((0, 0), (pb, pa), (pb, pa)), mode="reflect")
                    o = model(torch.from_numpy(x[:, None]).to(dev))
                    o = (o["map"] if isinstance(o, dict) else o).float().cpu().numpy()[:, 0, pb:pb + H, pb:pb + H]
                    per[s:s + len(o)] = masked_rmse(o.astype(np.float64), y_te[s:s + len(o)], e1)
            per *= DIV * 1e9
            te_per.append(per); te_mean.append(float(per.mean()))
        np.savez(out / f"dl_fold{fold}.npz", levels=np.array(LEVELS), test=np.array(te_mean),
                 test_per_sample=np.array(te_per), run_dir=str(rd))
        log(f"dl fold {fold} ({rd.name}): " + " ".join(f"{L:g}:{v:.3f}" for L, v in zip(LEVELS, te_mean))
            + f"  ({time.time()-t0:.0f}s)")


def crossing(x, y_lin, y_dl):
    d = np.asarray(y_lin) - np.asarray(y_dl)
    for i in range(1, len(x)):
        if x[i - 1] > 0 and d[i - 1] < 0 <= d[i]:
            return float(x[i - 1] + (x[i] - x[i - 1]) * (-d[i - 1]) / (d[i] - d[i - 1]))
    return None


def phase_report(a):
    out = Path(a.out)
    dl_dir = Path(a.dl_dir) if a.dl_dir else out
    lin = [np.load(out / f"linear_fold{k}.npz") for k in range(5)]
    dl = [np.load(dl_dir / f"dl_fold{k}.npz") for k in range(5)]
    assert all(list(np.round(f["levels"], 2)) == list(np.round(lin[0]["levels"], 2)) for f in lin + dl), "level grids differ"
    L = list(lin[0]["levels"])
    # network CV numbers = the fold's own noise sweep on its validation split (what the paper reports)
    dl_cv = np.zeros((5, len(L)))
    for k in range(5):
        rd = Path(str(dl[k]["run_dir"]))
        sw = {0.0 if not r["noise_level"] else round(float(r["noise_level"]), 2): float(r["rmse_scaled_mean_e1"]) * 1e9
              for r in csv.DictReader(open(rd / "noise_sweep" / "noise_sweep_summary_by_magnitude.csv"))}
        dl_cv[k] = [sw[round(x, 2)] for x in L]
    lin_cv = np.array([f["cv"] for f in lin]); lin_te = np.array([f["test"] for f in lin])
    dl_te = np.array([f["test"] for f in dl])
    # regression check against the stored scans
    ref = {}
    for name in a.ref_scans.split(","):
        p = HERE / "results" / "kasi" / f"{name}_linear.csv"
        for r in csv.DictReader(open(p)):
            ref[round(float(r["level"]), 2)] = [float(r[f"fold{k}"]) for k in range(5)]
    reg = max(abs(lin_cv[k, i] - ref[round(x, 2)][k]) for i, x in enumerate(L) if round(x, 2) in ref for k in range(5))
    m = lambda arr: arr.mean(0); sd = lambda arr: arr.std(0, ddof=1)
    x_cv = crossing(L, m(lin_cv), m(dl_cv)); x_te = crossing(L, m(lin_te), m(dl_te))
    per_fold_te = [crossing(L, lin_te[k], dl_te[k]) for k in range(5)]
    per_fold_cv = [crossing(L, lin_cv[k], dl_cv[k]) for k in range(5)]
    # paired, per-sample linear/network ratio on identical frames (fold-averaged predictions' errors)
    lin_ps = np.mean([f["test_per_sample"] for f in lin], axis=0)       # [levels, 2000]
    dl_ps = np.mean([f["test_per_sample"] for f in dl], axis=0)
    res = {"levels": L, "regression_max_abs_nm": float(reg),
           "linear_cv": m(lin_cv).tolist(), "linear_test": m(lin_te).tolist(), "linear_test_sd": sd(lin_te).tolist(),
           "dl_cv": m(dl_cv).tolist(), "dl_test": m(dl_te).tolist(), "dl_test_sd": sd(dl_te).tolist(),
           "crossover_cv": x_cv, "crossover_test": x_te,
           "crossover_test_per_fold": per_fold_te, "crossover_cv_per_fold": per_fold_cv,
           "alpha": [f["alpha"].tolist() for f in lin]}
    v = np.array([x for x in per_fold_te if x is not None])
    res["crossover_test_se"] = float(v.std(ddof=1) / np.sqrt(len(v))) if len(v) > 1 else None
    (out.parent / (out.name + ".json")).write_text(json.dumps(res, indent=1))
    md = ["# Independent test — KASI group 05 (2,000 fresh 20 nm wavefronts)", "",
          "Every fold's network (e041) and flux-matched √I linear model, applied unchanged to all 2,000 samples. "
          "Test noise is shared by all folds and both estimators (paired, byte-identical frames). "
          "CV = each fold's own validation split (what the paper reports). Means over 5 folds; ± = fold sd.", "",
          f"Regression check: linear CV values re-derived here vs the stored scans, max |Δ| = {reg:.2e} nm.", "",
          "| m | linear CV | linear test | Δ | network CV | network test | Δ | ratio CV | ratio test |",
          "|---|---|---|---|---|---|---|---|---|"]
    for i, x in enumerate(L):
        if x in (0.0, 3.0, 5.0, 5.5, 6.0, 6.5, 7.0, 8.0, 9.0, 10.0):
            md.append(f"| {x:g} | {m(lin_cv)[i]:.3f} | {m(lin_te)[i]:.3f} ± {sd(lin_te)[i]:.3f} | "
                      f"{m(lin_te)[i] - m(lin_cv)[i]:+.3f} | {m(dl_cv)[i]:.3f} | {m(dl_te)[i]:.3f} ± {sd(dl_te)[i]:.3f} | "
                      f"{m(dl_te)[i] - m(dl_cv)[i]:+.3f} | {m(lin_cv)[i] / m(dl_cv)[i]:.2f} | "
                      f"{m(lin_te)[i] / m(dl_te)[i]:.2f} |")
    fmt = lambda xs: ", ".join("—" if x is None else f"{x:.2f}" for x in xs)
    md += ["", f"**Crossover** CV (this grid) {x_cv:.2f} · **independent test {x_te:.2f}**"
           + (f" (per fold {fmt(per_fold_te)}; SE ±{res['crossover_test_se']:.3f})" if res['crossover_test_se'] else ""),
           f"CV per fold: {fmt(per_fold_cv)}.", "",
           "Paired per-sample check on the test frames (errors of the five folds averaged per sample): fraction of "
           "samples where the linear estimator is better — "
           + ", ".join(f"m={x:g}: {float((lin_ps[i] < dl_ps[i]).mean()):.2f}" for i, x in enumerate(L)
                       if x in (3.0, 6.0, 6.5, 8.0, 10.0)) + "."]
    (out.parent / (out.name + ".md")).write_text("\n".join(md))
    print("\n".join(md))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", required=True, choices=["linear", "dl", "report"])
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--exp", default="e041")
    ap.add_argument("--folds", default="0,1,2,3,4",
                    help="dl phase: folds to score (default all five; added 2026-10-21 for fold-0-only runs, §8aw)")
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--train-dir", default=str(HERE / "data_kasi" / "g00"))
    ap.add_argument("--test-dir", default=str(HERE / "data_kasi" / "g05"))
    ap.add_argument("--features", default="sqrt")
    ap.add_argument("--pca-k", type=int, default=500)
    ap.add_argument("--pca-fit", type=int, default=3000)
    ap.add_argument("--chunk", type=int, default=2000)
    ap.add_argument("--out", default=str(HERE / "results" / "kasi" / "independent_g05"))
    ap.add_argument("--v2", action="store_true", help="linear recipe v2 (shared fits of linear_cache.py)")
    ap.add_argument("--levels", default=None, help="comma list replacing LEVELS (linear and dl phases)")
    ap.add_argument("--dl-dir", default=None, help="report: directory of dl_fold*.npz (default --out)")
    ap.add_argument("--ref-scans", default="crossover_g00_table,crossover_g00_confirm",
                    help="report: results/kasi/<name>_linear.csv files for the CV regression check")
    a = ap.parse_args()
    if a.levels:
        global LEVELS
        LEVELS = [round(float(x), 2) for x in a.levels.split(",")]
    {"linear": phase_linear, "dl": phase_dl, "report": phase_report}[a.phase](a)


if __name__ == "__main__":
    main()
