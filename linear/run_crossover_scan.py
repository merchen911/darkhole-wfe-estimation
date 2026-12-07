#!/usr/bin/env python
"""Where does the DL advantage actually begin? Crossover scan over S.M. 3.0-10.0.

Context. The magnitude-matched fairness check showed the headline "DL beats linear 3.26x"
was largely a protocol artifact: fitting ONE affine map across S.M.~U(3,10) forces it to
absorb a ~600x photon-scaling range it cannot represent, while a CNN can infer the flux from
the image. Refit the linear model AT the evaluation magnitude and it wins at bright flux
(S.M.3: 1.42 vs 1.88 nm) and loses at faint (S.M.10: 12.62 vs 8.07 nm).

Since the science target is FAINT stars, the useful question is not "who wins overall" but
**at which magnitude does the deep network start to pay for itself**. This scans the whole
S.M. 3.0-10.0 range in 0.1 steps with a magnitude-matched linear fit, compares against the
e021 noise sweep on the same grid, and locates the crossover.

Fold budget: the matched fit is extremely stable across folds (std 0.004-0.031 nm, vs a gap of
order nm), so a 1-fold scan localises the crossover; re-run with --folds 5 on a narrow bracket
to confirm. Iteration is folds-outer / levels-inner so the 1 GB training cube loads once per fold.

Output: results/crossover_scan.csv / .md / .png
"""
from __future__ import annotations
import sys as _sys
from pathlib import Path as _Path
_ROOT = _Path(__file__).resolve().parents[1]          # the repository root (README.md, "Layout")
_sys.path[:0] = [str(_ROOT / _d) for _d in ('linear', 'analysis', 'figures')] + [str(_ROOT)]   # code folders importable by name

import argparse
import csv
import time
from pathlib import Path

import numpy as np
import yaml

HERE = Path(__file__).resolve().parents[1]
R = HERE / "results"

from run_baselines import (
    log, fold_split, add_photon_noise_batch, feats_from_psf, build_pca, ridge_fit, masked_rmse,
)
from run_linear_matched_fit import make_features
from photon_axis import photons, add_photon_axis, fmt as photon_fmt


def dl_curve(exp="e021"):
    """Network masked-e1 RMSE [nm] vs magnitude, averaged over whatever folds are on disk."""
    rows = {}
    for rd in sorted((R / "runs").glob(f"{exp}-f*")):
        f = rd / "noise_sweep" / "noise_sweep_summary_by_magnitude.csv"
        if not f.is_file():
            continue
        for r in csv.DictReader(open(f)):
            if not r["noise_level"]:
                continue
            v = r.get("rmse_scaled_mean_e1")
            if v:
                rows.setdefault(round(float(r["noise_level"]), 2), []).append(float(v) * 1e9)
    return {k: float(np.mean(v)) for k, v in sorted(rows.items())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", type=int, default=1)
    ap.add_argument("--lo", type=float, default=3.0)
    ap.add_argument("--hi", type=float, default=10.0)
    ap.add_argument("--step", type=float, default=0.1)
    ap.add_argument("--pca-k", type=int, default=500)
    ap.add_argument("--pca-fit", type=int, default=3000)
    ap.add_argument("--chunk", type=int, default=2000)
    ap.add_argument("--features", default="log1p", choices=["log1p", "raw", "sqrt"],
                    help="feature map for the linear baseline (default log1p = CNN-matched)")
    ap.add_argument("--out", default=str(R / "crossover_scan"))
    ap.add_argument("--data-dir", default=None,
                    help="dataset dir with raw_cam/raw_mir/mask .npy (default: base.yaml data_dir)")
    ap.add_argument("--dl-exp", default="e021", help="network experiment whose noise sweep is compared")
    ap.add_argument("--levels", default=None,
                    help="comma list of magnitudes; overrides --lo/--hi/--step (0 = noiseless)")
    ap.add_argument("--v2", action="store_true",
                    help="linear recipe v2: read the shared fits of linear_cache.py (fitted there if missing) and score "
                         "them on the shared validation noise draw (seed 20261019 + 10 m); --pca-k/--pca-fit unused")
    ap.add_argument("--replot-from", default=None, metavar="CSV",
                    help="skip all fitting; redraw csv/md/png from an existing scan CSV "
                         "(use after changing only the presentation, e.g. adding an axis)")
    a = ap.parse_args()

    if a.replot_from:
        lin, std, dl = {}, {}, {}
        for r in csv.DictReader(open(a.replot_from)):
            L = float(r["level"])
            lin[L] = float(r["linear_matched_nm"]); std[L] = float(r["linear_std"])
            dl[L] = float(r[f"dl_{a.dl_exp}_nm"])
        common = sorted(lin)
        diff = [lin[L] - dl[L] for L in common]
        xover = None
        for i in range(1, len(common)):
            if diff[i - 1] < 0 <= diff[i]:
                x0, x1, d0, d1 = common[i - 1], common[i], diff[i - 1], diff[i]
                xover = x0 + (x1 - x0) * (-d0) / (d1 - d0)
                break
        log(f"replot from {a.replot_from}: {len(common)} levels, crossover "
            + (f"{xover:.2f}" if xover else "none"))
        emit(a, lin, std, dl, common, xover)
        return

    feats_from_psf = make_features(a.features)   # shadows the import on purpose

    from ulbench.zernike import build_basis
    from scipy.ndimage import binary_erosion

    cfg = yaml.safe_load((HERE / "base.yaml").read_text())
    divisor = float(cfg.get("val_metric_divisor", 2.0e-7))
    seed = int(cfg.get("seed", 42))
    dd = Path(a.data_dir or cfg["data_dir"])
    zmf = float(cfg.get("zero_mag_flux", 3.9e10))
    exps = float(cfg.get("exposure_time", 1e-3))

    cam = np.load(dd / cfg["cam_file"], mmap_mode="r")
    mir = np.load(dd / cfg["mir_file"], mmap_mode="r")
    n_samples = cam.shape[0]
    mask_full = np.load(dd / cfg["mask_file"]).astype(bool)
    mask_e1 = binary_erosion(mask_full, iterations=1)
    basis = build_basis(mask_full, jmin=int(cfg["zernike_jmin"]),
                        jmax=int(cfg["zernike_jmax"]), erode_px=int(cfg["zernike_erode_px"]))

    levels = ([round(float(x), 2) for x in a.levels.split(",")] if a.levels else
              [round(x, 2) for x in np.arange(a.lo, a.hi + 1e-9, a.step)])
    log(f"crossover scan: {len(levels)} levels {levels[0]}-{levels[-1]}, folds={a.folds}, "
        f"k={a.pca_k}, features={a.features}, data={dd}, dl={a.dl_exp}")
    per_fold = {L: [] for L in levels}

    if a.v2:
        import linear_cache as lc
        tag = "primary" if a.data_dir is None else Path(a.data_dir).name
        for fold in range(a.folds):
            t0 = time.time()
            fd = lc.FoldData(tag, fold)
            for i, L in enumerate(levels):
                fit = lc.fit(fd, "F", a.features, L)
                per_fold[L].append(float(fd.score(fit, fd.val_noisy(L), a.features).mean()))
                if i % 5 == 0 or i == len(levels) - 1:
                    log(f"fold {fold}: [{i+1}/{len(levels)}] S.M.{L:.1f} linear v2 {per_fold[L][-1]:.3f} nm "
                        f"(k={fit['k']}, alpha={fit['alpha']:g}; {time.time()-t0:.0f}s)")
            del fd

    for fold in ([] if a.v2 else range(a.folds)):
        t0 = time.time()
        tr, va_ = fold_split(n_samples, 5, seed, fold)
        cam_tr = np.asarray(cam[np.sort(tr)], dtype=np.float32)
        va = np.sort(va_)
        cam_va = np.asarray(cam[va], dtype=np.float32)
        y_va = np.asarray(mir[va], dtype=np.float64) / divisor
        C_train = np.concatenate([
            basis.fit_coeffs(np.asarray(mir[np.sort(tr)[s:s + 2000]], np.float64) / divisor)
            for s in range(0, len(tr), 2000)], axis=0)
        log(f"fold {fold}: cube loaded ({time.time()-t0:.0f}s)")

        for i, L in enumerate(levels):
            rng = np.random.default_rng(seed * 7919 + fold)
            sub = rng.permutation(len(cam_tr))[:a.pca_fit]
            noisy = add_photon_noise_batch(cam_tr[sub], L, rng, zmf, exps)
            mean_feat, V = build_pca(feats_from_psf(noisy).astype(np.float64),
                                     min(a.pca_k, len(sub) - 1))
            mean_feat = mean_feat.astype(np.float32); V = V.astype(np.float32)
            del noisy
            Z = np.empty((len(cam_tr), V.shape[1]))
            for s in range(0, len(cam_tr), a.chunk):
                e = min(s + a.chunk, len(cam_tr))
                Z[s:e] = (feats_from_psf(add_photon_noise_batch(
                    cam_tr[s:e], L, rng, zmf, exps)) - mean_feat) @ V
            zmean, zstd, cmean, Wr, alpha, _ = ridge_fit(Z, C_train, rng, np.logspace(-3, 5, 17))
            del Z
            se = 0.0; cnt = 0
            for s in range(0, len(cam_va), a.chunk):
                e = min(s + a.chunk, len(cam_va))
                proj = (feats_from_psf(add_photon_noise_batch(
                    cam_va[s:e], L, rng, zmf, exps)) - mean_feat) @ V
                pred = basis.expand(((proj - zmean) / zstd) @ Wr + cmean).astype(np.float64)
                se += masked_rmse(pred, y_va[s:e], mask_e1).sum(); cnt += (e - s)
            per_fold[L].append(se / cnt * divisor * 1e9)
            if i % 5 == 0 or i == len(levels) - 1:
                log(f"fold {fold}: [{i+1}/{len(levels)}] S.M.{L:.1f} "
                    f"linear {per_fold[L][-1]:.3f} nm ({time.time()-t0:.0f}s)")
        del cam_tr, cam_va
        log(f"fold {fold}: DONE ({time.time()-t0:.0f}s)")

    dl = dl_curve(a.dl_exp)
    lin = {L: float(np.mean(per_fold[L])) for L in levels}
    std = {L: float(np.std(per_fold[L], ddof=1)) if len(per_fold[L]) > 1 else 0.0 for L in levels}
    # the linear side on its own, every level and fold (written even when no network sweep exists yet)
    with open(Path(a.out).with_name(Path(a.out).name + "_linear.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["level", "linear_mean_nm", "linear_std_nm", "n_folds"] +
                   [f"fold{i}" for i in range(a.folds)])
        for L in levels:
            w.writerow([L, round(lin[L], 5), round(std[L], 5), len(per_fold[L])] +
                       [round(v, 5) for v in per_fold[L]])

    # crossover = first magnitude where DL becomes better (linear - DL changes sign)
    common = [L for L in levels if L in dl]
    diff = [lin[L] - dl[L] for L in common]          # >0 => DL better
    xover = None
    for i in range(1, len(common)):
        if diff[i - 1] < 0 <= diff[i]:
            x0, x1, d0, d1 = common[i - 1], common[i], diff[i - 1], diff[i]
            xover = x0 + (x1 - x0) * (-d0) / (d1 - d0)   # linear interpolation
            break

    emit(a, lin, std, dl, common, xover)


def emit(a, lin, std, dl, common, xover):
    """Write csv/md/png. Split out so --replot-from can redraw without refitting."""
    p = Path(a.out)
    with open(p.with_suffix(".csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["level", "photons_per_frame", "linear_matched_nm", "linear_std",
                    f"dl_{a.dl_exp}_nm", "ratio_lin_over_dl"])
        for L in common:
            w.writerow([f"{L:.1f}", f"{float(photons(L)):.4e}", round(lin[L], 4),
                        round(std[L], 4), round(dl[L], 4), round(lin[L] / dl[L], 4)])

    md = ["# Crossover scan — where does the deep network start to pay for itself?", "",
          f"Magnitude-MATCHED linear fit (model refit at each magnitude) vs the {a.dl_exp} network",
          "(one network trained across S.M. 3-10). Same folds/seed/noise/metric as the benchmark.",
          f"Grid {a.lo}-{a.hi} step {a.step}; folds = {a.folds}; "
          f"linear feature map = `{a.features}`"
          + (" (Anscombe variance-stabilising; the ablation winner — see"
             " `linear_feature_ablation.md`)." if a.features == "sqrt"
             else " (CNN-matched input; superseded by `sqrt`, see"
                  " `linear_feature_ablation.md`)." if a.features == "log1p"
             else "."), "",
          (f"**Crossover: S.M. ≈ {xover:.2f}**  (= **{photon_fmt(xover)} photons per frame** —"
           " quote this alongside the magnitude; it is the form that transfers to another"
           " instrument)") if xover else "**No crossover found in this range**",
          "", f"| S.M. | photons/frame | linear matched [nm] | DL {a.dl_exp} [nm] | linear/DL |",
          "|---|---|---|---|---|"]
    for L in common:
        if abs((L * 10) % 5) < 1e-6:      # every 0.5 for readability
            mark = " ←" if xover and abs(L - xover) < a.step else ""
            md.append(f"| {L:.1f} | {photon_fmt(L)} | {lin[L]:.3f} | {dl[L]:.3f} | "
                      f"{lin[L]/dl[L]:.2f}x{mark} |")
    md += ["", "Read: ratio < 1 means the *linear* reconstructor is better. The science case is the",
           "faint end, so the number that matters is the magnitude at which the ratio crosses 1 and",
           "how large the DL advantage becomes beyond it.",
           "", "Caveat: matched-fit gives the linear model a separate fit per magnitude while the",
           "network uses ONE model for the whole range - this comparison FAVOURS the baseline. A",
           "magnitude-matched CNN would be the fully symmetric test."]
    p.with_suffix(".md").write_text("\n".join(md))

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        TEAL, AMBER, INK = "#0f766e", "#b45309", "#334155"
        fig, ax = plt.subplots(1, 2, figsize=(12, 4.4))
        x = np.array(common)
        ax[0].plot(x, [lin[L] for L in common], "-", color=AMBER, lw=1.8, label="linear (magnitude-matched)")
        ax[0].plot(x, [dl[L] for L in common], "-", color=TEAL, lw=1.8, label=f"DL {a.dl_exp}")
        ax[0].set_yscale("log"); ax[0].set_ylabel("masked (1px-eroded) WFE RMSE [nm]")
        ax[1].plot(x, [lin[L] / dl[L] for L in common], "-", color=INK, lw=1.8)
        ax[1].axhline(1.0, color="#94a3b8", ls="--", lw=1.2)
        ax[1].set_ylabel("linear / DL   (>1 = DL better)")
        if xover:
            for b in ax:
                b.axvline(xover, color="#b91c1c", ls=":", lw=1.5)
            ax[1].annotate(f"crossover\nS.M. {xover:.2f}\n{photon_fmt(xover)} ph/frame",
                           xy=(xover, 1.0), xytext=(13, -34), textcoords="offset points",
                           fontsize=8.5, color="#b91c1c")
        for b in ax:
            b.set_xlabel("stellar magnitude  (fainter →)"); b.grid(alpha=.25)
            b.spines["right"].set_visible(False)
            add_photon_axis(b)          # magnitude is dataset-specific; photons transfer
        ax[0].legend(fontsize=8.5)
        fig.suptitle("Where the deep network starts to pay for itself "
                     "(magnitude-matched linear baseline)", fontsize=11, x=0.02, ha="left")
        fig.tight_layout(rect=[0, 0, 1, 0.90])
        fig.savefig(p.with_suffix(".png"), dpi=130, bbox_inches="tight")
        log(f"wrote {p.with_suffix('.png')}")
    except Exception as e:
        log(f"figure skipped: {e}")

    log("=" * 72)
    log(f"crossover S.M. = {xover:.2f}" if xover else "no crossover in range")
    for L in common:
        if abs((L * 10) % 10) < 1e-6:
            log(f"  S.M.{L:.1f}: linear {lin[L]:7.3f}  DL {dl[L]:7.3f}  ratio {lin[L]/dl[L]:.2f}")
    log(f"wrote {p.with_suffix('.md')}")


if __name__ == "__main__":
    main()
