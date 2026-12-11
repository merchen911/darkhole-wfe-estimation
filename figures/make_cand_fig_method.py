#!/usr/bin/env python
"""Candidate figure "the method at work" (not yet numbered in the manuscript).

  a  schematic. One noisy coronagraphic dark-hole frame I (photon noise at magnitude m)
     -> log(1 + I)/10 -> convolutional network (U-Net++ decoder, EfficientNetV2-S encoder)
     -> dense wavefront-error (WFE) map, which is what is scored (the paired evaluation scores the
     unprojected map); the projection onto 33 Zernike modes (Noll j = 4-36) is drawn as a dashed
     side branch "not used for scoring" (integration pass 2026-10-22, findings F3/V12).
     Comparator: sqrt(I) -> PCA(500) -> ridge -> 33 coefficients, refit at each flux
     (the flux-matched linear estimator).
  b  one fold-0 validation frame at m = 3: noisy frame (photons, log scale), true WFE,
     flux-matched network prediction and its residual, flux-matched linear prediction and its
     residual. RMSE over the 1-pixel-eroded pupil annotated on the residual panels.
  c  the same frame at m = 9.
  Since 2026-12-07 the residuals of both rows share one colour scale, and the noisy frames carry
  the dark hole of Supplementary Fig. S1 (20-53 px from the peak) as dashed circles.

Data and procedure are those of the paired evaluation `verify_flux_matched_pair.py`
(RESULTS section 8aw), called through its own functions (load_net, net_predict, FLUX_MATCHED,
run_dir) and those of run_baselines / run_linear_matched_fit, never re-implemented:
fold 0; one validation noise draw per magnitude, rng seed 20261019 + round(10 m), over the whole
sorted validation set; the flux-matched linear estimator refitted exactly as there
(make_features("sqrt"), PCA(500) on 3,000 noisy training frames, ridge over all 8,000 noisy
training frames with a 10% inner holdout choosing the penalty, one rng stream seeded
42 * 7919 + fold); the fold-0 flux-matched networks (m = 3 and m = 9) run through net_predict
(log1p/10 input, reflect padding 6) on CPU. Metric: masked_rmse over the pupil eroded by one
pixel, in nm, per frame.

Sample choice (fixed rule): the frame whose flux-matched-network error at m = 3 in
results/flux_matched_pair_5fold.json (key "0:3.0", per_sample lists in sorted validation
order) is closest to the fold-0 median. With 2,000 frames the median is the mean of the two
middle order statistics, which are therefore exactly equidistant from it; the tie is broken by
the low-median convention (statistics.median_low). The same frame is shown at m = 9. The other
tied frame is drawn as a variant figure (--alt-png) so the effect of the tie-break is visible.

Regression check (fails loudly, tolerance TOL_NM): the recomputed per-frame errors of the shown
frame (network and linear, both m) must match the stored ones; with --check all (default) every
fold-0 validation frame is re-scored for both estimators at both m, which also reproduces the
stored fold-0 means.

Usage:  CUDA_VISIBLE_DEVICES="" python -B figures/make_cand_fig_method.py [--check all|N] [--cache X.pkl]
        -> results/cand_fig_method.png, results/cand_fig_method_alt_frame.png,
           results/cand_fig_method_numbers.md
"""
from __future__ import annotations
import sys as _sys
from pathlib import Path as _Path
_ROOT = _Path(__file__).resolve().parents[1]          # the repository root (README.md, "Layout")
_sys.path[:0] = [str(_ROOT / _d) for _d in ('linear', 'analysis', 'figures')] + [str(_ROOT)]   # code folders importable by name

import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""          # CPU only: the GPUs belong to running training

import argparse
import json
import pickle
import statistics
import time
from pathlib import Path

import numpy as np
import yaml

HERE = Path(__file__).resolve().parents[1]
R = HERE / "results"

import verify_flux_matched_pair as vfp             # noqa: E402
import run_baselines as rb                          # noqa: E402
import run_linear_matched_fit as rlm                # noqa: E402
import ulbench                                      # noqa: E402
import ulbench.zernike                              # noqa: E402

for _m, _where in ((vfp, HERE / "analysis"), (rb, HERE / "linear"), (rlm, HERE / "linear"), (ulbench, HERE / "ulbench"),
                   (ulbench.zernike, HERE / "ulbench")):
    if Path(_m.__file__).resolve().parent != _where:  # a stray copy on sys.path would shadow these
        raise SystemExit(f"{_m.__name__} imported from {_m.__file__}, expected {_where}")

FOLD = 0
LEVELS = (3.0, 9.0)
TOL_NM = 1e-3                                       # recomputed vs stored per-frame error, nm
STORED = R / "flux_matched_pair_5fold.json"
SUMMARY = R / "flux_matched_pair_5fold_summary.json"
V2 = False          # --v2: linear recipe v2 (shared fits of linear_cache.py) and the v2 Table 1 files
DPI = 300

# palette of make_figure_notebooks.py
TEAL, PLUM, AMBER, GREY, INK = "#0f766e", "#7c3aed", "#b45309", "#94a3b8", "#334155"
MUTED, RULE = "#64748b", "#cbd5e1"

# 2026-12-07: the dark hole is outlined on the noisy frames. The primary dataset does not record
# its focal-plane sampling, so the outline is not 4-14 lambda/D but the annulus measured on the mean frame for
# Supplementary Fig. S1 (`run_psf_geometry_viz.py` -> results/psf_geometry.md): 20-53 px from the peak at (90, 90).
# The values are read from that file and checked, not re-derived here.
PSF_GEOMETRY = R / "psf_geometry.md"


def dark_hole_geometry():
    import re
    t = PSF_GEOMETRY.read_text()
    pk = re.search(r"\| peak location \(row,col\) \| \((\d+),(\d+)\) \|", t)
    dh = re.search(r"\| dark annulus \(radii\) \| (\d+)-(\d+) px \|", t)
    if not (pk and dh):
        raise SystemExit(f"peak or dark annulus not found in {PSF_GEOMETRY}")
    cy, cx, r_in, r_out = int(pk[1]), int(pk[2]), int(dh[1]), int(dh[2])
    if (cy, cx, r_in, r_out) != (90, 90, 20, 53):
        raise SystemExit(f"{PSF_GEOMETRY}: peak ({cy},{cx}), annulus {r_in}-{r_out} px; the caption says (90,90), 20-53")
    return cy, cx, r_in, r_out


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# --------------------------------------------------------------------------- sample choice
def choose_sample(stored):
    fm3 = vfp.FLUX_MATCHED[3.0]
    a = np.asarray(stored[f"{FOLD}:3.0"]["per_sample"][fm3])
    med = float(np.median(a))
    lo, hi = statistics.median_low(a.tolist()), statistics.median_high(a.tolist())
    pos, pos_hi = int(np.flatnonzero(a == lo)[0]), int(np.flatnonzero(a == hi)[0])
    d = np.abs(a - med)
    return {"pos": pos, "pos_alt": pos_hi, "median": med, "n": len(a),
            "dist": float(abs(lo - med)), "dist_alt": float(abs(hi - med)),
            "nearest_positions": np.flatnonzero(d == d.min()).tolist(),
            "next_nearest": float(np.sort(d)[2])}


def pct_below(values, v):
    """Percentage of fold-0 frames with a strictly smaller error."""
    return 100.0 * float((np.asarray(values) < v).mean())


# --------------------------------------------------------------------------- computation
def compute(check):
    import torch
    from scipy.ndimage import binary_erosion
    from ulbench.zernike import build_basis
    torch.set_num_threads(12)
    device = "cpu"

    stored = json.loads(STORED.read_text())
    pick = choose_sample(stored)
    shown = [pick["pos"], pick["pos_alt"]]
    log(f"chosen position {pick['pos']} (median {pick['median']:.6f} nm; tied with {pick['pos_alt']})")

    cfg = yaml.safe_load((HERE / "base.yaml").read_text())
    run_cfg = yaml.safe_load((vfp.run_dir("e044") / "resolved_config.yaml").read_text())
    divisor = float(cfg.get("val_metric_divisor", 2.0e-7))
    seed = int(cfg.get("seed", 42))
    dd = Path(cfg["data_dir"])
    zmf = float(cfg.get("zero_mag_flux", 3.9e10))
    exps = float(cfg.get("exposure_time", 1e-3))
    feats = rlm.make_features("sqrt")
    nm = divisor * 1e9

    cam = np.load(dd / cfg["cam_file"], mmap_mode="r")
    mir = np.load(dd / cfg["mir_file"], mmap_mode="r")
    mask_full = np.load(dd / cfg["mask_file"]).astype(bool)
    mask_e1 = binary_erosion(mask_full, iterations=1)
    basis = build_basis(mask_full, jmin=int(cfg["zernike_jmin"]),
                        jmax=int(cfg["zernike_jmax"]), erode_px=int(cfg["zernike_erode_px"]))

    tr, va_ = rb.fold_split(cam.shape[0], 5, seed, FOLD)
    tr = np.sort(tr); va = np.sort(va_)
    cam_tr = np.asarray(cam[tr], dtype=np.float32)
    cam_va = np.asarray(cam[va], dtype=np.float32)
    y_va = np.asarray(mir[va], dtype=np.float64) / divisor
    C_train = np.concatenate([basis.fit_coeffs(np.asarray(mir[tr[s:s + 2000]], np.float64) / divisor)
                              for s in range(0, len(tr), 2000)], axis=0)
    C_true_shown = basis.fit_coeffs(y_va[shown])                      # [2,33], target units

    if check == "all":
        net_idx = np.arange(len(va))
    else:
        net_idx = np.unique(np.concatenate([shown, np.linspace(0, len(va) - 1, int(check)).round().astype(int)]))

    out = {"pick": pick, "shown": shown, "dataset_index": [int(va[p]) for p in shown], "n_val": len(va),
           "n_train": len(tr), "true_nm": {p: y_va[p] * nm for p in shown}, "mask_e1": mask_e1,
           "mask_full": mask_full, "n_eroded_px": int(mask_e1.sum()), "n_pupil_px": int(mask_full.sum()),
           "levels": {}, "check": check, "data_dir": str(dd),
           "true_coeffs_nm": {p: C_true_shown[i] * nm for i, p in enumerate(shown)}}
    for L in LEVELS:
        t0 = time.time()
        fm = vfp.FLUX_MATCHED[L]
        st = stored[f"{FOLD}:{L}"]["per_sample"]
        # --- as verify_flux_matched_pair.main: one shared validation noise draw per level
        rng_va = np.random.default_rng(20261019 + int(round(L * 10)))
        noisy_va = rb.add_photon_noise_batch(cam_va, L, rng_va, zmf, exps)
        if V2:          # recipe v2: the cached fold-0 fit of Table 1
            import linear_cache as lc
            fit = lc.load("primary", FOLD, "F", "sqrt", L) or lc.fit(lc.FoldData("primary", FOLD), "F", "sqrt", L)
            alpha, inner_rmse, k_lin = fit["alpha"], fit["holdout_rmse"], fit["k"]
            coef_lin = lc.coeffs(fit, noisy_va, "sqrt")
        # --- as verify_flux_matched_pair.main: flux-matched linear refit (pca_k 500, pca_fit 3000, chunk 2000)
        if not V2:
            k_lin = 500
            rng = np.random.default_rng(seed * 7919 + FOLD)
            sub = rng.permutation(len(cam_tr))[:3000]
            mean_feat, V = rb.build_pca(feats(rb.add_photon_noise_batch(cam_tr[sub], L, rng, zmf, exps))
                                        .astype(np.float64), min(500, len(sub) - 1))
            mean_feat = mean_feat.astype(np.float32); V = V.astype(np.float32)
            Z = np.empty((len(cam_tr), V.shape[1]))
            for s in range(0, len(cam_tr), 2000):
                e = min(s + 2000, len(cam_tr))
                Z[s:e] = (feats(rb.add_photon_noise_batch(cam_tr[s:e], L, rng, zmf, exps)) - mean_feat) @ V
            zmean, zstd, cmean, Wr, alpha, inner_rmse = rb.ridge_fit(Z, C_train, rng, np.logspace(-3, 5, 17))
            del Z
            proj = (feats(noisy_va) - mean_feat) @ V
            coef_lin = ((proj - zmean) / zstd) @ Wr + cmean
        pred_lin = basis.expand(coef_lin).astype(np.float64)
        r_lin = rb.masked_rmse(pred_lin, y_va, mask_e1) * nm
        st_lin = np.asarray(st["linear"])
        dlin = np.abs(r_lin - st_lin)
        log(f"m={L:g}: linear refit alpha={alpha:g}; {len(va)} frames vs stored: max |diff| {dlin.max():.2e} nm; "
            f"fold mean {r_lin.mean():.4f} (stored {stored[f'{FOLD}:{L}']['linear_nm']:.4f})")

        # --- flux-matched network, fold 0, CPU
        net = vfp.load_net(fm, run_cfg, device, FOLD)
        pred_net = vfp.net_predict(net, noisy_va[net_idx], device)
        r_net = rb.masked_rmse(pred_net, y_va[net_idx], mask_e1) * nm
        st_net = np.asarray(st[fm])
        dnet = np.abs(r_net - st_net[net_idx])
        log(f"m={L:g}: {fm} on {len(net_idx)} frames vs stored: max |diff| {dnet.max():.2e} nm; mean "
            f"{r_net.mean():.4f} (stored subset mean {st_net[net_idx].mean():.4f}) ({time.time() - t0:.0f}s)")
        # network map projected onto the 33-mode basis (context only; the paired metric scores the dense map)
        coef_net = basis.fit_coeffs(pred_net)
        r_net_proj = rb.masked_rmse(basis.expand(coef_net).astype(np.float64), y_va[net_idx], mask_e1) * nm

        lv = {"fm": fm, "fm_run": vfp.run_dir(fm, FOLD).name, "alpha": float(alpha), "inner_rmse": float(inner_rmse),
              "k": int(k_lin),
              "photons": float(rb.photons_per_frame(L, zmf, exps)),
              "lin_maxdiff_all": float(dlin.max()), "lin_mean_recomputed": float(r_lin.mean()),
              "lin_mean_stored_fold": float(stored[f"{FOLD}:{L}"]["linear_nm"]),
              "net_maxdiff": float(dnet.max()), "n_net_checked": int(len(net_idx)),
              "net_mean_recomputed": float(r_net.mean()), "net_mean_stored_subset": float(st_net[net_idx].mean()),
              "net_mean_stored_fold": float(stored[f"{FOLD}:{L}"][f"{fm}_nm"]),
              "net_proj_mean": float(r_net_proj.mean()),
              "frames": {}}
        for p in shown:
            j = int(np.flatnonzero(net_idx == p)[0])
            lv["frames"][p] = {
                "noisy": noisy_va[p].copy(), "net_nm": pred_net[j] * nm, "lin_nm": pred_lin[p] * nm,
                "rmse_net": float(r_net[j]), "rmse_lin": float(r_lin[p]), "rmse_net_proj": float(r_net_proj[j]),
                "stored_net": float(st_net[p]), "stored_lin": float(st_lin[p]),
                "stored_e021": float(st["e021"][p]),
                "coef_net_nm": coef_net[j] * nm, "coef_lin_nm": coef_lin[p] * nm,
            }
        out["levels"][L] = lv
        del noisy_va, pred_lin, pred_net, net
    return out


def verify(out):
    """The figure is drawn only if the pipeline reproduces the stored paired evaluation."""
    bad = []
    for L, d in out["levels"].items():
        for p, f in d["frames"].items():
            for name, a, b in (("network", f["rmse_net"], f["stored_net"]), ("linear", f["rmse_lin"], f["stored_lin"])):
                if abs(a - b) > TOL_NM:
                    bad.append(f"m={L:g} frame {p} {name}: recomputed {a:.6f} vs stored {b:.6f} nm")
        if d["lin_maxdiff_all"] > TOL_NM:
            bad.append(f"m={L:g} linear, all frames: max |diff| {d['lin_maxdiff_all']:.2e} nm")
        if d["net_maxdiff"] > TOL_NM:
            bad.append(f"m={L:g} network, {d['n_net_checked']} frames: max |diff| {d['net_maxdiff']:.2e} nm")
    if bad:
        raise SystemExit("recomputation does not reproduce flux_matched_pair_5fold.json:\n  " + "\n  ".join(bad))
    log("recomputation reproduces the stored paired evaluation")


# --------------------------------------------------------------------------- figure
def sci(n, sig=2):
    e = int(np.floor(np.log10(n)))
    return f"{n / 10 ** e:.{sig - 1}f}", e


def draw_schematic(ax):
    """Panel a, drawn for the manuscript's text width (130.7 mm) with 8 pt text (2026-11-16).
    Axis units: x 0-100 over the panel width, y 0-32 over its height."""
    from matplotlib.patches import FancyBboxPatch
    ax.set_xlim(0, 100); ax.set_ylim(0, 32); ax.axis("off")
    fs = 8.0

    def box(x, y, w, h, text, ec, fc="white", lw=1.0, ls="-", tc=INK, weight="normal"):
        ax.add_patch(FancyBboxPatch((x, y - h / 2), w, h, boxstyle="round,pad=0,rounding_size=1.0",
                                    fc=fc, ec=ec, lw=lw, ls=ls, mutation_aspect=0.6))
        ax.text(x + w / 2, y, text, ha="center", va="center", fontsize=fs, color=tc, linespacing=1.15,
                fontweight=weight)
        return (x, x + w, y)

    def arrow(x0, x1, y, color, ls="-"):
        ax.annotate("", xy=(x1, y), xytext=(x0, y),
                    arrowprops=dict(arrowstyle="-|>", color=color, lw=1.0, mutation_scale=7, ls=ls,
                                    shrinkA=0, shrinkB=0))

    def chain(x, y, parts, va):
        """Consecutive text pieces [(text, colour, weight, size, gap_points)] on one baseline."""
        prev = ax.text(x, y, parts[0][0], ha="left", va=va, fontsize=fs, color=parts[0][1], fontweight=parts[0][2])
        for p in parts[1:]:
            prev = ax.annotate(p[0], xy=(1, 0 if va == "bottom" else 1), xycoords=prev,
                               xytext=(p[4] if len(p) > 4 else 0, 0), textcoords="offset points", ha="left",
                               va=va, fontsize=fs, color=p[1], fontweight=p[2])
        return prev

    yN, yL, h = 20.5, 9.5, 8.0
    yc = (yN + yL) / 2
    inp = box(0.3, yc, 15.5, 12.0, "Single noisy\ndark-hole\nframe $I$\n(magnitude $m$)", ec=INK, fc="#f1f5f9")
    xf = inp[1] + 1.6                                       # fork
    ax.plot([inp[1], xf], [yc, yc], color=INK, lw=1.0)
    ax.plot([xf, xf], [yL, yN], color=INK, lw=1.0)

    cols = [(20.0, 15.0), (37.5, 21.0), (61.0, 18.0), (81.6, 18.2)]   # (x, width) of the four stages
    nb = [box(cols[0][0], yN, cols[0][1], h, "log(1 + $I$)/10", PLUM),
          box(cols[1][0], yN, cols[1][1], h, "U-Net++\nEfficientNetV2-S", PLUM, fc="#f5f3ff"),
          box(cols[2][0], yN, cols[2][1], h, "Dense WFE map\n(scored)", PLUM, lw=1.8),
          # the projection onto the coefficients is used only in the coefficient-space analyses (Fig. 3)
          box(cols[3][0], yN, cols[3][1], h, "33 Zernike\ncoefficients\n(coefficient space)", MUTED, ls="--", tc=MUTED)]
    lb = [box(cols[0][0], yL, cols[0][1], h, r"$\sqrt{I}$", AMBER),
          box(cols[1][0], yL, cols[1][1], h, "PCA\n(rank chosen\nat each flux)" if V2 else "PCA\n(500 components)",
              AMBER, fc="#fffbeb"),
          box(cols[2][0], yL, cols[2][1], h, "Ridge\nregression", AMBER, fc="#fffbeb"),
          box(cols[3][0], yL, cols[3][1], h, "33 Zernike\ncoefficients\n→ map (scored)", AMBER, lw=1.8)]
    # The network is scored on its DENSE map, exactly as in the paired evaluation
    # (verify_flux_matched_pair.net_predict returns y["map"]; no projection). The projection is a side
    # branch, drawn dashed and muted (findings F3 / V12).
    for row, y, c in ((nb, yN, PLUM), (lb, yL, AMBER)):
        arrow(xf, row[0][0], y, c)
        for i_, (a_, b_) in enumerate(zip(row[:-1], row[1:])):
            side = row is nb and i_ == 2
            arrow(a_[1], b_[0], y, MUTED if side else c, ls="--" if side else "-")

    # branch labels: bold name, then the two training regimes (network) / the fit protocol (linear)
    chain(0.3, yN + h / 2 + 4.6, [("Convolutional network", INK, "bold")], va="bottom")
    chain(0.3, yN + h / 2 + 0.8, [("■", PLUM, "normal"), (" F-network (b, c), trained at one $m$", MUTED, "normal"),
                                  ("■", TEAL, "normal", fs, 9), (" R-network, trained on $m$ = 3–10", MUTED, "normal")],
          va="bottom")
    chain(0.3, yL - h / 2 - 0.8, [("Linear reconstructor", INK, "bold"), ("■", AMBER, "normal", fs, 9),
                                  (" F-linear (b, c), fitted at each $m$", MUTED, "normal")], va="top")


def make_figure(out, pos, path_png):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import figtext; figtext.install()  # Liberation Sans and sentence-case labels on every savefig (figtext.py)
    from matplotlib.colors import LogNorm, TwoSlopeNorm

    plt.rcParams.update({"font.size": 7.5, "font.family": figtext.FAMILY, "axes.linewidth": 0.6,
                         "xtick.labelsize": 6.3, "ytick.labelsize": 6.3, "xtick.major.width": 0.5,
                         "ytick.major.width": 0.5, "xtick.major.size": 2, "ytick.major.size": 2})
    mask = out["mask_e1"]
    true = out["true_nm"][pos]
    levels = [(L, d, d["frames"][pos]) for L, d in out["levels"].items()]

    # One WFE scale for every WFE panel (true and both predictions, both rows), symmetric about 0.
    # The scale is the 99.5th percentile of |true WFE| over the eroded pupil, rounded up to 10 nm:
    # a few rim pixels reach much larger values and would wash the maps out. Clipped fractions reported.
    wlim = float(np.ceil(np.percentile(np.abs(true[mask]), 99.5) / 10.0) * 10.0)
    clip = {"true WFE": float((np.abs(true[mask]) > wlim).mean())}
    for L, d, f in levels:
        clip[f"network m = {L:g}"] = float((np.abs(f["net_nm"][mask]) > wlim).mean())
        clip[f"linear m = {L:g}"] = float((np.abs(f["lin_nm"][mask]) > wlim).mean())

    # 2026-11-16: drawn at the manuscript's text width (31pc = 130.7 mm) with 8 pt text. Columns of
    # b, c: noisy frame | true WFE | estimates (F-network, F-linear) | residuals (F-network, F-linear),
    # so maps that share a colour scale sit side by side and each scale is one horizontal bar below them.
    W = 31 * 12 / 72.27
    s, g_big, g_small = 0.78, 0.12, 0.04             # map side and gaps (inches)
    xs = [0.05]
    for g in (g_big, g_small, g_small, g_big, g_small):
        xs.append(xs[-1] + s + g)                    # 0 noisy, 1 true, 2/3 estimates, 4/5 residuals
    cb_h, cb_gap = 0.06, 0.22                        # bar height; bar top sits cb_gap below the maps
    row_y = [2.26, 0.62]                             # map bottoms, rows b and c
    top_b = row_y[0] + s
    y_a = top_b + 0.62                               # bottom of the schematic
    H = y_a + 1.90
    fig = plt.figure(figsize=(W, H))
    fx = lambda x: x / W                             # noqa: E731
    fy = lambda y: y / H                             # noqa: E731
    letter = dict(fontsize=8, fontweight="bold", va="top", ha="left", color="black")

    # ---- panel a
    axa = fig.add_axes([fx(0.05), fy(y_a), fx(W - 0.10), fy(1.86)])
    draw_schematic(axa)
    fig.text(fx(0.0), fy(H - 0.0), "a", **letter)

    cm_w = plt.get_cmap("RdBu_r").copy(); cm_w.set_bad("white")
    cm_p = plt.get_cmap("magma").copy(); cm_p.set_bad(cm_p(0.0)); cm_p.set_under(cm_p(0.0))

    def hbar(im, x0_, x1_, yb_, label, ticks, **kw):
        cax = fig.add_axes([fx(x0_), fy(yb_ - cb_gap - cb_h), fx(x1_ - x0_), fy(cb_h)])
        cb = fig.colorbar(im, cax=cax, orientation="horizontal", ticks=ticks, **kw)
        cb.ax.tick_params(length=2, pad=1)
        cb.outline.set_linewidth(0.4)
        cb.set_label(label, labelpad=1)
        return cb

    # 2026-12-07: one residual scale for both rows, so that the residuals at the two fluxes can be
    # compared directly (was one scale per row); the largest |residual| of either estimator in either row sets it.
    rmax_all = max(max(np.abs(f["net_nm"][mask] - true[mask]).max(), np.abs(f["lin_nm"][mask] - true[mask]).max())
                   for _, _, f in levels)
    rlim = float(np.ceil(rmax_all)) if rmax_all < 10 else float(np.ceil(rmax_all / 5.0) * 5.0)
    dh_cy, dh_cx, dh_rin, dh_rout = dark_hole_geometry()
    from matplotlib.patches import Circle

    plotted = {"wlim": wlim, "clip": clip, "rlim": rlim, "rmax_all": float(rmax_all),
               "dark_hole": (dh_cy, dh_cx, dh_rin, dh_rout), "rows": []}
    for r, (L, d, f) in enumerate(levels):
        yb = row_y[r]
        res_net = f["net_nm"] - true                 # residual = prediction - truth
        res_lin = f["lin_nm"] - true
        rmax = max(np.abs(res_net[mask]).max(), np.abs(res_lin[mask]).max())

        ax = fig.add_axes([fx(xs[0]), fy(yb), fx(s), fy(s)])
        frame = np.where(f["noisy"] > 0, f["noisy"], np.nan)          # zero counts -> lowest colour
        vmax = float(f["noisy"].max())
        im = ax.imshow(frame, origin="lower", cmap=cm_p, interpolation="nearest", norm=LogNorm(vmin=1.0, vmax=vmax))
        lims = (ax.get_xlim(), ax.get_ylim())
        for rad in (dh_rin, dh_rout):                # dark hole, 20-53 px from the peak (Supplementary Fig. S1)
            ax.add_patch(Circle((dh_cx, dh_cy), rad, fill=False, ec="white", lw=0.6, ls=(0, (2.0, 1.4))))
        ax.set_xlim(*lims[0]); ax.set_ylim(*lims[1])
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_linewidth(0.4)
        dec = [10 ** k for k in range(0, int(np.floor(np.log10(vmax))) + 1)]
        hbar(im, xs[0], xs[0] + s, yb, "Photons per pixel", dec if len(dec) <= 3 else dec[::2])

        panels = [(true, wlim, None), (f["net_nm"], wlim, None), (f["lin_nm"], wlim, None),
                  (res_net, rlim, f["rmse_net"]), (res_lin, rlim, f["rmse_lin"])]
        for c, (arr, lim, rm) in enumerate(panels, start=1):
            ax = fig.add_axes([fx(xs[c]), fy(yb), fx(s), fy(s)])
            im = ax.imshow(np.where(mask, arr, np.nan), origin="lower", cmap=cm_w, interpolation="nearest",
                           norm=TwoSlopeNorm(vcenter=0.0, vmin=-lim, vmax=lim))
            ax.contour(mask.astype(float), levels=[0.5], colors=RULE, linewidths=0.5)
            ax.set_xticks([]); ax.set_yticks([]); ax.axis("off")
            if rm is not None:
                ax.text(0.5, -0.02, f"RMSE {rm:.2f} nm", transform=ax.transAxes, ha="center", va="top", color=INK)
            if c == 1:
                im_w = im
            if c == 4:
                im_r = im
        if r == len(levels) - 1:                     # one residual bar, below the last row, as for the WFE maps
            hbar(im_r, xs[4], xs[5] + s, yb, "Residual [nm] (rows b and c)", [-rlim, 0, rlim])

        mant, ex = sci(d["photons"])
        lab = f"$m$ = {L:g}  ·  {mant} × 10$^{{{ex}}}$ photons per frame"
        ly = yb + s + (0.40 if r == 0 else 0.06)
        fig.text(fx(0.0), fy(ly + 0.13), "bc"[r], **letter)
        fig.text(fx(0.17), fy(ly), lab, va="bottom", ha="left", color=INK)
        plotted["rows"].append({
            "L": L, "label": f"m = {L:g} · {mant} x 10^{ex} photons per frame", "rmax": float(rmax),
            "noisy_max": float(f["noisy"].max()), "noisy_sum": float(f["noisy"].sum()),
            "frac_zero": float((f["noisy"] == 0).mean()),
            "map_stats": {k: (float(np.sqrt((a[mask] ** 2).mean())), float(a[mask].min()), float(a[mask].max()))
                          for k, a in (("true WFE", true), ("network prediction", f["net_nm"]),
                                       ("network residual", res_net), ("linear prediction", f["lin_nm"]),
                                       ("linear residual", res_lin))},
            "rmse_net": f["rmse_net"], "rmse_lin": f["rmse_lin"]})

    w_ticks = [-wlim, -wlim / 2, 0, wlim / 2, wlim]
    hbar(im_w, xs[1], xs[3] + s, row_y[1], "WFE [nm] (rows b and c)", w_ticks, extend="both")

    # column titles (row b): estimator names in their colours, grouped under "Estimate" / "Residual"
    ty = top_b + 0.03
    for c, t, col in ((0, "Noisy frame", INK), (1, "True WFE", INK), (2, "F-network", PLUM), (3, "F-linear", AMBER),
                      (4, "F-network", PLUM), (5, "F-linear", AMBER)):
        fig.text(fx(xs[c] + s / 2), fy(ty), t, ha="center", va="bottom", color=col,
                 fontweight="bold" if c >= 2 else "normal")
    gy = ty + 0.17
    for (c0, c1, txt) in ((2, 3, "Estimate"), (4, 5, "Residual")):
        xa, xb = xs[c0], xs[c1] + s
        fig.add_artist(plt.Line2D([fx(xa), fx(xb)], [fy(gy), fy(gy)], color=INK, lw=0.8, solid_capstyle="butt"))
        fig.text(fx((xa + xb) / 2), fy(gy + 0.03), txt, ha="center", va="bottom", color=INK)

    fig.savefig(path_png, dpi=DPI, facecolor="white", bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    from PIL import Image
    with Image.open(path_png) as im_:
        px = im_.size
    plotted.update(px=px, inches=(px[0] / DPI, px[1] / DPI))
    return plotted


# --------------------------------------------------------------------------- numbers file
def write_numbers(out, figs, path_md, png_main, png_alt):
    p = out["pick"]
    stored = json.loads(STORED.read_text())
    summ = json.loads(SUMMARY.read_text())
    pos, alt = out["shown"]
    lines = [
        "# Candidate figure \"the method at work\": every plotted and annotated value",
        "",
        f"Generated {time.strftime('%Y-%m-%d %H:%M')} by `make_cand_fig_method.py` -> `results/{Path(png_main).name}` "
        f"(variant with the other tied frame: `results/{Path(png_alt).name}`).",
        "Protocol: paired evaluation of `verify_flux_matched_pair.py` (RESULTS §8aw), fold 0, recomputed here on CPU.",
        "Metric: map-space RMSE over the pupil eroded by one pixel (`run_baselines.masked_rmse`), one frame, nm.",
        f"Inputs: `{out['data_dir']}/raw_cam.npy`, `raw_mir.npy`, `mask.npy`; checkpoints "
        + ", ".join(f"`results/runs/{d['fm_run']}/checkpoints/best.ckpt`" for d in out["levels"].values())
        + f"; stored per-frame errors `results/{STORED.name}`.",
        "",
        "## Sample choice",
        "",
        f"- Rule: the fold-0 validation frame whose flux-matched-network error at m = 3 (key `0:3.0`, per_sample "
        f"`{vfp.FLUX_MATCHED[3.0]}`) is closest to the fold-0 median.",
        f"- Fold-0 median: {p['median']:.6f} nm over {p['n']} frames. With an even count it is the mean of the 1,000th "
        f"and 1,001st order statistics, so both are exactly equidistant from it ({p['dist']:.4e} and "
        f"{p['dist_alt']:.4e} nm; nearest positions {p['nearest_positions']}; the next-nearest frame is "
        f"{p['next_nearest']:.4e} nm away).",
        f"- Tie broken by the low-median convention (`statistics.median_low`): **position {pos}** in the sorted fold-0 "
        f"validation list = **dataset index {out['dataset_index'][0]}** in `raw_cam.npy` / `raw_mir.npy`. "
        f"The other tied frame (position {alt}, dataset index {out['dataset_index'][1]}) is drawn in the variant figure.",
        "",
        f"Stored per-frame errors (`{STORED.name}`); in brackets the percentile = % of the 2,000 fold-0 "
        "frames with a strictly smaller error for the same estimator at the same m.",
        "",
        "| frame | m | photons/frame | flux-matched network [nm] (pct) | flux-matched linear [nm] (pct) | "
        "range-trained network [nm] (pct) | linear / flux-matched network, this frame |",
        "|---|---|---|---|---|---|---|",
    ]
    for tag, q in ((f"shown, position {pos}", pos), (f"variant, position {alt}", alt)):
        for Lv, d in out["levels"].items():
            st = stored[f"{FOLD}:{Lv}"]["per_sample"]
            net, lin, e21 = st[d["fm"]], st["linear"], st["e021"]
            lines.append(f"| {tag} | {Lv:g} | {d['photons']:.4g} | {net[q]:.4f} ({pct_below(net, net[q]):.2f}) | "
                         f"{lin[q]:.4f} ({pct_below(lin, lin[q]):.2f}) | {e21[q]:.4f} ({pct_below(e21, e21[q]):.2f}) | "
                         f"{lin[q] / net[q]:.3f} |")
    lines += ["", "Fold-0 context (stored, all 2,000 frames):", ""]
    for Lv, d in out["levels"].items():
        st = stored[f"{FOLD}:{Lv}"]
        ps = st["per_sample"]
        lines.append(f"- m = {Lv:g}: mean flux-matched network {st[d['fm'] + '_nm']:.4f} nm, flux-matched linear "
                     f"{st['linear_nm']:.4f} nm (ratio {st['linear_over_' + d['fm']]:.3f}); medians "
                     f"{np.median(ps[d['fm']]):.4f} / {np.median(ps['linear']):.4f} nm; fraction of frames where the "
                     f"flux-matched network is better {st['frac_samples_' + d['fm'] + '_better']:.3f}. Five-fold "
                     f"(`{SUMMARY.name}`): linear {summ[str(Lv)]['linear'][0]:.3f} ± "
                     f"{summ[str(Lv)]['linear'][1]:.3f}, flux-matched network {summ[str(Lv)]['flux_matched'][0]:.3f} ± "
                     f"{summ[str(Lv)]['flux_matched'][1]:.3f} nm.")
    lines += [
        "",
        "## Annotated values (residual panels): recomputed here vs stored",
        "",
        "| figure | row | m | estimator | annotated [nm] | recomputed [nm] | stored [nm] | abs diff [nm] |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for fname, q in ((Path(png_main).name, pos), (Path(png_alt).name, alt)):
        for row, (Lv, d) in zip("bc", out["levels"].items()):
            f = d["frames"][q]
            for name, rk, sk in (("flux-matched network", "rmse_net", "stored_net"),
                                 ("flux-matched linear", "rmse_lin", "stored_lin")):
                lines.append(f"| {fname} | {row} | {Lv:g} | {name} | {f[rk]:.2f} | {f[rk]:.6f} | {f[sk]:.6f} | "
                             f"{abs(f[rk] - f[sk]):.2e} |")
    lines += ["", f"## Regression check (tolerance {TOL_NM:g} nm per frame)", ""]
    for Lv, d in out["levels"].items():
        lines.append(f"- m = {Lv:g}: flux-matched linear refit (rank {d.get('k', 500)}, ridge alpha {d['alpha']:g}, chosen on the 10% inner "
                     f"holdout) re-scores all {out['n_val']} fold-0 frames, max |diff| vs stored {d['lin_maxdiff_all']:.2e} nm; "
                     f"fold mean {d['lin_mean_recomputed']:.4f} nm vs stored {d['lin_mean_stored_fold']:.4f}.")
        lines.append(f"- m = {Lv:g}: flux-matched network (`{d['fm_run']}`, CPU) re-scores {d['n_net_checked']} frames, "
                     f"max |diff| vs stored {d['net_maxdiff']:.2e} nm; mean {d['net_mean_recomputed']:.4f} nm vs stored "
                     f"{d['net_mean_stored_subset']:.4f} (stored fold-0 mean over all frames {d['net_mean_stored_fold']:.4f}).")
    lines += [
        "",
        "Context, not plotted: projecting the flux-matched network's dense map onto the 33-mode basis "
        "(least squares over the eroded pupil) and expanding back gives a fold-0 mean RMSE of "
        + ", ".join(f"{d['net_proj_mean']:.4f} nm at m = {Lv:g} (dense map {d['net_mean_recomputed']:.4f})"
                    for Lv, d in out["levels"].items())
        + f" over the {out['levels'][3.0]['n_net_checked']} re-scored frames; shown frame: "
        + ", ".join(f"{d['frames'][pos]['rmse_net_proj']:.4f} vs {d['frames'][pos]['rmse_net']:.4f} nm at m = {Lv:g}"
                    for Lv, d in out["levels"].items())
        + ". The figure and all published numbers use the dense map.",
        "",
    ]
    for tag, key in (("Shown figure", "main"), ("Variant figure", "alt")):
        sc = figs[key]
        q = pos if key == "main" else alt
        tr = out["true_nm"][q]
        m = out["mask_e1"]
        lines += [f"## Display scales and plotted map statistics: {tag.lower()} (position {q})", "",
                  f"- WFE panels (true, both predictions, both rows) share one symmetric RdBu_r scale ±{sc['wlim']:g} nm "
                  "= 99.5th percentile of |true WFE| over the eroded pupil, rounded up to 10 nm; colour bar extended at "
                  "both ends. Fraction of eroded-pupil pixels beyond the scale: "
                  + ", ".join(f"{k} {100 * v:.2f}%" for k, v in sc["clip"].items())
                  + f". Max |true WFE| {np.abs(tr[m]).max():.1f} nm.",
                  f"- Residual panels (both estimators, both rows) share one symmetric RdBu_r scale ±{sc['rlim']:g} nm "
                  f"(largest |residual| of either estimator in either row over the eroded pupil {sc['rmax_all']:.2f} nm, "
                  "rounded up to 5 nm; nothing clipped); one colour bar below row c. Until 2026-12-07 each row had its own "
                  "scale.",
                  f"- Dark hole on the noisy frames: dashed white circles of radius {sc['dark_hole'][2]} and "
                  f"{sc['dark_hole'][3]} px about the peak of the mean frame at (row, col) = ({sc['dark_hole'][0]}, "
                  f"{sc['dark_hole'][1]}), the annulus of Supplementary Fig. S1 read from `results/psf_geometry.md`. "
                  "The primary dataset does not record its focal-plane sampling, so the annulus is not given in λ/D.",
                  ]
        for ri in sc["rows"]:
            lines.append(f"- Row m = {ri['L']:g} (label \"{ri['label']}\"): residual = prediction − truth on the shared "
                         f"scale (largest |residual| of the two estimators in this row over the eroded pupil "
                         f"{ri['rmax']:.2f} nm). Noisy frame: photons per pixel on a log scale from 1 to "
                         f"the frame maximum {ri['noisy_max']:.0f}; frame total {ri['noisy_sum']:.0f} photons (Poisson draw "
                         f"around N(m)); zero-count pixels ({100 * ri['frac_zero']:.1f}% of the frame) in the lowest colour.")
            lines.append("")
            lines.append("  | map (eroded pupil) | RMS [nm] | min [nm] | max [nm] |")
            lines.append("  |---|---|---|---|")
            for k, (rms, lo, hi) in ri["map_stats"].items():
                lines.append(f"  | {k} | {rms:.3f} | {lo:.2f} | {hi:.2f} |")
            lines.append("")
        lines.append(f"- Image: {sc['px'][0]} x {sc['px'][1]} px at {DPI} dpi = {sc['inches'][0]:.2f} x "
                     f"{sc['inches'][1]:.2f} in ({25.4 * sc['inches'][0]:.0f} x {25.4 * sc['inches'][1]:.0f} mm).")
        lines.append("")
    lines += [
        "## Conventions",
        "",
        f"- Maps are shown inside the pupil eroded by one pixel ({out['n_eroded_px']} px; full pupil {out['n_pupil_px']} px), "
        "the metric's region; white outside; grey contour = edge of that region.",
        "- Network prediction = the dense map output (as scored in the paired evaluation), not its Zernike projection; "
        "linear prediction = its 33 coefficients expanded on the same Zernike basis.",
        "- Photons per frame N(m) = 3.9e10 · 10^(-0.4 m) · 1e-3 (`base.yaml` zero_mag_flux, exposure_time): "
        + ", ".join(f"m = {Lv:g}: {d['photons']:.4g}" for Lv, d in out["levels"].items()) + ".",
        f"- Fold 0: {out['n_train']} training / {out['n_val']} validation frames; the linear estimator is refit on the "
        + ("fold-0 training split at each m by recipe v2 (`linear_recipe.py`: four noise draws of every training frame, PCA "
           "on draw 0 of all 8,000, rank and ridge penalty chosen together on a 10% inner holdout of the wavefronts)."
           if V2 else "fold-0 training split at each m (PCA on 3,000 noisy frames, ridge on all 8,000)."),
        "- Image orientation: `imshow(origin='lower')` for every panel (frames and maps alike).",
        "",
    ]
    Path(path_md).write_text("\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", default="all", help="'all' or N: network frames re-scored against the stored values")
    ap.add_argument("--cache", default=None, help="optional pickle to reuse the computation (re-plotting only)")
    ap.add_argument("--png", default=str(R / "cand_fig_method.png"))
    ap.add_argument("--alt-png", default=str(R / "cand_fig_method_alt_frame.png"))
    ap.add_argument("--md", default=str(R / "cand_fig_method_numbers.md"))
    ap.add_argument("--v2", action="store_true", help="linear recipe v2: cached fits and the v2 Table 1 files")
    a = ap.parse_args()
    if a.v2:
        global V2, STORED, SUMMARY
        V2, STORED, SUMMARY = True, R / "flux_matched_pair_5fold_v2.json", R / "flux_matched_pair_5fold_v2_summary.json"

    if a.cache and Path(a.cache).is_file():
        out = pickle.loads(Path(a.cache).read_bytes())
        log(f"loaded cached computation {a.cache}")
    else:
        out = compute(a.check)
        if a.cache:
            Path(a.cache).write_bytes(pickle.dumps(out))
    verify(out)
    figs = {"main": make_figure(out, out["shown"][0], a.png),
            "alt": make_figure(out, out["shown"][1], a.alt_png)}
    write_numbers(out, figs, a.md, a.png, a.alt_png)
    log(f"wrote {a.png}, {a.alt_png} and {a.md}")


if __name__ == "__main__":
    main()
