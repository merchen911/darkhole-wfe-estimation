#!/usr/bin/env python
"""Photon-noise Cramér–Rao bound for the KASI g00 configuration, from the ±1 nm set (group 01) — RESULTS §8an.

Until now the paper compared two estimators with each other but had no absolute floor: the forward model
was unavailable, so no information bound could be computed (audit C2). Group 01 gives, at 100 real 20 nm
working points, the PSF with each of the 30 populated modes moved by +1 and −1 nm (unit-RMS OPD), so the
local response is a central difference — no forward model needed:

    J_k = [P(a + e_k) − P(a − e_k)] / 2 nm          (raw intensity per nm; float64 as delivered)

Noise model = the benchmark's: each frame is scaled to N(m) photons in total and Poisson-sampled, so
    mu = N I / S,  S = sum(I)  ->  d mu / d a_k = N (J_k / S − I sum(J_k) / S²)
    F_kl = sum_p (d mu_p/d a_k)(d mu_p/d a_l) / mu_p   (∝ N, so every bound below scales exactly as N^−1/2)

Bounds, all converted to the paper's metric (map RMS over the 1-px-eroded 144² pupil, nm):
  classical CRB   MSE_map >= tr(G F⁻¹),  G = B_e1ᵀ B_e1 / n_e1 (B = unit-RMS Zernike basis on the e1 pixels),
                  averaged over the 100 working points. Binds UNBIASED estimators only.
  van Trees       MSE_map >= tr(G (N E[F₁] + J_P)⁻¹), J_P = diag(1/σ_k²) from the delivered coefficient
                  variances — the Bayesian bound for an estimator that knows only the prior's covariance
                  (the true prior also fixes the radius, which this bound does NOT credit).
Estimators: the independent-test errors (group 05, 2,000 samples, 5 folds; `run_kasi_independent.py`),
reported as sqrt(mean MSE) to match a bound on MSE, with the paper's mean-RMSE alongside.

Usage:  python -B analysis/run_kasi_crb.py   ->  results/kasi/crb_g01.{md,json,png}
"""
from __future__ import annotations
import sys as _sys
from pathlib import Path as _Path
_ROOT = _Path(__file__).resolve().parents[1]          # the repository root (README.md, "Layout")
_sys.path[:0] = [str(_ROOT / _d) for _d in ('linear', 'analysis', 'figures')] + [str(_ROOT)]   # code folders importable by name

import json
from pathlib import Path

import numpy as np
from astropy.io import fits
from scipy.ndimage import binary_erosion

HERE = Path(__file__).resolve().parents[1]
SRC = HERE / "data" / "secondary"
OUT = HERE / "results" / "kasi" / "crb_g01"
IND = HERE / "results" / "kasi" / "independent_g05"
DL_DIR = IND                      # network npz files; --dl-dir when the linear files live elsewhere (recipe v2)
PERMODE = HERE / "results" / "kasi" / "permode_matched_g00.json"
ZMF, EXPS = 3.9e10, 1e-3
from ulbench.zernike import build_basis, noll_to_nm  # noqa: E402

NF = np.array([np.sqrt(noll_to_nm(j)[0] + 1) * (np.sqrt(2) if noll_to_nm(j)[1] != 0 else 1) for j in range(4, 34)])
EVEN = np.array([noll_to_nm(j)[0] % 2 == 0 for j in range(4, 34)])


def photons(m):
    return ZMF * 10 ** (-0.4 * m) * EXPS


def read_group(name, rows=None):
    """PSFs (float64) + SAMPLES table of a delivered group, optionally only the listed sample ids."""
    d = SRC / name
    files = sorted(d.glob("samples_*.fits"))
    psf, tab = [], []
    for f in files:
        a, b = (int(x) for x in f.stem.split("_")[1:3])
        want = None if rows is None else [r - a for r in rows if a <= r < b]
        if want is not None and not want:
            continue
        with fits.open(f, memmap=True) as h:
            p = h[0].data
            t = h["SAMPLES"].data
            idx = slice(None) if want is None else want
            psf.append(np.asarray(p[idx], np.float64))
            tab.append({k: np.asarray(t[k])[idx] for k in ("source_index_0based", "perturbed_noll",
                                                           "delta_coefficient_opd_nm")})
    return np.concatenate(psf), {k: np.concatenate([t[k] for t in tab]) for k in tab[0]}


def main():
    # ---- responses at the 100 working points ----
    P, T = read_group("01_mode_sensitivity")                     # [6000,144,144]
    src = T["source_index_0based"].reshape(100, 60)[:, 0]
    assert (T["source_index_0based"].reshape(100, 60) == src[:, None]).all()
    assert (T["perturbed_noll"].reshape(100, 60) == np.repeat(np.arange(4, 34), 2)[None]).all()
    assert (T["delta_coefficient_opd_nm"].reshape(100, 60) == np.tile([1.0, -1.0], 30)[None]).all()
    P = P.reshape(100, 30, 2, -1)
    J = (P[:, :, 0] - P[:, :, 1]) / 2.0                           # [100,30,npix] per nm
    base, Tb = read_group("00_gui_baseline_20nm", rows=sorted(src.tolist()))
    order = np.argsort(np.argsort(src))                           # read_group returns sorted ids
    base = base[order].reshape(100, -1)
    assert np.array_equal(Tb["source_index_0based"][order], src)
    curv = np.linalg.norm((P[:, :, 0] + P[:, :, 1] - 2 * base[:, None]), axis=2) / np.linalg.norm(2 * J, axis=2)

    # ---- Fisher information per photon (N = 1), benchmark normalisation and fixed-conversion variant ----
    S = base.sum(1)                                               # [100]
    mu1 = base / S[:, None]                                       # [100,npix]
    D = J / S[:, None, None] - mu1[:, None, :] * (J.sum(2) / S[:, None])[:, :, None]
    F1 = np.einsum("bkp,blp->bkl", D, D / mu1[:, None, :])        # [100,30,30]
    Sbar = float(np.mean(np.load(HERE / "data_kasi" / "g00" / "raw_cam.npy", mmap_mode="r").reshape(10000, -1)
                         .sum(1, dtype=np.float64)))
    Df = J / Sbar; muf = base / Sbar
    F1_fixed = np.einsum("bkp,blp->bkl", Df, Df / muf[:, None, :])

    # ---- metric: unit-RMS basis on the 144 e1 pupil (same pupil as the benchmark arrays) ----
    mask = np.load(HERE / "data_kasi" / "g00" / "mask.npy")
    e1 = binary_erosion(mask, iterations=1)
    bas = build_basis(mask, 4, 33, 1)
    Bfull = bas.B_full * NF                                       # [n_pupil,30] unit-RMS modes
    Be1 = Bfull[bas.fit_rows]
    assert Be1.shape[0] == e1.sum()
    G = Be1.T @ Be1 / Be1.shape[0]
    rms_full = np.sqrt((Bfull ** 2).mean(0))                      # per-mode pupil RMS on the full 144 pupil

    c00 = fits.getdata(SRC / "00_gui_baseline_20nm" / "coefficients_opd_m.fits").astype(np.float64) * 1e9
    JP = np.diag(1.0 / (c00 ** 2).mean(0))                        # Gaussian prior, matched per-mode variance
    Fbar = F1.mean(0)

    def bounds(m):
        N = photons(m)
        Ck = np.linalg.inv(N * F1)                                # [100,30,30]
        crb = float(np.sqrt(np.mean(np.einsum("kl,blk->b", G, Ck))))
        crb_fixed = float(np.sqrt(np.mean(np.einsum("kl,blk->b", G, np.linalg.inv(N * F1_fixed)))))
        Cvt = np.linalg.inv(N * Fbar + JP)
        vt = float(np.sqrt(np.trace(G @ Cvt)))
        per_mode = np.sqrt(np.mean(np.diagonal(Ck, axis1=1, axis2=2), axis=0)) * rms_full
        return crb, crb_fixed, vt, per_mode

    # ---- estimators on the independent set ----
    lin = [np.load(IND / f"linear_fold{k}.npz") for k in range(5)]
    dl = [np.load(DL_DIR / f"dl_fold{k}.npz") for k in range(5)]
    L = [float(x) for x in lin[0]["levels"]]
    rms = lambda fs, i: float(np.sqrt(np.mean([np.mean(f["test_per_sample"][i] ** 2) for f in fs])))
    mean = lambda fs, i: float(np.mean([f["test"][i] for f in fs]))

    rows = []
    for i, m in enumerate(L):
        if m == 0:
            continue
        crb, crbf, vt, pm = bounds(m)
        rows.append({"m": m, "photons": photons(m), "crb": crb, "crb_fixed_conversion": crbf, "van_trees": vt,
                     "linear_rms": rms(lin, i), "dl_rms": rms(dl, i),
                     "linear_mean_rmse": mean(lin, i), "dl_mean_rmse": mean(dl, i),
                     "crb_even_quad": float(np.sqrt((pm[EVEN] ** 2).sum())),
                     "crb_odd_quad": float(np.sqrt((pm[~EVEN] ** 2).sum())), "crb_per_mode": pm.tolist()})
    # per-mode estimator errors (matched-protocol per-mode decomposition, full-pupil convention)
    pmj = json.loads(PERMODE.read_text())
    live = [r for r in pmj["per_mode"] if r["live"]]
    est_pm = {}
    for m in (6.0, 8.0, 10.0):
        lv = np.array([r[f"linear_nm@{m:g}"] for r in live]); dv = np.array([r[f"dl_nm@{m:g}"] for r in live])
        est_pm[m] = {"lin_even": float(np.sqrt((lv[EVEN] ** 2).sum())), "lin_odd": float(np.sqrt((lv[~EVEN] ** 2).sum())),
                     "dl_even": float(np.sqrt((dv[EVEN] ** 2).sum())), "dl_odd": float(np.sqrt((dv[~EVEN] ** 2).sum()))}

    info_even = float(np.mean([np.trace(f[np.ix_(EVEN, EVEN)]) for f in F1]))
    info_odd = float(np.mean([np.trace(f[np.ix_(~EVEN, ~EVEN)]) for f in F1]))
    res = {"working_points": src.tolist(), "central_difference_curvature_ratio_median": float(np.median(curv)),
           "central_difference_curvature_ratio_p95": float(np.quantile(curv, .95)),
           "frame_sum_cv_working_points": float(S.std() / S.mean()), "rows": rows, "per_mode_estimators": est_pm,
           "fisher_trace_even_over_odd": info_even / info_odd,
           "fisher_condition_median": float(np.median([np.linalg.cond(f) for f in F1]))}
    # ---- independent check through a different code path (benchmark noise function + map rendering) ----
    # Oracle locally-linear estimator a_hat = F^-1 D_N^T diag(1/mu)(n - mu) at a working point; its covariance is
    # F^-1 exactly, so its Monte-Carlo map error must reproduce the bound if the normalisation derivative, the
    # units and the e1 metric are all right. Noise from run_baselines.add_photon_noise_batch (frame-sum scaling).
    from run_baselines import add_photon_noise_batch
    bas36 = build_basis(mask, 4, 36, 1)
    mc = []
    rng = np.random.default_rng(20261015)
    for b in (0, 37, 81):
        for m in (5.0, 8.0, 10.0):
            N = photons(m)
            mu = N * mu1[b]; DN = N * D[b]; Finv = np.linalg.inv(N * F1[b])
            noisy = add_photon_noise_batch(np.repeat(base[b][None], 2000, 0).reshape(2000, 144, 144), m, rng, ZMF, EXPS)
            ahat = (noisy.reshape(2000, -1) - mu) @ (DN / mu).T @ Finv.T          # [2000,30] nm (unit-RMS)
            c36 = np.zeros((2000, 33)); c36[:, :30] = ahat * NF
            maps = bas36.expand(c36)                                               # nm
            mc_rmse = float(np.sqrt(np.mean(maps[:, e1] ** 2)))
            bound = float(np.sqrt(np.trace(G @ Finv)))
            mc.append({"point": int(b), "m": m, "monte_carlo": mc_rmse, "bound": bound, "ratio": mc_rmse / bound})
    res["monte_carlo_check"] = mc
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.with_suffix(".json").write_text(json.dumps(res, indent=1))

    md = ["# Photon-noise Cramér–Rao bound — KASI g00 configuration (group 01, ±1 nm)", "",
          "100 working points (real 20 nm samples) × 30 modes, central-difference response, Poisson noise with the "
          "benchmark's per-frame photon normalisation. Map RMS over the e1 144² pupil [nm]. Estimators = the "
          "independent test (group 05, 2,000 samples, 5 folds) as √(mean MSE), the paper's mean RMSE in brackets.", "",
          f"Central-difference check: ‖P₊+P₋−2P₀‖/‖P₊−P₋‖ median {res['central_difference_curvature_ratio_median']:.3f}"
          f" (p95 {res['central_difference_curvature_ratio_p95']:.3f}); Fisher condition number median "
          f"{res['fisher_condition_median']:.3g}.", "",
          "| m | photons/frame | CRB (unbiased) | van Trees (Gaussian prior) | linear | network | linear/CRB | network/CRB |",
          "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        if r["m"] in (3.0, 5.0, 6.0, 6.5, 7.0, 8.0, 9.0, 10.0):
            md.append(f"| {r['m']:g} | {r['photons']:.2e} | {r['crb']:.3f} | {r['van_trees']:.3f} | "
                      f"{r['linear_rms']:.3f} ({r['linear_mean_rmse']:.3f}) | {r['dl_rms']:.3f} ({r['dl_mean_rmse']:.3f}) | "
                      f"{r['linear_rms'] / r['crb']:.2f} | {r['dl_rms'] / r['crb']:.2f} |")
    md += ["", "Per radial-order parity (quadrature over 15 modes, full-pupil convention, nm):", "",
           "| m | CRB even | CRB odd | linear even / odd | network even / odd |", "|---|---|---|---|---|"]
    for r in rows:
        if r["m"] in est_pm:
            e = est_pm[r["m"]]
            md.append(f"| {r['m']:g} | {r['crb_even_quad']:.3f} | {r['crb_odd_quad']:.3f} | "
                      f"{e['lin_even']:.3f} / {e['lin_odd']:.3f} | {e['dl_even']:.3f} / {e['dl_odd']:.3f} |")
    md += ["", "Independent check (oracle locally-linear estimator, benchmark noise function, map rendered with the "
           "benchmark basis, 2,000 Poisson realisations): Monte-Carlo / bound = "
           + ", ".join(f"{r['ratio']:.3f}" for r in res["monte_carlo_check"]) + "."]
    md += ["", f"Fisher information per photon, even/odd trace ratio: {res['fisher_trace_even_over_odd']:.3f}.",
           f"Frame-sum CV over the working points {res['frame_sum_cv_working_points']:.3f}; the fixed-conversion "
           "variant (μ = N·I/S̄) is in the JSON (`crb_fixed_conversion`)."]
    OUT.with_suffix(".md").write_text("\n".join(md))
    print("\n".join(md))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    x = np.array([r["m"] for r in rows])
    fig, ax = plt.subplots(figsize=(6.8, 4.4))
    ax.plot(x, [r["linear_rms"] for r in rows], "s-", color="#b45309", ms=3.5, lw=1.6, label="linear (flux-matched √I)")
    ax.plot(x, [r["dl_rms"] for r in rows], "^-", color="#0f766e", ms=3.5, lw=1.6, label="network e041")
    ax.plot(x, [r["crb"] for r in rows], "-", color="#334155", lw=1.8, label="Cramér–Rao bound (unbiased)")
    ax.plot(x, [r["van_trees"] for r in rows], "--", color="#64748b", lw=1.3, label="van Trees (Gaussian prior)")
    ax.set_yscale("log"); ax.grid(alpha=.25)
    ax.set_xlabel("stellar magnitude  (fainter →)"); ax.set_ylabel("WFE RMSE, e1 pupil  [nm]")
    ax.legend(fontsize=8); ax.set_title("KASI g00: estimators vs photon-noise bound (independent test set)",
                                        loc="left", fontsize=10)
    fig.tight_layout(); fig.savefig(OUT.with_suffix(".png"), dpi=130); plt.close(fig)


if __name__ == "__main__":
    import argparse
    _ap = argparse.ArgumentParser()
    _ap.add_argument("--ind", default=str(IND), help="directory of the independent-set npz files (linear_fold*, dl_fold*)")
    _ap.add_argument("--dl-dir", default=None, help="directory of dl_fold*.npz if not --ind")
    _ap.add_argument("--out", default=str(OUT), help="output stem")
    _ap.add_argument("--permode", default=str(HERE / "results" / "kasi" / "permode_matched_g00.json"))
    _a = _ap.parse_args()
    IND, OUT, PERMODE = Path(_a.ind), Path(_a.out), Path(_a.permode)
    DL_DIR = Path(_a.dl_dir) if _a.dl_dir else IND
    main()
