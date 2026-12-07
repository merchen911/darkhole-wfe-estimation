#!/usr/bin/env python
"""Check and convert the third dataset (2026-11-27): 2,000 new 20 nm wavefronts through the KASI GUI optics, delivered
as 180 x 180 PSFs and their central 144 x 144 crops (data/testset/, README.md there).

Checks (all recorded in build_meta.json of each output):
  1. per group: 2,000 samples, float64, finite; sample ids 0..1999 in order; REFPEAK, wavelength, sampling;
  2. the two groups carry identical coefficients and WFE maps, and every 144 PSF equals 180[18:162, 18:162] exactly;
  3. delivered WFE RMS (README rule: std over RMS_MASK) is 20 nm; the delivered OPD is the coefficient sum on the
     KASI sampled basis (pupil_basis.fits of the second dataset, same HCIPy convention);
  4. the coefficient directions are new: largest |cos| with the 10,000 g00 and 2,000 g05 directions;
  5. same optics and reference state as the second dataset: REFPEAK equal to g00/g05; mean 144 PSF against the mean
     g00 and g05 PSFs (correlation); frame-total distribution against g00.
Conversion, as data_prep/build_kasi_g00.py does for groups 00 and 05 (targets re-rendered from the delivered
coefficients with the ulbench basis, Noll factor applied):
  data_kasi/t3_144/  raw_cam (2000,144,144) float32, raw_mir (2000,144,144) on the 144 pupil (16,292 px), mask, coeffs
  data_kasi/t3_180/  raw_cam (2000,180,180) float32, raw_mir (2000,180,180) on the 180 pupil (r < 90: 25,448 px), ...
Reads only from the delivery (read-only); writes only under the repositorydata_kasi/.

Usage: python -B data_prep/build_test3.py
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from astropy.io import fits

HERE = Path(__file__).resolve().parent
UL = HERE.parent
sys.path.insert(0, str(UL))
sys.path.insert(0, str(HERE))
from build_kasi_g00 import noll_factor, our_mode  # noqa: E402
from ulbench.zernike import build_basis  # noqa: E402

SRC = UL / "data" / "testset"
GROUPS = {180: SRC / "01_psf_180" / "01_psf_180", 144: SRC / "02_psf_144_crop" / "02_psf_144_crop"}
KASI = UL / "data" / "secondary"
N = 2000


def read_group(d, G):
    psf = np.empty((N, G, G), np.float64)
    wfe = np.empty((N, 256, 256), np.float64)
    coef = np.empty((N, 30), np.float64)
    ids, rms_csv, hdr = [], [], None
    rms_mask = None
    for a in range(0, N, 100):
        with fits.open(d / f"samples_{a:05d}_{a + 100:05d}.fits", checksum=True) as h:
            psf[a:a + 100] = h[0].data
            wfe[a:a + 100] = h["WFE_OPD_M"].data
            coef[a:a + 100] = h["COEFFICIENT_OPD_M"].data
            s = h["SAMPLES"].data
            ids += list(s["sample_id"]); rms_csv += list(s["actual_rms_nm"])
            m = h["RMS_MASK"].data.astype(bool)
            assert rms_mask is None or np.array_equal(m, rms_mask)
            rms_mask = m
            hdr = dict(h[0].header) if hdr is None else hdr
            assert h[0].header["REFPEAK"] == hdr["REFPEAK"]
    c_all = fits.getdata(d / "coefficients_opd_m.fits").astype(np.float64)
    return psf, wfe, coef, np.array(ids), np.array(rms_csv), rms_mask, hdr, c_all


def render(c, G):
    NF = np.array([noll_factor(j) for j in range(4, 34)])
    c_ul = np.zeros((len(c), 33))
    c_ul[:, :30] = c * NF
    yy, xx = np.mgrid[0:G, 0:G]
    mask = np.hypot(yy - (G - 1) / 2, xx - (G - 1) / 2) < G / 2
    basis = build_basis(mask, 4, 36, 1)
    maps = basis.expand(c_ul)
    back = basis.fit_coeffs(maps.astype(np.float32).astype(np.float64))
    return maps, mask, float(np.abs(back - c_ul).max() * 1e9)


def corr(a, b):
    a = a.ravel() - a.mean(); b = b.ravel() - b.mean()
    return float(a @ b / np.sqrt((a @ a) * (b @ b)))


def main():
    meta = {"source": str(SRC), "n": N}
    data = {G: read_group(d, G) for G, d in GROUPS.items()}
    p180, w180, c180, id180, r180, m180, h180, call180 = data[180]
    p144, w144, c144, id144, r144, m144, h144, call144 = data[144]
    # 1
    for G, (p, w, c, ids, r, m, h, call) in data.items():
        assert np.isfinite(p).all() and np.isfinite(w).all() and np.isfinite(c).all()
        assert np.array_equal(ids, np.arange(N)), f"{G}: sample ids not 0..1999"
        assert np.array_equal(call, c), f"{G}: coefficients_opd_m.fits != per-file coefficients"
    meta.update(refpeak=h180["REFPEAK"], wavelength_m=h180["WAVELEN"], lambda_over_d_per_px=h180["LAMDPPIX"],
                seed=h180["DATSEED"])
    # 2
    meta["groups_same_coefficients"] = bool(np.array_equal(c180, c144))
    meta["groups_same_wfe"] = bool(np.array_equal(w180, w144))
    meta["crop_exact"] = bool(np.array_equal(p144, p180[:, 18:162, 18:162]))
    assert meta["groups_same_coefficients"] and meta["groups_same_wfe"] and meta["crop_exact"]
    # 3
    rms = np.array([w180[i][m180].std() for i in range(N)]) * 1e9
    meta.update(wfe_rms_nm_mean=float(rms.mean()), wfe_rms_nm_min=float(rms.min()), wfe_rms_nm_max=float(rms.max()),
                wfe_rms_csv_max_diff_nm=float(np.abs(rms - r180).max()))
    with fits.open(KASI / "pupil_basis.fits") as h:
        ap = h[0].data.astype(float); ZK = h["Z4_Z33_SAMPLED"].data.astype(float)
    recon = np.einsum("nk,kyx->nyx", c180[:200], ZK)
    inside = ap > 0
    meta["opd_vs_coefficient_sum_max_abs_nm_first200"] = float(np.abs(recon[:, inside] - w180[:200][:, inside]).max() * 1e9)
    # 4
    def unit(x): return x / np.linalg.norm(x, axis=1, keepdims=True)
    new = unit(c180)
    for tag in ("g00", "g05"):
        old = unit(np.load(UL / "data_kasi" / tag / "coeffs_kasi_opd_m.npy"))
        meta[f"max_abs_cos_with_{tag}"] = float(np.abs(new @ old.T).max())
    # 5
    mean144 = p144.mean(0)
    for tag in ("g00", "g05"):
        cam = np.load(UL / "data_kasi" / tag / "raw_cam.npy", mmap_mode="r")
        meanold = np.asarray(cam[:2000], np.float64).mean(0)
        meta[f"mean_psf_corr_with_{tag}"] = corr(mean144, meanold)
        meta[f"mean_psf_ratio_of_sums_to_{tag}"] = float(mean144.sum() / meanold.sum())
    g00 = json.loads((UL / "data_kasi" / "g00" / "build_meta.json").read_text())
    sums = p144.reshape(N, -1).sum(1)
    meta.update(psf144_sum_mean=float(sums.mean()), psf144_sum_cv=float(sums.std() / sums.mean()),
                g00_psf_sum_mean=g00["psf_sum_mean"], g00_psf_sum_cv=g00["psf_sum_cv"], g00_refpeak=g00.get("refpeak"))
    print(json.dumps(meta, indent=1))
    # conversion
    for G, p in ((144, p144), (180, p180)):
        out = UL / "data_kasi" / f"t3_{G}"
        out.mkdir(parents=True, exist_ok=True)
        maps, mask, refit = render(c180, G)
        from scipy.ndimage import binary_erosion
        e1 = binary_erosion(mask, iterations=1)
        m = dict(meta, grid=G, pupil_px=int(mask.sum()), pupil_e1_px=int(e1.sum()), render_refit_max_abs_err_nm=refit,
                 map_rms_nm_mean=float(maps[:, mask].std(axis=1).mean() * 1e9),
                 map_rms_e1_nm_mean=float(np.sqrt((maps[:, e1] ** 2).mean(axis=1)).mean() * 1e9))
        np.save(out / "raw_cam.npy", p.astype(np.float32))
        np.save(out / "raw_mir.npy", maps.astype(np.float32))
        np.save(out / "mask.npy", mask)
        np.save(out / "coeffs_kasi_opd_m.npy", c180)
        np.save(out / "source_index.npy", np.full(N, -1))
        for f in ("raw_cam.npy", "raw_mir.npy", "mask.npy"):
            m[f"sha256_{f}"] = hashlib.sha256((out / f).read_bytes()).hexdigest()
        (out / "build_meta.json").write_text(json.dumps(m, indent=1))
        print(f"wrote {out}: pupil {m['pupil_px']} px, rendered RMS {m['map_rms_nm_mean']:.4f} nm, refit {refit:.2e} nm")


if __name__ == "__main__":
    main()
