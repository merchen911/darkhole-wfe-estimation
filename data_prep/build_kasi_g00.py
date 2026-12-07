#!/usr/bin/env python
"""Convert KASI group 00 (new-optics 20 nm baseline) into the benchmark's npy layout (RESULTS §8al).

The benchmark pipeline maps a PSF image to a WFE map of the SAME array size (U-Net), and fits the
33 Noll coefficients (j=4..36) from that map on a 1-px-eroded pupil. KASI delivers PSFs on a
144x144 focal grid and WFE on a 256x256 pupil grid, so the target map is RE-RENDERED on 144x144
from the exact delivered coefficients — the wavefront is exactly a 30-mode Zernike sum, so the map
at any resolution is fixed by the coefficients and no information is lost or invented.

Pupil on the 144 grid follows the original cube's rule exactly: pixel centres with r < R about the
array centre, R = N/2 (original: 180 grid, centre 89.5, R = 90 -> 25,448 px; here 72 -> 16,292 px).

Coefficient convention (verified here, not assumed):
    KASI basis  = unit-RMS Noll Zernike on the continuous pupil  (HCIPy 0.7.0)
    ulbench     = un-normalised R_n^m(rho) cos/sin(m theta)
    c_ulbench   = c_KASI * sqrt(n+1) * (sqrt(2) if m != 0 else 1)
The check compares KASI's stored sampled basis with ours evaluated at KASI's own pupil coordinates.

Reads only from the delivery. Writes data_kasi/g00/:
    raw_cam.npy   (10000,144,144) float32  PSF, raw intensity, as delivered ([y,x], row 0 = bottom)
    raw_mir.npy   (10000,144,144) float32  WFE map [m] rendered from the coefficients
    mask.npy      (144,144) bool           pupil
    coeffs_kasi_opd_m.npy (10000,30) float64  delivered Z4..Z33 coefficients (unit-RMS, OPD m)
    build_meta.json                         checks + provenance
Usage:  python -B data_prep/build_kasi_g00.py                       (group 00 -> data_kasi/g00)
        python -B data_prep/build_kasi_g00.py --group 05_new_20nm --out g05   (any delivered group;
        source_index.npy is written alongside; group 00 additionally asserts source index == 0..N-1)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from astropy.io import fits

HERE = Path(__file__).resolve().parent
UL = HERE.parent
sys.path.insert(0, str(UL))
from ulbench.zernike import build_basis, noll_to_nm, _zernike_radial  # noqa: E402

SRC = UL / "data" / "secondary"
G = 144


def noll_factor(j):
    n, m = noll_to_nm(j)
    return np.sqrt(n + 1) * (np.sqrt(2) if m != 0 else 1.0)


def our_mode(j, rho, theta):
    n, m = noll_to_nm(j)
    Rn = _zernike_radial(n, m, rho)
    return Rn * np.cos(m * theta) if m >= 0 else Rn * np.sin(-m * theta)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", default="00_gui_baseline_20nm")
    ap.add_argument("--out", default="g00", help="folder name under the repositorydata_kasi/")
    args = ap.parse_args()
    GRP = SRC / args.group
    OUT = UL / "data_kasi" / args.out
    meta = {"source": str(GRP), "grid": G}
    NF = np.array([noll_factor(j) for j in range(4, 34)])

    # ---- 1. convention check on KASI's own pupil grid ----
    with fits.open(SRC / "pupil_basis.fits") as h:
        ap = h[0].data.astype(float)
        X, Y = h["X_M"].data.astype(float), h["Y_M"].data.astype(float)
        ZK = h["Z4_Z33_SAMPLED"].data.astype(float)
    rho = np.hypot(X, Y) / (45e-3 / 2)
    th = np.arctan2(Y, X)
    inner = ap == 1
    errs = []
    for k, j in enumerate(range(4, 34)):
        ours = NF[k] * our_mode(j, rho, th)
        errs.append(float(np.abs(ZK[k][inner] - ours[inner]).max()))
    meta["basis_check_max_abs_err_interior"] = max(errs)
    assert max(errs) < 1e-9, f"KASI basis != Noll-normalised ulbench basis (max err {max(errs)})"
    print(f"[1] KASI sampled basis == sqrt-Noll-factor x ulbench basis on {inner.sum()} interior px "
          f"(max err {max(errs):.2e})")

    # ---- 2. coefficients ----
    c = fits.getdata(GRP / "coefficients_opd_m.fits").astype(np.float64)
    N = c.shape[0]
    assert c.shape == (N, 30) and N % 100 == 0
    c_ul = np.zeros((N, 33))
    c_ul[:, :30] = c * NF                                  # j=34..36 are absent -> 0

    # ---- 3. 144 pupil + render ----
    yy, xx = np.mgrid[0:G, 0:G]
    mask = np.hypot(yy - (G - 1) / 2, xx - (G - 1) / 2) < G / 2
    basis = build_basis(mask, 4, 36, 1)
    maps = basis.expand(c_ul)                              # [N,G,G] float64, metres
    back = basis.fit_coeffs(maps.astype(np.float32).astype(np.float64))
    meta["render_refit_max_abs_err_nm"] = float(np.abs(back - c_ul).max() * 1e9)
    from scipy.ndimage import binary_erosion
    e1 = binary_erosion(mask, iterations=1)
    rms_full = maps[:, mask].std(axis=1) * 1e9
    rms_e1 = np.sqrt((maps[:, e1] ** 2).mean(axis=1)) * 1e9
    meta.update(pupil_px=int(mask.sum()), pupil_e1_px=int(e1.sum()),
                map_rms_nm_mean=float(rms_full.mean()), map_rms_nm_std=float(rms_full.std()),
                map_rms_e1_nm_mean=float(rms_e1.mean()), map_rms_e1_nm_std=float(rms_e1.std()),
                map_mean_over_pupil_max_nm=float(np.abs(maps[:, mask].mean(1)).max() * 1e9))
    print(f"[3] pupil {mask.sum()} px (e1 {e1.sum()}); rendered RMS {rms_full.mean():.4f} ± "
          f"{rms_full.std():.4f} nm (e1 {rms_e1.mean():.4f} ± {rms_e1.std():.4f}); "
          f"refit err {meta['render_refit_max_abs_err_nm']:.2e} nm")

    # ---- 4. PSFs, in delivered order (sample_id == source index, verified in §8ak) ----
    psf = np.empty((N, G, G), np.float32)
    src_idx = np.empty(N, int)
    for a in range(0, N, 100):
        with fits.open(GRP / f"samples_{a:05d}_{a + 100:05d}.fits", memmap=True) as h:
            psf[a:a + 100] = h[0].data.astype(np.float32)
            src_idx[a:a + 100] = h["SAMPLES"].data["source_index_0based"]
            refpeak = float(h[0].header["REFPEAK"])
    if args.group.startswith("00_"):
        assert np.array_equal(src_idx, np.arange(N))
    sums = psf.reshape(N, -1).sum(1, dtype=np.float64)
    meta.update(refpeak=refpeak, psf_sum_mean=float(sums.mean()), psf_sum_cv=float(sums.std() / sums.mean()),
                psf_min=float(psf.min()), psf_max=float(psf.max()))
    print(f"[4] PSF sum mean {sums.mean():.4e}, CV {sums.std()/sums.mean():.4f}; min {psf.min():.3e}")

    OUT.mkdir(parents=True, exist_ok=True)
    np.save(OUT / "raw_cam.npy", psf)
    np.save(OUT / "raw_mir.npy", maps.astype(np.float32))
    np.save(OUT / "mask.npy", mask)
    np.save(OUT / "coeffs_kasi_opd_m.npy", c)
    np.save(OUT / "source_index.npy", src_idx)
    meta["n_samples"] = int(N)
    for f in ("raw_cam.npy", "raw_mir.npy", "mask.npy"):
        meta[f"sha256_{f}"] = hashlib.sha256((OUT / f).read_bytes()).hexdigest()
    (OUT / "build_meta.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
