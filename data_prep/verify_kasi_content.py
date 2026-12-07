#!/usr/bin/env python
"""Content check for the KASI delivery of 2026-10-12 against what was requested (RESULTS §8aj).

Reads only (the delivery and the original cube). Everything is recomputed here from the arrays,
never taken from the README or the SAMPLES table:

  per file   FITS CHECKSUM/DATASUM, shapes/dtypes, finiteness, SAMPLES == samples.csv,
             COEFFICIENT_OPD_M == group coefficients_opd_m.fits, STARTIDX/STOPIDX
  per row    WFE == sum_k c_k Z_k (stored basis), RMS = std(OPD[aperture>0]) vs actual_rms_nm,
             dark-hole mean of PSF/REFPEAK vs mean_dark_hole_contrast
  per group  the request: ordering, source indices, +/-1 nm on exactly one mode, RMS formulas, levels
  original   source_coefficients_opd_m.fits vs ulbench's own fit of random_zernike_wfe_cube_10000
             (independent code path) -> are row i and its direction really the original row i?

Usage:  python -B data_prep/verify_kasi_content.py  ->  data_prep/kasi_verify/content_check.json
"""
from __future__ import annotations

import csv
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from astropy.io import fits

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
ROOT = HERE.parent / "data" / "secondary"
ORIG = HERE.parent / "data" / "primary"
OUT = HERE / "kasi_verify" / "content_check.json"
GROUPS = {"00_gui_baseline_20nm": 10000, "01_mode_sensitivity": 6000, "02_rms_10_40": 10000,
          "03_rms_validation": 8000, "04_rms_training": 20000, "05_new_20nm": 2000}
LEVELS = [0.625, 1.25, 2.5, 5, 10, 40, 80, 160]
COLS = ["sample_id", "source_index_0based", "target_rms_nm", "branch", "uniform_u", "perturbed_noll",
        "delta_coefficient_opd_nm", "actual_rms_nm", "pv_nm", "mean_dark_hole_contrast"]

with fits.open(ROOT / "pupil_basis.fits") as _h:
    APER = _h[0].data.astype(float)
    RMS_MASK = _h["RMS_MASK"].data.astype(bool)
    BASIS = _h["Z4_Z33_SAMPLED"].data.astype(float).reshape(30, -1)
with fits.open(ROOT / "baseline.fits") as _h:
    DARK = _h["DARK_MASK"].data.astype(bool)
IN_AP = APER.reshape(-1) > 0


def check_file(path: str) -> dict:
    p = Path(path)
    a, b = (int(x) for x in p.stem.split("_")[1:3])
    out = {"file": p.name, "start": a, "stop": b}
    with fits.open(p, memmap=True) as h:
        out["checksum"] = [int(x.verify_checksum()) for x in h]          # 1 = ok, 2 = bad, 0 = absent
        out["datasum"] = [int(x.verify_datasum()) for x in h]
        out["hdr"] = (int(h[0].header["STARTIDX"]), int(h[0].header["STOPIDX"]))
        out["refpeak"] = float(h[0].header["REFPEAK"])
        psf = h[0].data.astype(np.float64)
        wfe = h["WFE_OPD_M"].data.astype(np.float64)
        c = h["COEFFICIENT_OPD_M"].data.astype(np.float64)
        t = h["SAMPLES"].data
        tab = {k: np.asarray(t[k]) for k in COLS}
    n = len(psf)
    out["shapes"] = [list(psf.shape), list(wfe.shape), list(c.shape)]
    out["dtypes"] = [str(psf.dtype), str(wfe.dtype)]
    out["finite"] = bool(np.isfinite(psf).all() and np.isfinite(wfe).all() and np.isfinite(c).all())
    out["psf_min"] = float(psf.min())
    flat = wfe.reshape(n, -1)
    recon = c @ BASIS
    out["recon_max_err_nm"] = float(np.abs(flat - recon).max() * 1e9)
    out["outside_aperture_max_nm"] = float(np.abs(flat[:, ~IN_AP]).max() * 1e9)
    rms_ap = flat[:, IN_AP].std(axis=1) * 1e9
    rms_mask = flat[:, RMS_MASK.reshape(-1)].std(axis=1) * 1e9
    dh = (psf[:, DARK] / out["refpeak"]).mean(axis=1)
    out["rows"] = {"rms_aperture": rms_ap.tolist(), "rms_rmsmask": rms_mask.tolist(),
                   "dark_mean": dh.tolist(),
                   "pv": ((flat[:, IN_AP].max(1) - flat[:, IN_AP].min(1)) * 1e9).tolist(),
                   "coef": c.tolist(),
                   "tab": {k: (v.tolist() if v.dtype.kind != "S" and v.dtype.kind != "U"
                               else [str(x) for x in v]) for k, v in tab.items()}}
    return out


def read_csv(p):
    with open(p) as fh:
        return list(csv.DictReader(fh))


def close(a, b, rtol=1e-9, atol=1e-12):
    return bool(np.allclose(np.asarray(a, float), np.asarray(b, float), rtol=rtol, atol=atol, equal_nan=True))


def cosine(A, B):
    return (A * B).sum(1) / np.linalg.norm(A, axis=1) / np.linalg.norm(B, axis=1)


def main():
    R = {"groups": {}}
    src_coef = fits.getdata(ROOT / "source_coefficients_opd_m.fits").astype(float)
    per_group = {}
    for g, n_expect in GROUPS.items():
        files = sorted((ROOT / g).glob("samples_*.fits"))
        with ProcessPoolExecutor(12) as ex:
            res = list(ex.map(check_file, [str(f) for f in files]))
        res.sort(key=lambda r: r["start"])
        gcoef = fits.getdata(ROOT / g / "coefficients_opd_m.fits").astype(float)
        csvrows = read_csv(ROOT / g / "samples.csv")
        cat = lambda key: np.concatenate([np.asarray(r["rows"][key], float) for r in res])
        tab = {k: np.concatenate([np.asarray(r["rows"]["tab"][k], dtype=object) for r in res]) for k in COLS}
        coef = np.concatenate([np.asarray(r["rows"]["coef"]) for r in res])
        N = len(coef)
        G = {
            "files": len(files), "rows": N, "expected_rows": n_expect,
            "contiguous": [r["start"] for r in res] == list(range(0, N, 100))
                          and all(r["stop"] - r["start"] == 100 for r in res),
            "hdr_start_stop_ok": all(tuple(r["hdr"]) == (r["start"], r["stop"]) for r in res),
            "checksum_all_ok": all(all(x == 1 for x in r["checksum"]) for r in res),
            "datasum_all_ok": all(all(x == 1 for x in r["datasum"]) for r in res),
            "shapes_ok": all(r["shapes"] == [[100, 144, 144], [100, 256, 256], [100, 30]] for r in res),
            "dtype": sorted({d for r in res for d in r["dtypes"]}),
            "finite": all(r["finite"] for r in res),
            "psf_min": min(r["psf_min"] for r in res),
            "refpeak_values": sorted({r["refpeak"] for r in res}),
            "recon_max_err_nm": max(r["recon_max_err_nm"] for r in res),
            "outside_aperture_max_nm": max(r["outside_aperture_max_nm"] for r in res),
            "coef_file_matches_hdus": bool(np.array_equal(gcoef, coef)),
            "sample_id_ok": bool(np.array_equal(tab["sample_id"].astype(int), np.arange(N))),
        }
        # SAMPLES HDUs vs samples.csv
        mism = 0
        for k in COLS:
            col_csv = [r[k] for r in csvrows]
            if k == "branch":
                mism += sum(a.strip() != b.strip() for a, b in zip(map(str, tab[k]), col_csv))
            else:
                mism += int(not close(tab[k].astype(float), [float(x) if x not in ("", "nan", "NaN") else np.nan
                                                             for x in col_csv], rtol=1e-12, atol=0))
        G["samples_csv_matches_hdus"] = (len(csvrows) == N and mism == 0)
        rms = cat("rms_aperture")
        G["rms_recomputed_vs_table_max_abs_nm"] = float(np.nanmax(np.abs(rms - tab["actual_rms_nm"].astype(float))))
        G["rms_rmsmask_minus_aperture_max_nm"] = float(np.abs(cat("rms_rmsmask") - rms).max())
        G["pv_recomputed_vs_table_max_abs_nm"] = float(np.abs(cat("pv") - tab["pv_nm"].astype(float)).max())
        dh = cat("dark_mean")
        G["dark_mean_recomputed_vs_table_max_rel"] = float(
            np.abs(dh / tab["mean_dark_hole_contrast"].astype(float) - 1).max())
        G["dark_mean_contrast_median"] = float(np.median(dh))
        G["actual_rms_nm_range"] = [float(rms.min()), float(rms.max())]
        G["branches"] = {b: int((tab["branch"] == b).sum()) for b in sorted(set(map(str, tab["branch"])))}
        src = tab["source_index_0based"].astype(int)
        tgt = tab["target_rms_nm"].astype(float)
        u = tab["uniform_u"].astype(float)

        # ---------------- request conformity ----------------
        if g == "00_gui_baseline_20nm":
            G["source_is_arange"] = bool(np.array_equal(src, np.arange(10000)))
            G["rms_20_max_abs_err_nm"] = float(np.abs(rms - 20).max())
            cs = cosine(coef, src_coef[src])
            G["direction_vs_source_cos_min"] = float(cs.min())
            ratio = np.linalg.norm(coef, axis=1) / np.linalg.norm(src_coef[src], axis=1)
            G["norm_ratio_vs_source"] = [float(ratio.min()), float(np.median(ratio)), float(ratio.max())]
        elif g == "01_mode_sensitivity":
            base = per_group["00_gui_baseline_20nm"]["coef"]
            srcs = src.reshape(100, 60)
            G["blocks_single_source"] = bool((srcs == srcs[:, :1]).all())
            G["n_unique_sources"] = int(len(set(srcs[:, 0])))
            G["sources_sorted"] = bool(np.all(np.diff(srcs[:, 0]) > 0))
            noll = tab["perturbed_noll"].astype(int).reshape(100, 60)
            dl = tab["delta_coefficient_opd_nm"].astype(float).reshape(100, 60)
            G["noll_order_ok"] = bool((noll == np.repeat(np.arange(4, 34), 2)[None]).all())
            G["delta_order_ok"] = bool((dl == np.tile([1.0, -1.0], 30)[None]).all())
            diff = (coef - base[src]) * 1e9                                   # nm
            expect = np.zeros_like(diff)
            expect[np.arange(6000), tab["perturbed_noll"].astype(int) - 4] = tab["delta_coefficient_opd_nm"].astype(float)
            G["coef_minus_baseline_max_err_nm"] = float(np.abs(diff - expect).max())
            G["rms_not_renormalised"] = bool(np.abs(rms - 20).max() > 1e-3)
            G["_sources"] = srcs[:, 0].tolist()
        elif g == "02_rms_10_40":
            G["source_is_arange"] = bool(np.array_equal(src, np.arange(10000)))
            G["target_formula_max_rel_err"] = float(np.abs(tgt / (10 * 4 ** u) - 1).max())
            G["u_range"] = [float(u.min()), float(u.max())]
            G["actual_vs_target_max_abs_nm"] = float(np.abs(rms - tgt).max())
            G["direction_vs_source_cos_min"] = float(cosine(coef, src_coef[src]).min())
            G["halves_10_20_20_40"] = [int((tgt < 20).sum()), int((tgt >= 20).sum())]
        elif g == "03_rms_validation":
            s8 = src.reshape(1000, 8)
            G["blocks_single_source"] = bool((s8 == s8[:, :1]).all())
            G["n_unique_sources"] = int(len(set(s8[:, 0])))
            G["sources_sorted"] = bool(np.all(np.diff(s8[:, 0]) > 0))
            G["levels_ok"] = bool(np.allclose(tgt.reshape(1000, 8), np.array(LEVELS)[None], rtol=0, atol=1e-12))
            G["actual_vs_target_max_abs_nm"] = float(np.abs(rms - tgt).max())
            G["direction_vs_source_cos_min"] = float(cosine(coef, src_coef[src]).min())
            G["_sources"] = s8[:, 0].tolist()
        elif g == "04_rms_training":
            G["source_blocks_arange"] = bool(np.array_equal(src[:10000], np.arange(10000))
                                             and np.array_equal(src[10000:], np.arange(10000)))
            G["small_formula_max_rel_err"] = float(np.abs(tgt[:10000] / (0.625 * 16 ** u[:10000]) - 1).max())
            G["large_formula_max_rel_err"] = float(np.abs(tgt[10000:] / (10 * 16 ** u[10000:]) - 1).max())
            G["small_range"] = [float(tgt[:10000].min()), float(tgt[:10000].max())]
            G["large_range"] = [float(tgt[10000:].min()), float(tgt[10000:].max())]
            G["actual_vs_target_max_abs_nm"] = float(np.abs(rms - tgt).max())
            G["direction_vs_source_cos_min"] = float(cosine(coef, src_coef[src]).min())
            oct_edges = 0.625 * 2.0 ** np.arange(9)
            G["per_doubling_counts"] = np.histogram(tgt, bins=oct_edges)[0].tolist() + \
                np.histogram(tgt, bins=10 * 2.0 ** np.arange(5))[0].tolist()
        elif g == "05_new_20nm":
            G["source_all_minus1"] = bool((src == -1).all())
            G["rms_20_max_abs_err_nm"] = float(np.abs(rms - 20).max())
            cs = (coef / np.linalg.norm(coef, axis=1, keepdims=True)) @ \
                 (src_coef / np.linalg.norm(src_coef, axis=1, keepdims=True)).T
            G["max_abs_cos_to_any_original"] = float(np.abs(cs).max())
        per_group[g] = {"coef": coef}
        R["groups"][g] = G
        print(g, json.dumps({k: v for k, v in G.items() if not k.startswith("_")}), flush=True)

    # ---------------- 01: second difference vs first difference (same base PSF?) ----------------
    srcs = R["groups"]["01_mode_sensitivity"].pop("_sources")
    ratios = []
    for b, s in enumerate(srcs):
        with fits.open(ROOT / "00_gui_baseline_20nm" / f"samples_{s // 100 * 100:05d}_{s // 100 * 100 + 100:05d}.fits",
                       memmap=True) as h:
            p0 = h[0].data[s % 100].astype(float)
        f0 = b * 60 // 100 * 100
        rows = []
        for r in range(b * 60, b * 60 + 60):
            fa = r // 100 * 100
            with fits.open(ROOT / "01_mode_sensitivity" / f"samples_{fa:05d}_{fa + 100:05d}.fits", memmap=True) as h:
                rows.append(h[0].data[r % 100].astype(float))
        rows = np.array(rows).reshape(30, 2, 144, 144)
        first = rows[:, 0] - rows[:, 1]
        second = rows[:, 0] + rows[:, 1] - 2 * p0
        ratios.append(np.linalg.norm(second.reshape(30, -1), axis=1) / np.linalg.norm(first.reshape(30, -1), axis=1))
    ratios = np.array(ratios)
    R["fd_second_over_first_diff"] = {"median": float(np.median(ratios)), "p95": float(np.quantile(ratios, .95)),
                                      "max": float(ratios.max())}
    R["groups"]["03_rms_validation"].pop("_sources", None)

    # ---------------- original cube: is row i really the original row i? ----------------
    from ulbench.zernike import build_basis
    mask = np.load(ORIG / "mask.npy")
    with fits.open(ORIG / "random_zernike_wfe_cube_10000.fits", memmap=True) as h:
        cube = h[0].data
        ohdr = {k: str(h[0].header[k]) for k in h[0].header if k not in ("COMMENT", "HISTORY")}
        ours = build_basis(mask, 4, 33, 1).fit_coeffs(np.asarray(cube, dtype=np.float64))   # [10000, 30] m
    per_mode = []
    from ulbench.zernike import noll_to_nm
    for k in range(30):
        x, y = src_coef[:, k], ours[:, k]
        slope = float((x @ y) / (x @ x))
        corr = float(np.corrcoef(x, y)[0, 1])
        n, m = noll_to_nm(k + 4)
        per_mode.append({"noll": k + 4, "n": n, "m": m, "corr": corr, "slope": slope,
                         "noll_norm": float(np.sqrt(n + 1) * (np.sqrt(2) if m != 0 else 1))})
    R["original"] = {"orig_header": ohdr, "cube_shape": list(cube.shape),
                     "per_mode": per_mode,
                     "min_abs_corr": min(abs(p["corr"]) for p in per_mode),
                     "row_cos_ours_vs_theirs_scaled_min": None}
    # row-level: map their coefficients into our convention with the per-mode slopes, compare rows
    S = np.array([p["slope"] for p in per_mode])
    R["original"]["row_cos_ours_vs_theirs_scaled_min"] = float(cosine(src_coef * S, ours).min())
    R["original"]["row_rel_resid_max"] = float((np.linalg.norm(src_coef * S - ours, axis=1)
                                                / np.linalg.norm(ours, axis=1)).max())
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(R, indent=1, default=str))
    print(json.dumps({k: v for k, v in R.items() if k != "groups"}, indent=1, default=str))


if __name__ == "__main__":
    main()
