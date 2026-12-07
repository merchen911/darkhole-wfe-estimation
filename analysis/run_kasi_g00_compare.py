#!/usr/bin/env python
"""Does the paper's 20 nm result reproduce on KASI group 00 (new optics)? — side-by-side table.

Reads only what the runs wrote; computes nothing that needs data or a GPU:
  network    results/runs/<exp>-fNN-*/noise_sweep/noise_sweep_summary_by_magnitude.csv (e1 column)
  linear     results/kasi/crossover_g00_table_linear.csv  (5-fold, flux-matched sqrt-I, table levels)
             results/kasi/crossover_g00_full_linear.csv   (1-fold, 71 levels, same as the paper's scan)
             results/kasi/crossover_g00_confirm_linear.csv (optional 5-fold bracket around the crossing)

Paper values are quoted from results/ms_02_results.md (original cube, e021) and labelled as such.
Every derived quantity is computed exactly as in the paper:
  crossover   first sign change of (linear - network), linear interpolation between grid points
  scaling     slope of log10 sqrt(RMSE^2 - RMSE_noiseless^2) over m >= 7  ->  RMSE ~ N^(-slope/0.4)
  floor fit   RMSE(m)^2 = F^2 + A 10^(beta m) over m in [3, 10]  (scipy curve_fit, F free)

Usage:  python -B analysis/run_kasi_g00_compare.py [--exp e041]  ->  results/kasi/g00_replication.{md,json}
"""
from __future__ import annotations
import sys as _sys
from pathlib import Path as _Path
_ROOT = _Path(__file__).resolve().parents[1]          # the repository root (README.md, "Layout")
_sys.path[:0] = [str(_ROOT / _d) for _d in ('linear', 'analysis', 'figures')] + [str(_ROOT)]   # code folders importable by name

import argparse
import csv
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
R = HERE / "results"
K = R / "kasi"
from photon_axis import photons, fmt as photon_fmt  # noqa: E402

PAPER = {  # original cube, e021 vs flux-matched sqrt-I linear; ms_02_results.md
    "signal_e1": 19.474, "noiseless": {"linear": 0.866, "dl": 1.807},
    "table": {3.0: (1.276, 1.901), 5.0: (2.016, 2.362), 5.5: (2.422, 2.593), 6.0: (2.990, 2.882),
              7.0: (4.634, 3.651), 8.0: (7.105, 4.695), 9.0: (9.892, 6.064), 10.0: (12.527, 8.046)},
    "crossover_71pt": 5.84, "crossover_5fold": 5.82, "max_premium": (1.63, 9.2),
    "scaling_slope": 0.131, "scaling_exponent": -0.33, "noise_growth_3_10": 13.3,
    "floor_F_dl": 1.53,
}


def dl_sweep(exp, by_fold=False):
    per, fold_curves = {}, {}
    for rd in sorted((R / "runs").glob(f"{exp}-f*")):
        f = rd / "noise_sweep" / "noise_sweep_summary_by_magnitude.csv"
        if not f.is_file():
            continue
        k = int(rd.name.split("-f")[1][:2])
        for r in csv.DictReader(open(f)):
            L = 0.0 if not r["noise_level"] else round(float(r["noise_level"]), 2)
            v = float(r["rmse_scaled_mean_e1"]) * 1e9
            per.setdefault(L, []).append(v)
            fold_curves.setdefault(k, {})[L] = v
    if by_fold:
        return fold_curves
    return len(fold_curves), {L: (float(np.mean(v)), float(np.std(v, ddof=1)) if len(v) > 1 else 0.0, len(v))
                              for L, v in sorted(per.items())}


def lin_csv(name, by_fold=False):
    p = K / f"{name}_linear.csv"
    if not p.is_file():
        return {}
    rows = list(csv.DictReader(open(p)))
    if by_fold:
        folds = [c for c in rows[0] if c.startswith("fold")]
        return {int(c[4:]): {round(float(r["level"]), 2): float(r[c]) for r in rows} for c in folds}
    return {round(float(r["level"]), 2): (float(r["linear_mean_nm"]), float(r["linear_std_nm"]), int(r["n_folds"]))
            for r in rows}


def crossing(lin, dl):
    common = sorted(L for L in lin if L in dl and L > 0)
    for a, b in zip(common, common[1:]):
        d0, d1 = lin[a] - dl[a], lin[b] - dl[b]
        if d0 < 0 <= d1:
            return a + (b - a) * (-d0) / (d1 - d0)
    return None


def scaling(dl):
    floor = dl[0.0]
    L = np.array([k for k in dl if k >= 7])
    sig = np.sqrt(np.clip(np.array([dl[k] for k in L]) ** 2 - floor ** 2, 1e-12, None))
    slope = np.polyfit(L, np.log10(sig), 1)[0]
    g = lambda m: np.sqrt(max(dl[m] ** 2 - floor ** 2, 1e-12))
    return float(slope), float(-slope / 0.4), float(g(10.0) / g(3.0))


def floor_fit(curve):
    from scipy.optimize import curve_fit
    L = np.array([k for k in curve if 3 <= k <= 10]); Y = np.array([curve[k] for k in L])
    f = lambda m, F, A, b: np.sqrt(F ** 2 + A * 10 ** (b * (m - 3)))
    p, cov = curve_fit(f, L, Y, p0=[1.0, 1.0, 0.25], maxfev=20000)
    return {"F": float(abs(p[0])), "F_err": float(np.sqrt(cov[0, 0])), "beta": float(p[2]),
            "exponent": float(-p[2] / 0.8)}       # RMSE^2 ~ N^(-beta/0.4)  ->  RMSE ~ N^(-beta/0.8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", default="e041")
    a = ap.parse_args()
    meta = json.loads((HERE / "data_kasi" / "g00" / "build_meta.json").read_text())
    nf, dls = dl_sweep(a.exp)
    dl = {L: v[0] for L, v in dls.items()}
    tab, full, conf = lin_csv("crossover_g00_table"), lin_csv("crossover_g00_full"), lin_csv("crossover_g00_confirm")
    out = {"exp": a.exp, "dl_folds": nf, "signal_e1_nm": meta["map_rms_e1_nm_mean"], "paper": PAPER}

    md = ["# KASI g00 — does the paper's 20 nm result reproduce on the new optics?", "",
          f"Network `{a.exp}` (= e021 recipe), **{nf}/5 folds** evaluated. Linear = flux-matched PCA(500)→ridge on √I.",
          "Original = the paper's cube (633 nm per the provider, 180² PSF); g00 = 656.8 nm, Classical Lyot, "
          "144² PSF at 0.25 λ/D/px, WFE re-rendered on 144² from the delivered coefficients.",
          f"Signal (e1 pupil RMS): original 19.474 nm, g00 {meta['map_rms_e1_nm_mean']:.3f} nm.", ""]
    if 0.0 in dl and 0.0 in tab:
        out["noiseless"] = {"linear": tab[0.0][0], "linear_std": tab[0.0][1], "dl": dl[0.0], "dl_std": dls[0.0][1]}
        md += ["## Noiseless", "", "| | linear [nm] | network [nm] | linear/network |", "|---|---|---|---|",
               f"| original | 0.866 | 1.807 | 0.48 |",
               f"| g00 | {tab[0.0][0]:.3f} ± {tab[0.0][1]:.3f} | {dl[0.0]:.3f} ± {dls[0.0][1]:.3f} | "
               f"{tab[0.0][0] / dl[0.0]:.2f} |", ""]
    rows = []
    md += ["## Flux-matched linear vs network (5-fold means, e1 mask)", "",
           "| m | photons/frame | linear orig | network orig | ratio orig | linear g00 | network g00 | ratio g00 |",
           "|---|---|---|---|---|---|---|---|"]
    for L, (lo, do) in PAPER["table"].items():
        lg = tab.get(L, (np.nan, np.nan, 0)); dg = dls.get(L, (np.nan, np.nan, 0))
        rows.append({"m": L, "linear_g00": lg[0], "linear_g00_std": lg[1], "dl_g00": dg[0], "dl_g00_std": dg[1]})
        md.append(f"| {L:g} | {photon_fmt(L)} | {lo:.3f} | {do:.3f} | {lo / do:.2f} | "
                  f"{lg[0]:.3f} ± {lg[1]:.3f} | {dg[0]:.3f} ± {dg[1]:.3f} | {lg[0] / dg[0]:.2f} |")
    out["table"] = rows
    md.append("")

    xs = {}
    if full and dl:
        xs["71pt_1fold"] = crossing({k: v[0] for k, v in full.items()}, dl)
        ratio = {k: full[k][0] / dl[k] for k in full if k in dl}
        kmax = max(ratio, key=ratio.get); kmin = min(ratio, key=ratio.get)
        out["max_network_premium"] = (round(ratio[kmax], 3), kmax)
        out["max_linear_advantage"] = (round(1 / ratio[kmin], 3), kmin)
    if conf and dl:
        xs["bracket_5fold"] = crossing({k: v[0] for k, v in conf.items()}, dl)
        # crossing per fold (linear fold k vs network fold k on the same validation split), then summarise:
        # the uncertainty has to include the network's fold spread, not only the linear side's (defect b).
        lf, df = lin_csv("crossover_g00_confirm", by_fold=True), dl_sweep(a.exp, by_fold=True)
        per = {k: crossing(lf[k], df[k]) for k in lf if k in df}
        v = np.array([x for x in per.values() if x is not None])
        if len(v) > 1:
            out["crossover_per_fold"] = {str(k): x for k, x in per.items()}
            xs["per_fold_mean"] = float(v.mean())
            out["crossover_fold_sd"] = float(v.std(ddof=1)); out["crossover_se"] = float(v.std(ddof=1) / np.sqrt(len(v)))
    out["crossover"] = xs
    md += ["## Crossover", "", "| | original | g00 |", "|---|---|---|",
           f"| 71-point single-fold scan | 5.84 | {xs['71pt_1fold']:.2f} |" if xs.get("71pt_1fold") else "| 71-point single-fold scan | 5.84 | — |",
           f"| 5-fold bracket | 5.82 | {xs['bracket_5fold']:.2f} |" if xs.get("bracket_5fold") else "| 5-fold bracket | 5.82 | — |"]
    for k, v in xs.items():
        if v:
            md.append(f"\n{k}: m = {v:.2f} = {photon_fmt(v)} photons/frame (original 1.8×10⁵)")
    if "crossover_se" in out:
        md.append("\nPer-fold crossings " + ", ".join(f"{float(x):.2f}" for x in out["crossover_per_fold"].values())
                  + f" → fold sd {out['crossover_fold_sd']:.3f}, **SE ±{out['crossover_se']:.3f}** "
                  "(original, same method: folds 5.73–5.90, SE ±0.04; the manuscript's ±0.02 used the linear side only).")
    if full and dl and xs.get("71pt_1fold"):
        # one-sided bound: how far does a uniform 10% better network move the crossing? (original 0.59 mag)
        x90 = crossing({k: v[0] for k, v in full.items()}, {k: 0.9 * v for k, v in dl.items()})
        out["crossover_shift_10pct_better_network"] = (x90 - xs["71pt_1fold"]) if x90 else None
        if x90:
            md.append(f"\nA uniformly 10% better network moves the 71-point crossing by {x90 - xs['71pt_1fold']:+.2f} "
                      "mag (original −0.59).")
    if "max_network_premium" in out:
        md += ["", f"Largest network premium: {out['max_network_premium'][0]:.2f}× at m = {out['max_network_premium'][1]} "
               f"(original 1.63× near 9.2). Largest linear advantage: {out['max_linear_advantage'][0]:.2f}× at "
               f"m = {out['max_linear_advantage'][1]} (original 1.49× at 3)."]
    md.append("")
    if 0.0 in dl and 10.0 in dl:
        s, e, g = scaling(dl)
        ff = floor_fit({k: v for k, v in dl.items() if k > 0})
        anchor_ok = dl[3.0] > dl[0.0]          # quadrature subtraction of the m=0 floor needs RMSE(3) > RMSE(0)
        out["scaling"] = {"slope_m0_anchor": s, "exponent_m0_anchor": e,
                          "noise_growth_3_10": g if anchor_ok else None,
                          "m0_anchor_valid": bool(anchor_ok), "floor_fit_dl": ff}
        md += ["## Photon scaling of the network (noise-only term, m ≥ 7)", "",
               "Two independent routes, as in the paper: (i) subtract the noiseless error in quadrature, fit m ≥ 7; "
               "(ii) fit RMSE² = F² + A·10^(β m) over m 3–10 with the floor F free.",
               "", "| | original | g00 |", "|---|---|---|",
               f"| (i) RMSE ∝ N^x, m=0 anchor | −0.33 | {e:.2f}" + ("" if anchor_ok else
               " — **anchor invalid**: network noiseless error exceeds its m=3 error (noiseless is outside the "
               "training distribution), so the quadrature subtraction is not like-for-like") + " |",
               f"| (i) noise-only growth m 3 → 10 (1/√N needs 25.1×) | 13.3× | "
               + (f"{g:.1f}×" if anchor_ok else "undefined") + " |",
               f"| (ii) free-floor exponent RMSE ∝ N^x | −0.32 (β 0.254) | {ff['exponent']:.2f} (β {ff['beta']:.3f}) |",
               f"| (ii) free-floor F [nm] | 1.53 ± 0.01 | {ff['F']:.2f} ± {ff['F_err']:.2f} |", ""]
    # ---- protocol swing at m = 3 (mixed-fit log1p -> matched log1p -> matched sqrt), as in the paper ----
    mixed_p = K / "linear_noise_curve_g00.csv"
    lg = lin_csv("crossover_g00_log1p")
    if mixed_p.is_file() and 3.0 in lg and 3.0 in tab and 3.0 in dl:
        mixed = {round(float(r["level"]), 2): float(r["rmse_e1_nm_mean"]) for r in csv.DictReader(open(mixed_p))}
        d3 = dl[3.0]
        pr = {"mixed_log1p": mixed[3.0], "matched_log1p": lg[3.0][0], "matched_sqrt": tab[3.0][0], "dl": d3,
              "apparent_dl_advantage": mixed[3.0] / d3, "actual_linear_advantage": d3 / tab[3.0][0],
              "swing": (mixed[3.0] / d3) * (d3 / tab[3.0][0]), "matched_log1p_over_dl": lg[3.0][0] / d3,
              "mixed_noiseless": mixed.get(0.0), "matched_log1p_noiseless": lg.get(0.0, (None,))[0]}
        mm = min((L for L in mixed if L > 0), key=lambda L: mixed[L])
        pr["mixed_curve_min"] = (mm, mixed[mm])
        out["protocol"] = pr
        md += ["## The protocol artefact at m = 3", "",
               "| | original | g00 |", "|---|---|---|",
               f"| mixed-fit log1p linear [nm] | 6.836 | {pr['mixed_log1p']:.3f} |",
               f"| network [nm] | 1.901 | {d3:.3f} |",
               f"| apparent network advantage (mixed log1p) | 3.60× | {pr['apparent_dl_advantage']:.2f}× |",
               f"| flux-matched log1p linear [nm] | — | {pr['matched_log1p']:.3f} ({pr['matched_log1p_over_dl']:.2f}× network) |",
               f"| flux-matched √I linear [nm] | 1.276 | {pr['matched_sqrt']:.3f} |",
               f"| actual linear advantage (matched √I) | 1.49× | {pr['actual_linear_advantage']:.2f}× |",
               f"| total swing | 5.4 | {pr['swing']:.1f} |",
               f"| mixed curve minimum (non-monotonic symptom) | 5.429 @ 4.5 | {mm:g}: {mixed[mm]:.3f} |",
               f"| noiseless: mixed log1p / matched log1p / matched √I | 5.899 / 1.029 / 0.866 | "
               f"{pr['mixed_noiseless']:.3f} / {pr['matched_log1p_noiseless']:.3f} / {tab[0.0][0]:.3f} |", ""]
    # ---- variance explained (noiseless) and the linear floor ----
    sig = meta["map_rms_e1_nm_mean"]
    if "noiseless" in out:
        ve = lambda e, s_: 1 - (e / s_) ** 2
        out["noiseless_ve"] = {"linear": ve(out["noiseless"]["linear"], sig), "dl": ve(out["noiseless"]["dl"], sig)}
        md += ["## Not the capture of nonlinearity (noiseless variance explained, e1)", "",
               "| | original | g00 |", "|---|---|---|",
               f"| linear | 99.80% | {100 * out['noiseless_ve']['linear']:.2f}% |",
               f"| network | 99.14% | {100 * out['noiseless_ve']['dl']:.2f}% |", ""]
    if full:
        try:
            lf = floor_fit({k: v[0] for k, v in full.items() if k > 0})
            out["floor_fit_linear"] = lf
            md += [f"Linear free-floor fit (71-point, fold 0): F = {lf['F']:.2f} ± {lf['F_err']:.2f} nm "
                   "(original: consistent with zero).", ""]
        except Exception as e:  # noqa: BLE001
            md += [f"Linear free-floor fit failed: {e}", ""]
    (K / "g00_replication.json").write_text(json.dumps(out, indent=1, default=float))
    (K / "g00_replication.md").write_text("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
