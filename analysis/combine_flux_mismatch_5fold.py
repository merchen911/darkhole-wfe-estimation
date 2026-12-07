#!/usr/bin/env python
"""Tolerance to a flux error in five folds (2026-12-01): combine the per-fold runs into five-fold means.

The flux-error check of Supplementary Note "Cost of fitting at each flux" (Supplementary Fig. S3, Table S6) had
first been run on fold 0 only; this script combines the five folds.

Reads (written by `run_flux_mismatch.py --v2 --fold k` and `run_linear_v2_audits.py --only mismatch --fold k`):
  results/kasi/flux_mismatch_g05_v2_f{0..4}.json      F-linear, F-network (e047 m0 = 3, e048 m0 = 6), R-network (e041)
  results/audit/norm_mismatch_v2.json (fold 0), results/audit/norm_mismatch_v2_f{1..4}.json   normalised F-linear
Checks that the fold-0 rerun reproduces the published fold-0 file results/kasi/flux_mismatch_g05_v2.json.
Writes, in the schemas make_cand_fig_flux_error.py reads (values = five-fold means; "_sd" and "_folds" beside them):
  results/kasi/flux_mismatch_g05_v2_5fold.{json,md}, results/audit/norm_mismatch_v2_5fold.json
The md also gives the flux errors at which one estimator falls behind another (linear interpolation between the two
neighbouring flux errors tested), as Supplementary Note "Cost of fitting at each flux" reports them.
"""
from __future__ import annotations
import sys as _sys
from pathlib import Path as _Path
_ROOT = _Path(__file__).resolve().parents[1]          # the repository root (README.md, "Layout")
_sys.path[:0] = [str(_ROOT / _d) for _d in ('linear', 'analysis', 'figures')] + [str(_ROOT)]   # code folders importable by name

import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
K = HERE / "results" / "kasi"
A = HERE / "results" / "audit"
NETS = {"3.0": "e047", "6.0": "e048"}


def crossing(ds, a, b):
    """Smallest |δ| on each side at which a - b changes sign from negative (a better) to positive, by interpolation."""
    out = {}
    for side, sel in (("fewer photons (+δ)", lambda d: d >= 0), ("more photons (−δ)", lambda d: d <= 0)):
        pts = sorted([(abs(d), a[i] - b[i]) for i, d in enumerate(ds) if sel(d)])
        x = None
        for (d0, v0), (d1, v1) in zip(pts, pts[1:]):
            if v0 < 0 <= v1:
                x = d0 + (d1 - d0) * (-v0) / (v1 - v0)
                break
        out[side] = x
    return out


def main():
    runs = [json.loads((K / f"flux_mismatch_g05_v2_f{k}.json").read_text()) for k in range(5)]
    pub = json.loads((K / "flux_mismatch_g05_v2.json").read_text())
    dev = max(abs(runs[0][m][d][c] - pub[m][d][c]) for m in pub for d in pub[m] for c in pub[m][d] if c != "m")
    norm = [json.loads((A / ("norm_mismatch_v2.json" if k == 0 else f"norm_mismatch_v2_f{k}.json")).read_text())["rows"]
            for k in range(5)]
    out, nout, md = {}, {}, ["# Tolerance to a flux error in five folds (secondary dataset, independent set g05)", "",
                             "`combine_flux_mismatch_5fold.py`. Five-fold mean ± fold s.d. (ddof 1), nm; each fold's "
                             "estimators applied to the same 2,000 frames of the independent set, one noise draw per magnitude.",
                             f"Fold-0 rerun against the published fold-0 file: max |difference| {dev:.2e} nm.", ""]
    for m0, rows in runs[0].items():
        out[m0], nout[m0] = {}, {"U": {}, "N": {}}
        fm = f"{NETS[m0]}_trained_at_m0"
        md += [f"## m0 = {float(m0):g}", "", "| δ | F-linear | F-linear, normalised | F-network | R-network |", "|---|---|---|---|---|"]
        for d in rows:
            r = {"m": rows[d]["m"]}
            for c in ("linear_fit_at_m0", fm, "e041_noise_range"):
                v = np.array([run[m0][d][c] for run in runs])
                r[c], r[c + "_sd"], r[c + "_folds"] = float(v.mean()), float(v.std(ddof=1)), [float(x) for x in v]
            out[m0][d] = r
            dk = f"{float(d):.1f}"
            nv = [n[m0]["N"].get(dk) for n in norm]
            uv = [n[m0]["U"].get(dk) for n in norm]
            if all(x is not None for x in nv):
                nout[m0]["N"][dk] = float(np.mean(nv)); nout[m0]["U"][dk] = float(np.mean(uv))
            nn = f"{np.mean(nv):.3f} ± {np.std(nv, ddof=1):.3f}" if all(x is not None for x in nv) else "—"
            md.append(f"| {float(d):+.1f} | {r['linear_fit_at_m0']:.3f} ± {r['linear_fit_at_m0_sd']:.3f} | {nn} | "
                      f"{r[fm]:.3f} ± {r[fm + '_sd']:.3f} | {r['e041_noise_range']:.3f} ± {r['e041_noise_range_sd']:.3f} |")
        ds = [float(d) for d in rows]
        lin = [out[m0][d]["linear_fit_at_m0"] for d in rows]
        fmv = [out[m0][d][fm] for d in rows]
        rn = [out[m0][d]["e041_noise_range"] for d in rows]
        cr = crossing(ds, lin, rn)
        lead = all(f < l for f, l in zip(fmv, lin))
        md += ["", f"- F-linear falls behind R-network at: " + "; ".join(
                   f"{k} {('%.3f mag' % v) if v is not None else 'not within the range tested'}" for k, v in cr.items()),
               f"- F-network ahead of F-linear at every δ tested: {lead} "
               f"(smallest margin {min(l - f for f, l in zip(fmv, lin)):.3f} nm)",
               f"- F-network against R-network: " + "; ".join(
                   f"{k} {('%.3f mag' % v) if v is not None else 'no crossing within the range tested'}"
                   for k, v in crossing(ds, fmv, rn).items()), ""]
        # per fold, for the record: the F-linear / R-network crossing in each fold
        for k, run in enumerate(runs):
            lk = [run[m0][d]["linear_fit_at_m0"] for d in rows]; rk = [run[m0][d]["e041_noise_range"] for d in rows]
            ck = crossing(ds, lk, rk)
            md.append(f"  - fold {k}: F-linear behind R-network at " + "; ".join(
                f"{a} {('%.3f' % v) if v is not None else '—'}" for a, v in ck.items()))
        md.append("")
    (K / "flux_mismatch_g05_v2_5fold.json").write_text(json.dumps(out, indent=1))
    (A / "norm_mismatch_v2_5fold.json").write_text(json.dumps({"recipe": "v2", "folds": 5, "rows": nout}, indent=1))
    (K / "flux_mismatch_g05_v2_5fold.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
