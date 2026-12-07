#!/usr/bin/env python
"""Candidate figure: one comparison, three readings.

  (a) wavefront-error RMSE (1-px-eroded pupil, map space, nm, log y) against stellar
      magnitude m in [3, 10], photons per frame on the top axis, for the four estimators;
  (b) linear / network RMSE ratio (> 1 = network better) for the three readings, with the
      reading-2 crossing found by linear interpolation and labelled with its photon count.

Every plotted value is read from a results file; nothing is typed in. The flux-matched
networks are read for EVERY level in results/flux_matched_pair_5fold_summary.json that
carries a `flux_matched` entry, so levels added later (e.g. 4.5 and 10) appear automatically.

Before drawing, the script
  * rebuilds the 5-fold summary from the per-fold paired file (flux_matched_pair_5fold.json),
  * rebuilds the range-trained curve from the five per-fold harness noise sweeps,
  * rebuilds the five-fold crossing scan from the per-fold linear file + those sweeps,
  * checks the published ratios at m = 3, 6, 9 and the crossing m = 5.82 (1.8e5 photons),
and writes all of it to the numbers file. On any FAIL it exits 1 WITHOUT writing the PNG.

Usage:  CUDA_VISIBLE_DEVICES="" python -B figures/make_cand_fig_readings.py
        -> results/cand_fig_readings.png, results/cand_fig_readings_numbers.md
"""
from __future__ import annotations
import sys as _sys
from pathlib import Path as _Path
_ROOT = _Path(__file__).resolve().parents[1]          # the repository root (README.md, "Layout")
_sys.path[:0] = [str(_ROOT / _d) for _d in ('linear', 'analysis', 'figures')] + [str(_ROOT)]   # code folders importable by name

import csv
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import figtext; figtext.install()  # Liberation Sans and sentence-case labels on every savefig (figtext.py)
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator  # noqa: E402

HERE = Path(__file__).resolve().parents[1]
R = HERE / "results"

# project helper imported by explicit file path (never via sys.path, so no backup copy can shadow it)
_spec = importlib.util.spec_from_file_location("ul_photon_axis", HERE / "figures" / "photon_axis.py")
_pa = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_pa)
add_photon_axis, photons = _pa.add_photon_axis, _pa.photons

# palette shared with make_figure_notebooks.py
TEAL, PLUM, AMBER, GREY, INK = "#0f766e", "#7c3aed", "#b45309", "#94a3b8", "#334155"
# house text sizes of figstyle.py (printed points; this figure is drawn at its 180 mm print width)
plt.rcParams.update({
    "font.size": 7.5, "axes.labelsize": 7.5, "xtick.labelsize": 6.8, "ytick.labelsize": 6.8,
    "legend.fontsize": 6.6, "axes.grid": True, "grid.alpha": 0.25, "axes.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.03,
})

F_MIX = R / "linear_noise_curve.csv"                 # mixed-fit linear, log(1+I), 5-fold
F_SCAN = R / "crossover_sqrt_full.csv"               # flux-matched linear (fold 0) + range-trained (5-fold), 71 levels
F_CONF = R / "crossover_sqrt_confirm.csv"            # 13-level five-fold scan across the crossing
F_CONF_PF = R / "crossover_sqrt_confirm_perfold_linear.csv"   # its per-fold flux-matched linear values
F_PAIR = R / "flux_matched_pair_5fold_summary.json"  # paired shared frames, 5-fold summary
F_PAIR_PF = R / "flux_matched_pair_5fold.json"       # the same, per fold (raw input of the summary)
SWEEPS = sorted((R / "runs").glob("e021-f0*/noise_sweep/noise_sweep_summary_by_magnitude.csv"))
OUT_PNG = R / "cand_fig_readings.png"
OUT_MD = R / "cand_fig_readings_numbers.md"
# UL_LINEAR_V2=1: linear recipe v2 inputs (linear_cache.py), outputs *_v2; the comparisons with the values printed in
# the manuscript (recipe v1) are then reported as INFO, the internal consistency checks stay PASS/FAIL.
import os  # noqa: E402
V2 = os.environ.get("UL_LINEAR_V2") == "1"
if V2:
    F_MIX = R / "linear_noise_curve_v2.csv"
    F_SCAN = R / "crossover_sqrt_full_v2_5fold.csv"      # 2026-12-01: five-fold mean F-linear (was fold 0, *_v2.csv)
    F_CONF = R / "crossover_sqrt_confirm_v2.csv"
    F_CONF_PF = R / "crossover_sqrt_confirm_v2_linear.csv"
    F_PAIR = R / "flux_matched_pair_5fold_v2_summary.json"
    F_PAIR_PF = R / "flux_matched_pair_5fold_v2.json"
    OUT_PNG = R / "cand_fig_readings_v2.png"
    OUT_MD = R / "cand_fig_readings_v2_numbers.md"
M_LO, M_HI = 3.0, 10.0


def read_csv(p):
    with open(p) as fh:
        return list(csv.DictReader(fh))


def key(m):
    return round(float(m), 2)


def crossing(x, y):
    """first crossing of y = 1, linear interpolation of y between neighbouring points"""
    for i in range(len(x) - 1):
        if (y[i] - 1.0) * (y[i + 1] - 1.0) <= 0 and y[i] != y[i + 1]:
            return float(x[i] + (x[i + 1] - x[i]) * (1.0 - y[i]) / (y[i + 1] - y[i]))
    return float("nan")


# ----------------------------------------------------------------------------------- load
mix = sorted((r for r in read_csv(F_MIX) if M_LO <= float(r["level"]) <= M_HI), key=lambda r: float(r["level"]))
m_mix = np.array([float(r["level"]) for r in mix])
v_mix = np.array([float(r["rmse_e1_nm_mean"]) for r in mix])
s_mix = np.array([float(r["rmse_e1_nm_std"]) for r in mix])
n_mix = sorted({int(r["n_folds"]) for r in mix})

scan = sorted(read_csv(F_SCAN), key=lambda r: float(r["level"]))
m_sc = np.array([float(r["level"]) for r in scan])
v_lin = np.array([float(r["linear_matched_nm"]) for r in scan])
v_net = np.array([float(r["dl_e021_nm"]) for r in scan])
net_at = {key(m): v for m, v in zip(m_sc, v_net)}

conf = sorted(read_csv(F_CONF), key=lambda r: float(r["level"]))
m_cf = np.array([float(r["level"]) for r in conf])
v_cf_lin = np.array([float(r["linear_matched_nm"]) for r in conf])
v_cf_net = np.array([float(r["dl_e021_nm"]) for r in conf])
r_cf = v_cf_lin / v_cf_net

pair = json.load(open(F_PAIR))
FM, skipped = [], []
for k in sorted(pair, key=float):
    s = pair[k]
    if "flux_matched" not in s:
        skipped.append(f"{k} (no F-network)")
        continue
    if not (M_LO - 1e-9 <= float(k) <= M_HI + 1e-9):
        skipped.append(f"{k} (outside m = 3-10)")
        continue
    pf = np.array(s.get("per_fold_lin_over_fm", []), dtype=float)
    FM.append(dict(m=float(k), photons=float(s["photons"]), lin=s["linear"][0], lin_sd=s["linear"][1],
                   rt=s["e021"][0], rt_sd=s["e021"][1], fm=s["flux_matched"][0], fm_sd=s["flux_matched"][1],
                   frac=s.get("frac_fm_better", float("nan")), per_fold=pf))
    FM[-1]["ratio"] = FM[-1]["lin"] / FM[-1]["fm"]             # ratio of five-fold means (headline)
fm_by_m = {key(d["m"]): d for d in FM}

# reading 1: mixed-fit linear / range-trained network, at the mixed-fit levels
miss = [m for m in m_mix if key(m) not in net_at]
if miss:
    raise SystemExit(f"R-network missing at mixed-fit levels {miss}")
r1_net = np.array([net_at[key(m)] for m in m_mix])
r1 = v_mix / r1_net
# reading 2: flux-matched linear / range-trained network, 71 levels
r2 = v_lin / v_net
xo_71 = crossing(m_sc, r2)    # drawn line (five-fold mean F-linear)
xo_13 = crossing(m_cf, r_cf)  # five-fold scan (drawn dots) -> the published 5.82

# ------------------------------------------------------------ independent recomputation from raw
checks, fails = [], []


def record(name, got, want, ok, info=False):
    status = "INFO" if info else ("PASS" if ok else "FAIL")
    checks.append((name, got, want, status))
    if status == "FAIL":
        fails.append(name)


def check_fmt(name, got, want, fmt, published=False):
    record(name, fmt.format(got), fmt.format(want), fmt.format(got) == fmt.format(want), info=V2 and published)


# R1: the 5-fold summary rebuilt from the per-fold paired file
raw = json.load(open(F_PAIR_PF))
by_level = {}
for kk, row in raw.items():
    fold, lev = kk.split(":")
    by_level.setdefault(key(lev), {})[int(fold)] = row
r1_dev = 0.0
for d in FM:
    rows = by_level.get(key(d["m"]), {})
    folds = sorted(rows)
    if not folds:                       # summary level with no per-fold rows: cannot be rebuilt
        d["n_folds"], d["mean_of_fold_ratios"] = 0, float("nan")
        r1_dev = float("inf")
        continue
    fmk = next(k for k in rows[folds[0]] if k.endswith("_nm") and k.startswith("e") and k != "e021_nm")
    lin = np.array([rows[f]["linear_nm"] for f in folds])
    e21 = np.array([rows[f]["e021_nm"] for f in folds])
    fmv = np.array([rows[f][fmk] for f in folds])
    rebuilt = [lin.mean(), lin.std(ddof=1), e21.mean(), e21.std(ddof=1), fmv.mean(), fmv.std(ddof=1)]
    stored = [d["lin"], d["lin_sd"], d["rt"], d["rt_sd"], d["fm"], d["fm_sd"]]
    dev = max(abs(a - b) for a, b in zip(rebuilt, stored))
    dev = max(dev, float(np.max(np.abs(lin / fmv - d["per_fold"]))) if len(d["per_fold"]) else dev)
    d["n_folds"] = len(folds)
    d["mean_of_fold_ratios"] = float(np.mean(lin / fmv))
    r1_dev = max(r1_dev, dev)
record("summary JSON rebuilt from per-fold paired file (mean, sd ddof=1, per-fold ratios), all levels",
       f"max abs dev {r1_dev:.1e}; folds {sorted({d['n_folds'] for d in FM})}", "< 1e-9; 5 folds",
       r1_dev < 1e-9 and {d["n_folds"] for d in FM} == {5})

# R2: range-trained curve rebuilt from the five per-fold harness noise sweeps
sweep, sweep_n, sweep_folds = {}, set(), []
for f in SWEEPS:
    sweep_folds.append(f.parent.parent.name)
    for r in read_csv(f):
        if r["noise_level"] and r.get("rmse_scaled_mean_e1"):
            sweep_n.add(int(r["n_samples"]))
            sweep.setdefault(key(r["noise_level"]), []).append(float(r["rmse_scaled_mean_e1"]) * 1e9)
n_per_lvl = sorted({len(sweep.get(key(m), [])) for m in m_sc})
dev_net = max(abs(np.mean(sweep[key(m)]) - v) for m, v in zip(m_sc, v_net))
record("range-trained curve: max abs(CSV - mean of 5 per-fold noise sweeps), 71 levels",
       f"{dev_net:.2e} nm; folds per level {n_per_lvl}", "< 6e-5 nm (4-dp CSV rounding); [5]",
       dev_net < 6e-5 and n_per_lvl == [5])
dev_cf = max(abs(np.mean(sweep[key(m)]) - v) for m, v in zip(m_cf, v_cf_net))
record("range-trained values in the 13-level scan vs per-fold sweeps", f"{dev_cf:.2e} nm", "< 6e-5 nm",
       dev_cf < 6e-5)

# R3: five-fold crossing rebuilt from per-fold linear values + per-fold sweeps
pfl = sorted(read_csv(F_CONF_PF), key=lambda r: float(r["level"]))
m_pf = np.array([float(r["level"]) for r in pfl])
lin_pf = np.array([[float(r[f"fold{i}"]) for i in range(5)] for r in pfl])        # (13, 5)
net_pf = np.array([[np.nan] * 5 for _ in m_pf])
for i, f in enumerate(SWEEPS):
    fi = int(f.parent.parent.name.split("-f")[1][:2])
    vals = {key(r["noise_level"]): float(r["rmse_scaled_mean_e1"]) * 1e9 for r in read_csv(f) if r["noise_level"]}
    net_pf[:, fi] = [vals[key(m)] for m in m_pf]
r_raw = lin_pf.mean(1) / net_pf.mean(1)
xo_raw = crossing(m_pf, r_raw)
pf_cross = [crossing(m_pf, lin_pf[:, i] / net_pf[:, i]) for i in range(5)]
check_fmt("five-fold crossing rebuilt from per-fold linear + per-fold sweeps (m)", xo_raw, 5.82, "{:.2f}", True)
record("  ... equals the crossing of the stored 13-level scan", f"{xo_raw:.4f} vs {xo_13:.4f}",
       "|diff| < 0.005", abs(xo_raw - xo_13) < 0.005)
record("per-fold crossings (min-max), methods quote 5.70-5.92", f"{min(pf_cross):.2f}-{max(pf_cross):.2f}",
       "5.70-5.92", f"{min(pf_cross):.2f}-{max(pf_cross):.2f}" == "5.70-5.92", info=V2)
# provenance of the 71-point flux-matched linear line: the five-fold mean of the per-fold scan (since 2026-12-01;
# before, fold 0 alone)
f0 = {key(r["level"]): float(r["linear_mean_nm"]) for r in pfl}
dev_f0 = max(abs(v - f0[key(m)]) for m, v in zip(m_sc, v_lin) if key(m) in f0)
record("71-level F-linear line = five-fold mean of the per-fold scan (13 shared levels)",
       f"max abs dev {dev_f0:.1e} nm", "< 6e-5 nm", dev_f0 < 6e-5)


# published values
def at(xs, ys, m):
    i = np.where(np.isclose(xs, m))[0]
    if len(i) != 1:
        raise SystemExit(f"level {m} not found exactly once")
    return float(ys[i[0]])


for m, w1, w2, w3 in [(3, 3.60, 0.67, 1.29), (6, 2.08, 1.04, 1.27), (9, 2.09, 1.63, 1.40)]:
    check_fmt(f"range ratio at m={m}", at(m_mix, r1, m), w1, "{:.2f}", True)
    check_fmt(f"mixed ratio at m={m}", at(m_sc, r2, m), w2, "{:.2f}", True)
    if key(m) in fm_by_m:
        check_fmt(f"matched ratio at m={m} (ratio of five-fold means)", fm_by_m[key(m)]["ratio"], w3, "{:.2f}", True)
    else:
        record(f"matched ratio at m={m}", "absent", f"{w3:.2f}", False)
for m, wl, wr, wf in [(3, 1.269, 1.903, 0.985), (6, 2.995, 2.885, 2.358), (9, 9.943, 6.100, 7.096)]:
    if key(m) in fm_by_m:
        d = fm_by_m[key(m)]
        check_fmt(f"paired F-linear at m={m} [nm]", d["lin"], wl, "{:.3f}", True)
        check_fmt(f"paired R-network at m={m} [nm]", d["rt"], wr, "{:.3f}", True)
        check_fmt(f"paired F-network at m={m} [nm]", d["fm"], wf, "{:.3f}", True)
check_fmt("reading-2 crossing, 13-level five-fold scan (equals the 71-level line, marked in panel b)", xo_13, 5.82, "{:.2f}", True)
check_fmt("photons per frame at that crossing", float(photons(xo_13)), 1.8e5, "{:.1e}", True)
record("reading-2 crossing, 71-level five-fold line (drawn)", f"{xo_71:.2f}", "5.84 (Results text)",
       f"{xo_71:.2f}" == "5.84", info=V2)
for d in FM:
    if len(d["per_fold"]):
        claimed = key(d["m"]) in (3.0, 6.0, 9.0)
        record(f"matched ratio > 1 in every fold at m={d['m']:g}",
               f"min {d['per_fold'].min():.3f} of {len(d['per_fold'])}", "> 1" if claimed else "(not claimed)",
               bool(np.all(d["per_fold"] > 1)), info=not claimed)


# ----------------------------------------------------------------------------- numbers file
def ph(m):
    return f"{float(photons(m)):.3e}"


L = ["# Candidate figure \"one comparison, three readings\": every plotted value", "",
     "Generated by `make_cand_fig_readings.py`; do not edit by hand. Metric: wavefront-error RMSE in map "
     "space on the 1-px-eroded pupil, nm, per-frame RMSE averaged over validation frames (mean-RMSE "
     "convention; verified for the network sweep: fold 0, m = 3, mean of 2000 per-sample RMSEs = "
     "1.8816 nm = stored value). Ratios are linear / network (> 1 = network better). Photons per frame "
     "= 3.9e10 x 10^(-0.4 m) x 1 ms (`photon_axis.py`).", "",
     "## Sources", "",
     "| series (panel) | file / column | input | folds | marker |", "|---|---|---|---|---|",
     f"| R-linear (a), range ratio numerator (b) | `{F_MIX.name}` `rmse_e1_nm_mean` | log(1+I), one map fitted on m ~ U(3,10) | "
     f"{'/'.join(map(str, n_mix))} (mean; bars = fold sd, hidden by marker) | grey circles + line |",
     f"| F-linear (a), mixed ratio numerator (b) | `{F_SCAN.name}` `linear_matched_nm` | sqrt(I), refit at each m | "
     "**five-fold mean**, 71 levels | amber line |",
     f"| R-network (a), range ratio/2 denominator (b) | `{F_SCAN.name}` `dl_e021_nm` | network | "
     f"5 (mean of per-fold harness sweeps; {'/'.join(map(str, sorted(sweep_n)))} frames per fold and level) | teal line |",
     f"| F-network (a), matched ratio denominator (b) | `{F_PAIR.name}` `flux_matched` | network trained at that m | "
     "5 (mean; bars = fold sd, ddof=1), paired shared frames | plum squares |",
     f"| F-linear, paired (a), matched ratio numerator (b) | `{F_PAIR.name}` `linear` | sqrt(I), refit at each m | "
     "5 (mean; bars = fold sd, ddof=1), paired shared frames | small open amber circles |",
     f"| mixed ratio, five-fold scan (b) | `{F_CONF.name}` `linear_matched_nm / dl_e021_nm` | - | 5 (ratio of five-fold means), 13 levels | small open amber dots |",
     "", "Reading 1 = R-linear / R-network at the 15 mixed-fit levels m = 3, 3.5, ..., 10 "
     f"(network value at the same m from `{F_SCAN.name}`). Reading 2 = F-linear / R-network, "
     "71 levels (five-fold mean linear over five-fold mean network). Reading 3 = F-linear / F-network "
     "on paired shared frames, plotted as the ratio of the five-fold means; bar = min to max of the five per-fold "
     "ratios (`per_fold_lin_over_fm`).", ""]
if skipped:
    L += [f"Summary levels not plotted: {', '.join(skipped)}.", ""]
L += ["## Flux-matched networks and the paired F-linear (every level in the summary)", "",
      "| m | photons/frame | F-network [nm] | F-linear, paired [nm] | range-trained, paired [nm] "
      "| matched ratio (ratio of means) | mean of per-fold ratios | per-fold ratios | min-max | frames flux-matched net better |",
      "|---|---|---|---|---|---|---|---|---|---|"]
for d in FM:
    pf = d["per_fold"]
    rng = f"{pf.min():.4f}-{pf.max():.4f}" if len(pf) else "-"
    L.append(f"| {d['m']:g} | {d['photons']:.3e} | {d['fm']:.3f} +- {d['fm_sd']:.3f} | {d['lin']:.3f} +- {d['lin_sd']:.3f} | "
             f"{d['rt']:.3f} +- {d['rt_sd']:.3f} | {d['ratio']:.4f} | {d['mean_of_fold_ratios']:.4f} | "
             f"{', '.join(f'{x:.4f}' for x in pf) or '-'} | {rng} | {d['frac']:.3f} |")
L += ["", "Bar visibility: F-network fold sd "
      f"{min(d['fm_sd'] for d in FM):.3f}-{max(d['fm_sd'] for d in FM):.3f} nm, paired linear fold sd "
      f"{min(d['lin_sd'] for d in FM):.3f}-{max(d['lin_sd'] for d in FM):.3f} nm; reading-3 fold range extends at most "
      f"{max(np.log10(max(d['per_fold'].max() / d['ratio'], d['ratio'] / d['per_fold'].min())) for d in FM if len(d['per_fold'])):.3f} "
      "decades from the square. On these log axes most bars are no larger than the marker.", "",
      "## Mixed-fit linear and range ratio (15 levels)", "",
      "| m | photons/frame | R-linear [nm] mean +- sd | R-network [nm] | range ratio |",
      "|---|---|---|---|---|"]
for m, v, s, n, r in zip(m_mix, v_mix, s_mix, r1_net, r1):
    L.append(f"| {m:g} | {ph(m)} | {v:.4f} +- {s:.4f} | {n:.4f} | {r:.4f} |")
L += ["", "## Flux-matched linear (five-fold mean), R-network, mixed ratio (71 levels)", "",
      "| m | photons/frame | F-linear [nm] | R-network [nm] | mixed ratio |", "|---|---|---|---|---|"]
for m, a_, b_, r in zip(m_sc, v_lin, v_net, r2):
    L.append(f"| {m:.1f} | {ph(m)} | {a_:.4f} | {b_:.4f} | {r:.4f} |")
L += ["", "## Reading 2, five-fold scan across the crossing (13 levels)", "",
      "| m | F-linear, 5-fold mean [nm] | range-trained [nm] | ratio (stored) | ratio rebuilt from per-fold files | per-fold ratios |",
      "|---|---|---|---|---|---|"]
for i, m in enumerate(m_cf):
    j = int(np.where(np.isclose(m_pf, m))[0][0])
    L.append(f"| {m:.1f} | {v_cf_lin[i]:.4f} | {v_cf_net[i]:.4f} | {r_cf[i]:.4f} | {r_raw[j]:.4f} | "
             f"{', '.join(f'{x:.4f}' for x in lin_pf[j] / net_pf[j])} |")
L += ["", "## Crossing of mixed ratio (linear interpolation of the ratio between neighbouring levels)", "",
      f"- 13-level five-fold scan: **m = {xo_13:.4f} = {float(photons(xo_13)):.3e} photons per frame** "
      "(marked and labelled in panel b; the published 5.82 = 1.8e5).",
      f"- Same, rebuilt from per-fold files: m = {xo_raw:.4f}; per-fold crossings "
      f"{', '.join(f'{x:.3f}' for x in pf_cross)} (min {min(pf_cross):.3f}, max {max(pf_cross):.3f}, "
      f"sd {np.std(pf_cross, ddof=1):.3f}).",
      f"- 71-level five-fold line (drawn): m = {xo_71:.4f} = {float(photons(xo_71)):.3e} photons per frame; "
      f"differs by {abs(xo_71 - xo_13):.3f} mag (invisible at figure scale).", "",
      "## Regression checks", "", "| quantity | computed | published / expected | status |", "|---|---|---|---|"]
L += [f"| {a} | {b} | {c} | {s} |" for a, b, c, s in checks]
L += ["", f"**Result: {'ALL PASS' if not fails else 'FAILED: ' + '; '.join(fails)}.**", ""]
OUT_MD.write_text("\n".join(L))
print("\n".join(f"{s:4s}  {a}: {b}  (expected {c})" for a, b, c, s in checks))
print("wrote", OUT_MD)
if fails:
    print("\nREGRESSION CHECK FAILED -> PNG not written:", *fails, sep="\n  ", file=sys.stderr)
    sys.exit(1)

# ------------------------------------------------------------------------------------- draw
# 2026-11-16: drawn at the manuscript's text width (31pc = 130.7 mm) so lines and markers keep their
# printed size; figtext.py sets every text to 8 pt as shown
fig, (axa, axb) = plt.subplots(1, 2, figsize=(31 * 12 / 72.27, 4.4))
XL = (2.8, 10.2)
fm_m = np.array([d["m"] for d in FM])
SQ = dict(fmt="s", ms=5.0, color=PLUM, mec="white", mew=0.5, capsize=0, elinewidth=1.3, zorder=6)

# (a) RMSE vs m
h_mix = axa.errorbar(m_mix, v_mix, yerr=s_mix, fmt="o-", color=GREY, ms=3.4, lw=1.4, capsize=0, zorder=2)
h_lin, = axa.plot(m_sc, v_lin, "-", color=AMBER, lw=1.8, zorder=3)
h_net, = axa.plot(m_sc, v_net, "-", color=TEAL, lw=1.8, zorder=3)
h_pl = axa.errorbar(fm_m, [d["lin"] for d in FM], yerr=[d["lin_sd"] for d in FM], fmt="o", ms=3.6,
                    mfc="white", mec=AMBER, mew=1.0, color=AMBER, capsize=0, zorder=5)
h_fm = axa.errorbar(fm_m, [d["fm"] for d in FM], yerr=[d["fm_sd"] for d in FM], **SQ)
axa.set_yscale("log")
axa.set_ylim(0.8, 18)
axa.yaxis.set_major_locator(FixedLocator([1, 2, 5, 10]))
axa.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
axa.yaxis.set_minor_locator(NullLocator())
axa.set_ylabel("WFE RMSE, eroded pupil [nm]")
axa.legend([h_mix, h_lin, h_pl, h_net, h_fm],
           [r"R-linear, $\log(1+I)$",          # fold counts are in the caption
            r"F-linear, $\sqrt{I}$",
            r"F-linear, paired frames",
            "R-network",
            r"F-network, paired frames"],
           loc="upper left", bbox_to_anchor=(-0.17, -0.23), frameon=False, handlelength=2.0,
           borderaxespad=0.0, labelspacing=0.35)

# (b) ratios
axb.axhline(1.0, color=INK, ls="--", lw=0.9, zorder=1)
h_r1, = axb.plot(m_mix, r1, "o-", color=GREY, ms=3.4, lw=1.4, zorder=2)
# reading 2 mixes two estimators, so it is INK, as in every other figure (finding V11)
h_r2, = axb.plot(m_sc, r2, "-", color=INK, lw=1.8, zorder=3)
# 2026-12-01: the 13-level dots are no longer drawn: with five-fold F-linear on the 71 levels they repeat the line
yerr = np.array([[d["ratio"] - d["per_fold"].min(), d["per_fold"].max() - d["ratio"]] if len(d["per_fold"]) else [0.0, 0.0]
                 for d in FM]).T
h_r3 = axb.errorbar(fm_m, [d["ratio"] for d in FM], yerr=yerr, **SQ)
axb.plot([xo_71], [1.0], "o", ms=6, mfc="white", mec=INK, mew=1.2, zorder=7)
n_xo = float(photons(xo_71))
e = int(np.floor(np.log10(n_xo)))
axb.annotate(f"$m$ = {xo_71:.2f}\n{n_xo / 10 ** e:.1f}$\\times$10$^{e}$ photons",
             xy=(xo_71, 1.0), xytext=(6.35, 0.665), textcoords="data", fontsize=7.5, color=INK,   # 8 pt at text width (2026-11-16)
             ha="left", va="center",
             arrowprops=dict(arrowstyle="-", lw=0.8, color=INK, shrinkA=1, shrinkB=4))
# direct labels for the three readings
LBL = dict(fontsize=7.5, fontweight="bold", ha="left", va="center", zorder=8)
axb.text(3.95, 3.25, "range ratio", color="#64748b", **LBL)
# placed just above the brightest square (not beside it) so later levels such as 4.5 cannot collide
axb.text(fm_m[0] - 0.08, FM[0]["ratio"] * 1.12, "matched ratio", color=PLUM, **{**LBL, "va": "bottom"})
axb.text(3.25, 0.61 if not V2 else 0.515, "mixed ratio", color=INK, **LBL)   # v2: the curve starts at 0.56
_g = 1.015 if V2 else 1.035        # v2: the five-fold scan reaches m = 7.0 at ratio 1.11; keep the label clear of it
if V2:   # left-anchored just right of the scan's last point (m = 7.0)
    axb.text(max(m_cf) + 0.25, 1.0 * _g, "network better", color=INK, fontsize=6.8, ha="left", va="bottom")
else:
    axb.text(9.95, 1.0 * _g, "network better", color=INK, fontsize=6.8, ha="right", va="bottom")
axb.text(9.95, 1.0 / _g, "linear better", color=INK, fontsize=6.8, ha="right", va="top")
axb.set_yscale("log")
axb.set_ylim(0.55 if not V2 else 0.48, 4.6)
axb.yaxis.set_major_locator(FixedLocator([0.6, 0.8, 1, 1.5, 2, 3, 4]))
axb.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
axb.yaxis.set_minor_locator(NullLocator())
axb.set_ylabel("RMSE ratio, linear / network")
axb.legend([h_r1, h_r2, h_r3],
           ["range ratio: R-linear / R-network",
            "mixed ratio: F-linear / R-network",
            "matched ratio: F-linear / F-network\n"
            "(paired frames; bars: range over the five folds)"],
           loc="upper left", bbox_to_anchor=(-0.17, -0.23), frameon=False, handlelength=2.0,
           borderaxespad=0.0, labelspacing=0.35)

for ax, letter in ((axa, "a"), (axb, "b")):
    ax.set_xlim(*XL)
    ax.set_xticks(range(3, 11))
    ax.set_xlabel(r"stellar magnitude $m$ (fainter →)")
    ax.grid(alpha=0.25, which="major")
    sec = add_photon_axis(ax, label="photons per frame")
    sec.xaxis.label.set_size(7.5); sec.tick_params(labelsize=6.8)
    ax.text(-0.17, 1.22, letter, transform=ax.transAxes, fontsize=11, fontweight="bold", va="top", ha="left")

fig.tight_layout(w_pad=2.2)
fig.savefig(OUT_PNG, dpi=300)
print("wrote", OUT_PNG)
