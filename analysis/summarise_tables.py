#!/usr/bin/env python
"""Recompute printed values of Supplementary Tables S1, S5, S9, S10, S12 and S13 from the result files.

The values covered here were computed for the paper outside the scripts of this repository, or only in the
output of a notebook, and the notebooks in this repository are kept without outputs. One exception:
run_kasi_g00_compare.py also fits the secondary-dataset floor of Table S12, but it writes
results/kasi/g00_replication.json, and it needs the prepared secondary dataset.

For each value the script prints the recomputed value, the value printed in the paper and "match" or
"DIFFERS". The printed values are hard-coded in the dict PRINTED below, transcribed from the Supplementary
Information with ASCII "-" for both the minus sign and the en dash; they are used only as the comparison
column, never as an input. A recomputed value is formatted with the printed value's number of decimals and
sign style, and it matches when the two strings are equal.

Usage, from the repository root once the analyses have written their result files to results/ (needs only numpy
and the Python standard library; no data, no GPU):

    python -B analysis/summarise_tables.py [--root DIR]

--root is the directory that holds results/; by default the directory of this script if it holds
results/leaderboard.csv, otherwise the current directory. The exit status is 0 when every value matches and
1 otherwise.

What is recomputed, and from which files (all under results/):

(a) Supplementary Table S1, epochs and hours per fold of every training condition: the range over the
    condition's runs of leaderboard.csv columns epochs_run and wall_clock_sec / 3600. Also the three ranges
    quoted in Supplementary Note "Cost of fitting at each flux" (F-networks, primary dataset: e044, e049,
    e045, e046, e050; F-networks, secondary dataset: e047, e048; R-network: e021).
(b) Supplementary Table S5, R-network column: five-fold mean and fold s.d. (ddof = 1) of the error at each
    magnitude, from runs/e021-f0[0-4]-*/noise_sweep/noise_sweep_summary_by_magnitude.csv, column
    rmse_scaled_mean_e1 (the per-frame RMSE over the pupil eroded by one pixel, averaged over the frames of
    the fold's validation set, in metres).
(c) Supplementary Table S9, angular-error ratio: the pooled ratio sqrt((1 - <cos>_lin) / (1 - <cos>_net))
    from the pooled mean cos theta in norm_diagnostic_v2_linear.json (F-linear) and norm_diagnostic.json
    (R-network), and its "+/-", the fold s.d. (ddof = 1) of the same ratio computed fold by fold. The per-fold
    values come from fold_spread_v2.json, whose field angular_ratio holds (1 - cos_lin) / (1 - cos_net) for
    each fold, so the per-fold angular-error ratio is its square root.
(d) Supplementary Table S10, even - odd: the five-fold mean of the per-fold difference between the
    even-mode and odd-mode premiums, and the range of that difference over the five folds, from
    fold_spread_v2.json (primary dataset, e021) and kasi/fold_spread_g00_v2.json (secondary dataset, e041).
(e) Supplementary Table S12, R-network columns of both datasets. The five-fold mean error at each of the 71
    magnitudes m = 3.0, 3.1, ..., 10.0 is read from column dl_e021_nm of crossover_sqrt_full_v2_5fold.csv
    (primary) and column dl_e041_nm of kasi/crossover_g00_full_v2_5fold.csv (secondary); the script checks
    that each column equals the mean of the five per-fold noise sweeps. Exponent: least-squares line of
    log10 RMSE against m over the stated magnitudes, nothing subtracted, converted to a power of N by
    exponent = -slope / 0.4 (N is proportional to 10^(-0.4 m)); these are the fits of
    notebooks/fig3_noise_scaling.ipynb, applied here to both datasets. Growth: error at m = 10 divided by
    error at m = 3. Individual folds: the same fit over m >= 7 to each fold's own sweep. Floor: least-squares
    fit of RMSE(m) = sqrt(F^2 + A 10^(beta (m - 3))) over m = 3-10 to the mean of the five sweeps, started
    from (F, A, beta) = (1, 1, 0.25), with the standard error of F from the covariance matrix scaled by the
    residual variance; exponent above the floor = -beta / 0.8. This is the fit of floor_fit in
    run_kasi_g00_compare.py, which calls scipy.optimize.curve_fit; here it is solved with a numpy
    Levenberg-Marquardt iteration, which on these inputs agrees with curve_fit to five significant digits in
    F, its standard error and beta.
(f) Supplementary Table S13, R-network column (secondary dataset): mean and fold standard deviation (ddof 1)
    of rmse_scaled_mean_e1 x 1e9 over the five e041 noise sweeps, as (b) for the primary dataset.

Values of these tables that other scripts already write are not recomputed here; for example the even-mode
and odd-mode premiums of Table S10 (results/fold_spread_v2.md, written by run_fold_spread.py) and the
F-linear columns of Table S12 (results/linear71_5fold_summary.md, written by summarise_linear71_5fold.py).
"""
from __future__ import annotations
import sys as _sys
from pathlib import Path as _Path
_ROOT = _Path(__file__).resolve().parents[1]          # the repository root (README.md, "Layout")
_sys.path[:0] = [str(_ROOT / _d) for _d in ('linear', 'analysis', 'figures')] + [str(_ROOT)]   # code folders importable by name

import argparse
import csv
import glob
import json
import re
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------------------------------------------------
# Values printed in the paper (Supplementary Information). Comparison column only; nothing is computed
# from them.
# ---------------------------------------------------------------------------------------------------------
PRINTED = {
    # Supplementary Table S1: experiment id -> (row label, folds, epochs, hours per fold)
    "S1": {
        "e021": ("R-network, primary, training m 3-10", "5", "79-98", "2.6-3.2"),
        "e044": ("F-network, primary, m 3", "5", "158-192", "5.0-6.0"),
        "e049": ("F-network, primary, m 4.5", "5", "126-170", "3.9-5.3"),
        "e045": ("F-network, primary, m 6", "5", "91-111", "2.8-3.6"),
        "e046": ("F-network, primary, m 9", "5", "46-53", "1.4-1.6"),
        "e050": ("F-network, primary, m 10", "5", "43-47", "1.3-1.5"),
        "e051": ("F-network with read noise, primary, m 3", "fold 0", "142", "4.4"),
        "e052": ("F-network with read noise, primary, m 6", "fold 0", "77", "2.4"),
        "e053": ("F-network with read noise, primary, m 9", "fold 0", "68", "2.1"),
        "e041": ("R-network, secondary 20 nm, training m 3-10", "5", "85-125", "1.9-2.8"),
        "e047": ("F-network, secondary 20 nm, m 3", "5", "165-201", "3.7-5.8"),
        "e048": ("F-network, secondary 20 nm, m 6", "5", "127-159", "2.8-3.7"),
        "e042": ("R-network, 10-40 nm frames, training m 3-10", "5", "83-125", "1.9-2.8"),
        "e043": ("R-network, 0.625-160 nm frames, training m 3-10", "5", "85-123", "4.0-5.4"),
    },
    # Supplementary Note "Cost of fitting at each flux": label -> (experiment ids, epochs, hours per fold)
    "S1_text": {
        "F-networks, primary dataset": (("e044", "e049", "e045", "e046", "e050"), "43-192", "1.3-6.0"),
        "F-networks, secondary dataset": (("e047", "e048"), "127-201", "2.8-5.8"),
        "R-network, primary dataset": (("e021",), "79-98", "2.6-3.2"),
    },
    # Supplementary Table S5, R-network column: m -> "five-fold mean +/- fold s.d." (nm)
    "S5": {3.0: "1.901 +/- 0.107", 5.0: "2.362 +/- 0.057", 5.5: "2.593 +/- 0.054", 6.0: "2.882 +/- 0.054",
           7.0: "3.651 +/- 0.056", 8.0: "4.695 +/- 0.079", 9.0: "6.064 +/- 0.067", 10.0: "8.046 +/- 0.101"},
    # Supplementary Table S13, R-network column (secondary dataset): m -> "five-fold mean +/- fold s.d." (nm)
    "S13": {3.0: "1.645 +/- 0.071", 5.0: "1.895 +/- 0.088", 5.5: "2.035 +/- 0.085", 6.0: "2.233 +/- 0.078",
            7.0: "2.801 +/- 0.072", 8.0: "3.714 +/- 0.060", 9.0: "5.127 +/- 0.113", 10.0: "7.307 +/- 0.194"},
    # Supplementary Table S9, row "angular-error ratio": m -> "pooled ratio +/- fold s.d."
    "S9": {3: "0.49 +/- 0.03", 6: "0.90 +/- 0.02", 8: "1.29 +/- 0.02", 9: "1.40 +/- 0.02", 10: "1.39 +/- 0.02"},
    # Supplementary Table S10, columns "even - odd": m -> "mean (lowest fold to highest fold)"
    "S10": {
        "primary": {3: "-0.02 (-0.06 to +0.00)", 6: "+0.16 (+0.15 to +0.18)", 8: "+0.31 (+0.29 to +0.33)",
                    9: "+0.28 (+0.27 to +0.29)", 10: "+0.20 (+0.17 to +0.21)"},
        "secondary": {3: "-0.02 (-0.06 to +0.01)", 6: "-0.04 (-0.07 to -0.01)", 8: "+0.01 (-0.02 to +0.03)",
                      9: "+0.06 (+0.03 to +0.07)", 10: "+0.05 (+0.03 to +0.06)"},
    },
    # Supplementary Table S12, R-network columns, with the individual-fold range from its caption and beta
    # from the text of Supplementary Note "Error growth with photon count" (printed for the primary dataset only)
    "S12": {
        "primary": {"exponent, m >= 7": "-0.29", "exponent, m = 7-8.5": "-0.28", "exponent, m = 8.5-10": "-0.30",
                    "error at m = 3 (nm)": "1.90", "error at m = 10 (nm)": "8.05", "growth, m = 3 to 10": "4.2",
                    "floor F (nm)": "1.53 +/- 0.01", "exponent above the floor": "-0.32",
                    "beta of the floor fit (per magnitude)": "0.254",
                    "individual folds, exponent, m >= 7": "-0.27 to -0.30"},
        "secondary": {"exponent, m >= 7": "-0.35", "exponent, m = 7-8.5": "-0.32", "exponent, m = 8.5-10": "-0.38",
                      "error at m = 3 (nm)": "1.64", "error at m = 10 (nm)": "7.31", "growth, m = 3 to 10": "4.4",
                      "floor F (nm)": "1.540 +/- 0.003", "exponent above the floor": "-0.40",
                      "beta of the floor fit (per magnitude)": None,
                      "individual folds, exponent, m >= 7": "-0.33 to -0.36"},
    },
}

DATASETS = {  # dataset -> (R-network experiment, fold_spread file, 71-magnitude scan, network column of the scan)
    "primary": ("e021", "fold_spread_v2.json", "crossover_sqrt_full_v2_5fold.csv", "dl_e021_nm"),
    "secondary": ("e041", "kasi/fold_spread_g00_v2.json", "kasi/crossover_g00_full_v2_5fold.csv", "dl_e041_nm"),
}

NUM = re.compile(r"(?<![\d.])[+-]?\d+(?:\.\d+)?")     # a sign counts only where it cannot be a range dash
RESULTS: list[bool] = []


# ---------------------------------------------------------------------------------------------------------
# comparison
# ---------------------------------------------------------------------------------------------------------
def like(printed: str, values) -> str:
    """Write `values` into the template of `printed`: each number takes the decimals and sign style of the
    printed number in its place."""
    toks = list(NUM.finditer(printed))
    if len(toks) != len(values):
        return " ".join(f"{v:.4g}" for v in values) + " (different number of values)"
    out, pos = [], 0
    for t, v in zip(toks, values):
        s = t.group()
        dec = len(s.split(".")[1]) if "." in s else 0
        out += [printed[pos:t.start()], f"{v:{'+' if s.startswith('+') else ''}.{dec}f}"]
        pos = t.end()
    return "".join(out) + printed[pos:]


def report(label: str, recomputed: str, printed: str | None) -> None:
    if printed is None:
        print(f"  {label:<52} {recomputed:>24} {'(not printed)':>24}")
        return
    ok = recomputed == printed
    RESULTS.append(ok)
    print(f"  {label:<52} {recomputed:>24} {printed:>24}  {'match' if ok else 'DIFFERS'}")


def check(label: str, values, printed: str | None) -> None:
    if printed is None:
        report(label, " ".join(f"{v:.4f}" for v in values), None)
    else:
        report(label, like(printed, values), printed)


def header(title: str, source: str) -> None:
    print(f"\n{title}\n  from {source}")
    print(f"  {'':<52} {'recomputed':>24} {'printed':>24}")


# ---------------------------------------------------------------------------------------------------------
# readers
# ---------------------------------------------------------------------------------------------------------
def sweeps(res: Path, exp: str) -> dict[int, dict[float, float]]:
    """fold -> {m: R-network error in nm} from the five per-fold noise sweeps (the noise-free row is skipped)."""
    out: dict[int, dict[float, float]] = {}
    for f in sorted(glob.glob(str(res / "runs" / f"{exp}-f0[0-4]-*" / "noise_sweep"
                                  / "noise_sweep_summary_by_magnitude.csv"))):
        fold = int(Path(f).parts[-3].split("-f")[1][:2])
        if fold in out:
            raise SystemExit(f"two noise sweeps for {exp} fold {fold}")
        out[fold] = {round(float(r["noise_level"]), 1): float(r["rmse_scaled_mean_e1"]) * 1e9
                     for r in csv.DictReader(open(f)) if r["noise_level"]}
    if sorted(out) != [0, 1, 2, 3, 4]:
        raise SystemExit(f"{exp}: noise sweeps found for folds {sorted(out)}, expected 0-4")
    return out


def direct_fit(m: np.ndarray, y: np.ndarray, lo: float = 7.0, hi: float = 10.0) -> float:
    """Power of N of a least-squares line of log10 RMSE against m over lo <= m <= hi, nothing subtracted."""
    k = (m >= lo - 1e-9) & (m <= hi + 1e-9)
    return float(-np.polyfit(m[k], np.log10(y[k]), 1)[0] / 0.4)


def floor_fit(m: np.ndarray, y: np.ndarray, p0=(1.0, 1.0, 0.25), max_iter: int = 1000):
    """Least-squares fit of y = sqrt(F^2 + A 10^(beta (m - 3))) by Levenberg-Marquardt.

    Returns |F|, the standard error of F (covariance inv(J^T J) scaled by SSR / (n - 3), as curve_fit
    returns by default), beta, and whether the iteration converged."""
    def model(p):
        F, A, b = p
        with np.errstate(invalid="ignore", over="ignore"):
            e = 10.0 ** (b * (m - 3.0))
            f = np.sqrt(F * F + A * e)
            J = np.column_stack([F / f, e / (2 * f), A * e * np.log(10.0) * (m - 3.0) / (2 * f)])
        return f, J

    p = np.asarray(p0, dtype=float)
    f, J = model(p)
    r = y - f
    ssr = float(r @ r)
    lam, converged = 1e-3, False
    for _ in range(max_iter):
        H = J.T @ J
        step = np.linalg.solve(H + lam * np.diag(np.diag(H)), J.T @ r)
        fn, Jn = model(p + step)
        rn = y - fn
        ssr_n = float(rn @ rn)
        if np.isfinite(ssr_n) and ssr_n <= ssr:
            small = ssr - ssr_n <= 1e-15 * ssr or bool(np.all(np.abs(step) <= 1e-12 * (np.abs(p) + 1e-12)))
            p, f, J, r, ssr = p + step, fn, Jn, rn, ssr_n
            lam = max(lam / 10.0, 1e-15)
            if small:
                converged = True
                break
        else:
            lam *= 10.0
            if lam > 1e15:
                converged = True      # no step lowers the sum of squares: a minimum to machine precision
                break
    cov = np.linalg.inv(J.T @ J) * ssr / (len(y) - len(p))
    return abs(float(p[0])), float(np.sqrt(cov[0, 0])), float(p[2]), converged


# ---------------------------------------------------------------------------------------------------------
# the five items
# ---------------------------------------------------------------------------------------------------------
def table_s1(res: Path) -> None:
    runs: dict[str, list[tuple[int, int, float]]] = {}
    seen = set()
    for r in csv.DictReader(open(res / "leaderboard.csv")):
        if r["status"] != "done" or r["exp_id"] not in PRINTED["S1"]:
            continue
        if r["instance_id"] in seen:
            raise SystemExit(f"leaderboard.csv has two done rows for {r['instance_id']}")
        seen.add(r["instance_id"])
        runs.setdefault(r["exp_id"], []).append((int(r["fold"]), int(float(r["epochs_run"])),
                                                 float(r["wall_clock_sec"]) / 3600.0))

    def ranges(exps):
        v = [x for e in exps for x in runs.get(e, [])]
        ep, hr = [x[1] for x in v], [x[2] for x in v]
        return ([min(ep), max(ep)], [min(hr), max(hr)]) if len(v) > 1 else ([ep[0]], [hr[0]])

    header("(a) Supplementary Table S1: epochs to early stopping and wall-clock hours per fold",
           "results/leaderboard.csv (epochs_run; wall_clock_sec / 3600), lowest to highest over the folds")
    for exp, (label, p_folds, p_ep, p_hr) in PRINTED["S1"].items():
        print(f"  {label} ({exp})")
        if exp not in runs:
            report("    folds", "no done runs", p_folds)
            continue
        folds = sorted(x[0] for x in runs[exp])
        report("    folds", "5" if folds == [0, 1, 2, 3, 4] else
               ("fold 0" if folds == [0] else ",".join(map(str, folds))), p_folds)
        ep, hr = ranges([exp])
        check("    epochs", ep, p_ep)
        check("    hours per fold", hr, p_hr)
    print("  Supplementary Note \"Cost of fitting at each flux\", text (the three read-noise runs, e051-e053, "
          "are not included)")
    for label, (exps, p_ep, p_hr) in PRINTED["S1_text"].items():
        print(f"  {label} ({', '.join(exps)})")
        ep, hr = ranges(exps)
        check("    epochs", ep, p_ep)
        check("    hours per fold", hr, p_hr)


def table_s5(res: Path) -> None:
    per = sweeps(res, "e021")
    header("(b) Supplementary Table S5: R-network, five-fold mean +/- fold s.d. (nm)",
           "results/runs/e021-f0[0-4]-*/noise_sweep/noise_sweep_summary_by_magnitude.csv (rmse_scaled_mean_e1)")
    for m, printed in PRINTED["S5"].items():
        v = np.array([per[f][m] for f in sorted(per)])
        check(f"m = {m:.1f}", [v.mean(), v.std(ddof=1)], printed)


def table_s13(res: Path) -> None:
    per = sweeps(res, "e041")
    header("(f) Supplementary Table S13: R-network, secondary dataset, five-fold mean +/- fold s.d. (nm)",
           "results/runs/e041-f0[0-4]-*/noise_sweep/noise_sweep_summary_by_magnitude.csv (rmse_scaled_mean_e1)")
    for m, printed in PRINTED["S13"].items():
        v = np.array([per[f][m] for f in sorted(per)])
        check(f"m = {m:.1f}", [v.mean(), v.std(ddof=1)], printed)


def table_s9(res: Path) -> None:
    lin = json.loads((res / "norm_diagnostic_v2_linear.json").read_text())["per_cell"]
    net = json.loads((res / "norm_diagnostic.json").read_text())["per_cell"]
    fs = json.loads((res / "fold_spread_v2.json").read_text())["per_level"]
    header("(c) Supplementary Table S9: angular-error ratio, F-linear / R-network, pooled +/- fold s.d.",
           "results/norm_diagnostic_v2_linear.json, results/norm_diagnostic.json (pooled cos theta); "
           "results/fold_spread_v2.json (per fold)")
    for m, printed in PRINTED["S9"].items():
        cl, cn = lin[f"linear@{m:g}"]["cos_theta"], net[f"dl@{m:g}"]["cos_theta"]
        pooled = np.sqrt((1.0 - cl) / (1.0 - cn))
        per_fold = np.sqrt(np.array(fs[f"{m:g}"]["angular_ratio"]["folds"]))
        check(f"m = {m:g}", [pooled, per_fold.std(ddof=1)], printed)


def table_s10(res: Path) -> None:
    for ds in ("primary", "secondary"):
        exp, fs_file = DATASETS[ds][0], DATASETS[ds][1]
        fs = json.loads((res / fs_file).read_text())["per_level"]
        header(f"(d) Supplementary Table S10: even - odd premium, {ds} dataset ({exp}), "
               "five-fold mean (lowest to highest fold)", f"results/{fs_file}")
        for m, printed in PRINTED["S10"][ds].items():
            c = fs[f"{m:g}"]
            d = np.array(c["premium_even"]["folds"]) - np.array(c["premium_odd"]["folds"])
            if len(d) != 5:
                raise SystemExit(f"{fs_file} m = {m:g}: {len(d)} folds, expected 5")
            check(f"m = {m:g}", [d.mean(), d.min(), d.max()], printed)


def table_s12(res: Path) -> None:
    for ds in ("primary", "secondary"):
        exp, _, scan_file, col = DATASETS[ds]
        pr = PRINTED["S12"][ds]
        rows = list(csv.DictReader(open(res / scan_file)))
        m = np.array([float(r["level"]) for r in rows])
        y = np.array([float(r[col]) for r in rows])
        per = sweeps(res, exp)
        sweep_mean = np.array([np.mean([per[f][round(x, 1)] for f in per]) for x in m])
        header(f"(e) Supplementary Table S12: R-network, {ds} dataset ({exp})",
               f"results/{scan_file} ({col}, {len(m)} magnitudes, m = {m.min():g}-{m.max():g}); "
               f"results/runs/{exp}-f0[0-4]-*/noise_sweep/")
        diff = float(np.abs(sweep_mean - y).max())
        ok = diff < 1e-3
        RESULTS.append(ok)
        print(f"  check: {col} equals the mean of the five sweeps to {diff:.1e} nm "
              f"({'ok' if ok else 'FAILED, tolerance 1e-3 nm'})")
        check("exponent, m >= 7", [direct_fit(m, y)], pr["exponent, m >= 7"])
        check("exponent, m = 7-8.5", [direct_fit(m, y, 7.0, 8.5)], pr["exponent, m = 7-8.5"])
        check("exponent, m = 8.5-10", [direct_fit(m, y, 8.5, 10.0)], pr["exponent, m = 8.5-10"])
        i3, i10 = int(np.argmin(np.abs(m - 3.0))), int(np.argmin(np.abs(m - 10.0)))
        check("error at m = 3 (nm)", [y[i3]], pr["error at m = 3 (nm)"])
        check("error at m = 10 (nm)", [y[i10]], pr["error at m = 10 (nm)"])
        check("growth, m = 3 to 10", [y[i10] / y[i3]], pr["growth, m = 3 to 10"])
        k = (m >= 3.0 - 1e-9) & (m <= 10.0 + 1e-9)
        F, F_se, beta, converged = floor_fit(m[k], sweep_mean[k])
        if not converged:
            RESULTS.append(False)
            print("  floor fit: the iteration did not converge")
        print(f"    floor fit over {int(k.sum())} magnitudes to the mean of the five sweeps: F = {F:.4f} nm, "
              f"standard error {F_se:.4f} nm, beta = {beta:.4f} per magnitude")
        check("floor F (nm)", [F, F_se], pr["floor F (nm)"])
        check("exponent above the floor", [-beta / 0.8], pr["exponent above the floor"])
        check("beta of the floor fit (per magnitude)", [beta], pr["beta of the floor fit (per magnitude)"])
        single = [direct_fit(np.array(sorted(v)), np.array([v[x] for x in sorted(v)])) for v in per.values()]
        check("individual folds, exponent, m >= 7", [max(single), min(single)],
              pr["individual folds, exponent, m >= 7"])
        print("    per fold: " + ", ".join(f"fold {f} {s:+.4f}" for f, s in zip(sorted(per), single)))


def main() -> int:
    here = Path(__file__).resolve().parents[1]
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--root", default=None,
                    help="directory that holds results/ (default: this script's directory if it holds "
                         "results/leaderboard.csv, otherwise the current directory)")
    a = ap.parse_args()
    root = Path(a.root) if a.root else (here if (here / "results" / "leaderboard.csv").is_file() else Path.cwd())
    res = root / "results"
    if not (res / "leaderboard.csv").is_file():
        raise SystemExit(f"{res / 'leaderboard.csv'} not found; run from the repository root or pass --root")
    print(f"reading {res}")
    table_s1(res)
    table_s5(res)
    table_s9(res)
    table_s10(res)
    table_s12(res)
    table_s13(res)
    n_bad = RESULTS.count(False)
    print(f"\n{len(RESULTS) - n_bad} of {len(RESULTS)} values and checks match; {n_bad} differ.")
    return 0 if n_bad == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
