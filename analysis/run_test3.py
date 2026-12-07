#!/usr/bin/env python
"""Test on the third dataset (2026-11-27): 2,000 new 20 nm wavefronts through the KASI GUI optics (the optics of the
second dataset), delivered at 180 x 180 and as the central 144 x 144 crop. Converted and checked by
data_prep/build_test3.py (data_kasi/t3_144, data_kasi/t3_180).

Nothing is fitted, trained or chosen here. Every estimator is an existing one, applied unchanged; each fold's models are
applied to all 2,000 frames (the five folds are five training splits, not five test splits).

  set "t3_144"  second-dataset estimators (trained on data_kasi/g00): F-linear (√I, recipe v2, cached fit per fold and
                magnitude), R-linear (log(1+I), cached), R-network e041, F-networks e047 (m = 3) and e048 (m = 6).
                Same optics and reference state as g00 (build_test3.py: mean-PSF correlation 0.9998), so this is a
                second independent test set like g05 (Supplementary Table S14).
  set "t3_180"  primary-dataset estimators (180 x 180 input): F-linear, R-linear, R-network e021, F-networks e044, e049,
                e045, e046, e050. The primary dataset was simulated at 633 nm with another dark-hole state; its mean
                frame differs from the third dataset's (log mean-PSF correlation 0.45 under every flip or rotation), so
                this is a test across optics, not a test of the primary comparison.

Noise: one photon-noise draw per magnitude, numpy default_rng(20261127 * 100 + round(10 m)), applied to the 2,000 clean
frames with the benchmark's noise (each frame scaled to N(m) photons, Poisson), shared by every estimator and fold.
Score: per-frame map RMSE over the eroded pupil (nm), as in the paper; linear maps are their coefficients expanded on the
test pupil basis, network maps are used as output.

Usage: python -B analysis/run_test3.py --set t3_144 --device cuda:0 ; python -B analysis/run_test3.py --set t3_180 --device cuda:0
       python -B analysis/run_test3.py --report
Output: results/test3_2026-11-27/<set>/<estimator>_f<k>.npz (per-frame errors per level), summary.json, README.md
"""
from __future__ import annotations
import sys as _sys
from pathlib import Path as _Path
_ROOT = _Path(__file__).resolve().parents[1]          # the repository root (README.md, "Layout")
_sys.path[:0] = [str(_ROOT / _d) for _d in ('linear', 'analysis', 'figures')] + [str(_ROOT)]   # code folders importable by name

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import yaml

HERE = Path(__file__).resolve().parents[1]
OUT = HERE / "results" / "test3_2026-11-27"
import linear_cache as lc  # noqa: E402
from run_baselines import add_photon_noise_batch, masked_rmse, log  # noqa: E402

SETS = {
    "t3_144": dict(train="g00", rnet="e041", fnets={3.0: "e047", 6.0: "e048"},
                   levels=[3.0, 5.0, 5.5, 6.0] + [round(6.2 + 0.1 * i, 1) for i in range(13)] + [8.0, 9.0, 10.0]),
    "t3_180": dict(train="primary", rnet="e021", fnets={3.0: "e044", 4.5: "e049", 6.0: "e045", 9.0: "e046", 10.0: "e050"},
                   levels=[3.0, 4.5, 6.0, 9.0, 10.0]),
}
CODE = ["run_test3.py", "linear_cache.py", "run_baselines.py", "data_prep/build_test3.py"]


def test_rng(L, r=0):
    """Draw r of the test noise at magnitude L; r = 0 is the draw of the first scoring (summary.md)."""
    return np.random.default_rng(20261127 * 100 + int(round(L * 10)) + 1000 * r)


def run_dir(exp, fold):
    ds = sorted(d for d in (HERE / "results" / "runs").glob(f"{exp}-f{fold:02d}-*") if (d / "checkpoints" / "best.ckpt").is_file())
    return ds[-1]


def score_set(name, device, r=0):
    import torch
    from scipy.ndimage import binary_erosion
    from ulbench.zernike import build_basis
    from ulbench.evaluate import _load_model
    from ulbench.registry import load_plugins
    load_plugins()
    S = SETS[name]
    cfg = yaml.safe_load((HERE / "base.yaml").read_text())
    div = float(cfg.get("val_metric_divisor", 2.0e-7))       # as linear_cache.FoldData
    zmf, exps = float(cfg.get("zero_mag_flux", 3.9e10)), float(cfg.get("exposure_time", 1e-3))
    d = HERE / "data_kasi" / name
    cam = np.load(d / "raw_cam.npy").astype(np.float32)
    y = np.load(d / "raw_mir.npy").astype(np.float64) / div
    mask = np.load(d / "mask.npy").astype(bool)
    train_mask = np.load(lc.data_dir(S["train"]) / cfg["mask_file"]).astype(bool)
    assert np.array_equal(mask, train_mask), "test pupil != training pupil"
    e1 = binary_erosion(mask, iterations=1)
    basis = build_basis(mask, jmin=int(cfg["zernike_jmin"]), jmax=int(cfg["zernike_jmax"]), erode_px=int(cfg["zernike_erode_px"]))
    H = cam.shape[1]; P = ((H + 31) // 32) * 32; pb = (P - H) // 2; pa = P - H - pb
    noisy = {L: add_photon_noise_batch(cam, L, test_rng(L, r), zmf, exps).astype(np.float32) for L in S["levels"]}
    out = OUT / name if r == 0 else OUT / f"{name}_draws" / f"r{r}"
    out.mkdir(parents=True, exist_ok=True)
    to_nm = div * 1e9

    def save(est, fold, levels, per, extra):
        np.savez(out / f"{est}_f{fold}.npz", levels=np.array(levels), per_frame_rmse_nm=np.array(per), meta=json.dumps(extra))

    for fold in range(5):
        t0 = time.time()
        # linear: cached fits (nothing is fitted here; a missing fit is an error)
        for est, prot, feats in (("F-linear", "F", "sqrt"), ("R-linear", "R", "log1p")):
            if (out / f"{est}_f{fold}.npz").exists():
                continue
            per, lev = [], []
            for L in S["levels"]:
                fit = lc.load(S["train"], fold, prot, feats, None if prot == "R" else L)
                if fit is None:
                    if prot == "F":
                        continue
                    raise SystemExit(f"no cached {prot} fit for {S['train']} fold {fold}")
                c = lc.coeffs(fit, noisy[L], feats)
                per.append(masked_rmse(basis.expand(c), y, e1) * to_nm); lev.append(L)
            save(est, fold, lev, per, {"train": S["train"], "protocol": prot, "features": feats})
        # networks
        for est, exp, levs in [("R-network", S["rnet"], S["levels"])] + \
                              [(f"F-network_m{m:g}", e, [m]) for m, e in S["fnets"].items()]:
            if (out / f"{est}_f{fold}.npz").exists():
                continue
            rd = run_dir(exp, fold)
            rcfg = yaml.safe_load((rd / "resolved_config.yaml").read_text())
            assert rcfg["input_transform"] == "log1p_div10" and int(rcfg["pad_to_multiple"]) == 32
            model = _load_model(str(rd / "checkpoints" / "best.ckpt"), rcfg).to(device).eval().float()
            per = []
            with torch.no_grad():
                for L in levs:
                    pf = np.empty(len(cam))
                    for s in range(0, len(cam), 32):
                        x = (np.log1p(noisy[L][s:s + 32]) / 10.0).astype(np.float32)
                        x = np.pad(x, ((0, 0), (pb, pa), (pb, pa)), mode="reflect")
                        o = model(torch.from_numpy(x[:, None]).to(device))
                        o = (o["map"] if isinstance(o, dict) else o).float().cpu().numpy()[:, 0, pb:pb + H, pb:pb + H]
                        pf[s:s + len(o)] = masked_rmse(o.astype(np.float64), y[s:s + len(o)], e1) * to_nm
                    per.append(pf)
            save(est, fold, levs, per, {"exp": exp, "run_dir": rd.name})
            del model; torch.cuda.empty_cache()
        log(f"{name} draw {r} fold {fold} done ({time.time() - t0:.0f}s)")


def load_all(name, d=None):
    res = {}
    for f in sorted((d or OUT / name).glob("*_f[0-4].npz")):
        est, fold = f.stem.rsplit("_f", 1)
        z = np.load(f)
        for L, per in zip(z["levels"], z["per_frame_rmse_nm"]):
            res.setdefault(est, {}).setdefault(round(float(L), 1), {})[int(fold)] = per
    return res


def report():
    summ = {}
    L = ["# Third dataset: test of the existing estimators on 2,000 new wavefronts", "",
         "Conditions: README.md in this folder. Per-frame map RMSE over the eroded pupil (nm). Each fold's estimators are "
         "applied unchanged to all 2,000 frames; one noise draw per magnitude, shared by every estimator and fold. "
         "Mean over the 2,000 frames for each fold, then mean ± s.d. over the five folds.", ""]
    for name in ("t3_144", "t3_180"):
        res = load_all(name)
        if not res:
            continue
        S = SETS[name]
        summ[name] = {}
        ests = ["F-linear", "R-linear", "R-network"] + [f"F-network_m{m:g}" for m in S["fnets"]]
        L += [f"## {name}" + (" (second-dataset estimators; independent test)" if name == "t3_144"
                              else " (primary-dataset estimators; test across optics)"), "",
              "| m | photons | " + " | ".join(e.replace("_m", " (m=") + (")" if "_m" in e else "") for e in ests[:3]) +
              " | F-network | F-linear / F-network | F-linear / R-network | R-linear / R-network | frames F-network better |",
              "|" + "---|" * 10]
        for lv in S["levels"]:
            row, rec = [], {}
            for e in ests[:3]:
                d = res.get(e, {}).get(lv)
                if d and len(d) == 5:
                    m = [d[k].mean() for k in range(5)]
                    rec[e] = (float(np.mean(m)), float(np.std(m, ddof=1)))
                    row.append(f"{rec[e][0]:.3f} ± {rec[e][1]:.3f}")
                else:
                    row.append("—")
            fe = f"F-network_m{lv:g}"
            d = res.get(fe, {}).get(lv)
            if d and len(d) == 5:
                m = [d[k].mean() for k in range(5)]
                rec["F-network"] = (float(np.mean(m)), float(np.std(m, ddof=1)))
                fl = res["F-linear"][lv]
                ratios = [fl[k].mean() / d[k].mean() for k in range(5)]
                better = np.mean([np.mean(d[k] < fl[k]) for k in range(5)])
                rec["ratio_Flin_Fnet"] = (float(np.mean(ratios)), float(np.std(ratios, ddof=1)))
                rec["frames_Fnet_better"] = float(better)
                fn = f"{rec['F-network'][0]:.3f} ± {rec['F-network'][1]:.3f}"
                rr = f"{rec['ratio_Flin_Fnet'][0]:.3f} ± {rec['ratio_Flin_Fnet'][1]:.3f}"
                fb = f"{better:.2f}"
            else:
                fn = rr = fb = "—"

            def ratio(a, b):
                if a in rec and b in rec:
                    da, db = res[a][lv], res[b][lv]
                    rs = [da[k].mean() / db[k].mean() for k in range(5)]
                    rec[f"ratio_{a}_{b}"] = (float(np.mean(rs)), float(np.std(rs, ddof=1)))
                    return f"{np.mean(rs):.3f} ± {np.std(rs, ddof=1):.3f}"
                return "—"
            mix, rng_ = ratio("F-linear", "R-network"), ratio("R-linear", "R-network")
            N = zmf_n(lv)
            L.append(f"| {lv:g} | {N:.2g} | " + " | ".join(row) + f" | {fn} | {rr} | {mix} | {rng_} | {fb} |")
            summ[name][f"{lv:g}"] = rec
        # crossing of the five-fold mean curves, F-linear against R-network
        xs = [lv for lv in S["levels"] if "F-linear" in summ[name].get(f"{lv:g}", {}) and "R-network" in summ[name][f"{lv:g}"]]
        dd = [summ[name][f"{x:g}"]["F-linear"][0] - summ[name][f"{x:g}"]["R-network"][0] for x in xs]
        cross = None
        for i in range(1, len(xs)):
            if dd[i - 1] < 0 <= dd[i]:
                cross = xs[i - 1] + (xs[i] - xs[i - 1]) * (-dd[i - 1]) / (dd[i] - dd[i - 1])
        summ[name]["crossing_Flinear_Rnetwork_m"] = cross
        L += ["", f"F-linear and R-network cross at m = {cross:.2f}" if cross else "F-linear and R-network do not cross on this grid", ""]
    (OUT / "summary.json").write_text(json.dumps(summ, indent=1))
    (OUT / "summary.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


def report_draws():
    """Noise repetition: draws r = 0..K-1 (r = 0 is the first scoring). For each estimator and level: the five-fold mean
    error per draw; its s.d. over draws (scoring noise) next to the s.d. over folds averaged over draws (training split)."""
    summ, L = {}, ["# Noise repetition on the third dataset", "",
                   "Each draw is one photon-noise realisation per magnitude, shared by every estimator and fold "
                   "(seed 20261127·100 + round(10 m) + 1000 r; r = 0 is the draw of summary.md). Per draw: mean over "
                   "the 2,000 frames, then over the five folds. 's.d. draws' = spread of that five-fold mean over draws "
                   "(scoring noise); 's.d. folds' = spread over the five folds within a draw, averaged over draws "
                   "(training split).", ""]
    for name in ("t3_144", "t3_180"):
        dirs = [OUT / name] + sorted((OUT / f"{name}_draws").glob("r*"), key=lambda p: int(p.name[1:]))
        draws = [load_all(name, d) for d in dirs if any(d.glob("*_f4.npz"))]
        if len(draws) < 2:
            continue
        S = SETS[name]; summ[name] = {"n_draws": len(draws)}
        L += [f"## {name} ({len(draws)} draws)", "",
              "| m | estimator | mean error (nm) | s.d. draws | s.d. folds | F-linear / estimator | s.d. draws (ratio) |",
              "|---|---|---|---|---|---|---|"]
        for lv in S["levels"]:
            ests = ["F-linear", "R-linear", "R-network"] + ([f"F-network_m{lv:g}"] if lv in S["fnets"] else [])
            for e in ests:
                if not all(lv in dr.get(e, {}) and len(dr[e][lv]) == 5 for dr in draws):
                    continue
                fm = np.array([[dr[e][lv][k].mean() for k in range(5)] for dr in draws])          # draws x folds
                means = fm.mean(1)
                rec = {"mean": float(means.mean()), "sd_draws": float(means.std(ddof=1)),
                       "sd_folds": float(fm.std(1, ddof=1).mean())}
                rr = ""
                if e != "F-linear":
                    ratio = np.array([[dr["F-linear"][lv][k].mean() / dr[e][lv][k].mean() for k in range(5)] for dr in draws]).mean(1)
                    rec.update(ratio_Flin=float(ratio.mean()), ratio_sd_draws=float(ratio.std(ddof=1)))
                    rr = f"{ratio.mean():.4f} | {ratio.std(ddof=1):.4f}"
                else:
                    rr = "— | —"
                summ[name].setdefault(f"{lv:g}", {})[e] = rec
                L.append(f"| {lv:g} | {e.replace('_m', ' (m=') + (')' if '_m' in e else '')} | {rec['mean']:.4f} | "
                         f"{rec['sd_draws']:.4f} | {rec['sd_folds']:.4f} | {rr} |")
        # crossing per draw
        xs = [lv for lv in S["levels"]]
        cr = []
        for dr in draws:
            dd = [np.mean([dr["F-linear"][x][k].mean() for k in range(5)]) - np.mean([dr["R-network"][x][k].mean() for k in range(5)])
                  for x in xs]
            c = None
            for i in range(1, len(xs)):
                if dd[i - 1] < 0 <= dd[i]:
                    c = xs[i - 1] + (xs[i] - xs[i - 1]) * (-dd[i - 1]) / (dd[i] - dd[i - 1])
            cr.append(c)
        ok = [c for c in cr if c is not None]
        summ[name]["crossing_per_draw"] = cr
        if ok:
            L += ["", f"F-linear / R-network crossing over draws: {np.mean(ok):.3f} ± {np.std(ok, ddof=1) if len(ok) > 1 else 0:.3f} "
                  f"(range {min(ok):.2f}–{max(ok):.2f}; {len(ok)} of {len(cr)} draws cross)"]
        L.append("")
    (OUT / "noise_draws.json").write_text(json.dumps(summ, indent=1))
    (OUT / "noise_draws.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


def zmf_n(m):
    return 3.9e10 * 10 ** (-0.4 * m) * 1e-3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", choices=list(SETS))
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--draws", type=int, default=1, help="score draws r = 1..K-1 as well (noise repetition)")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    tag = "" if a.draws == 1 else "_draws"
    (OUT / f"code_sha256{tag}.json").write_text(json.dumps({c: hashlib.sha256((HERE / c).read_bytes()).hexdigest() for c in CODE}, indent=1))
    if a.set:
        for r in range(0 if a.draws == 1 else 1, a.draws):
            score_set(a.set, a.device, r)
    if a.report:
        report()
        report_draws()


if __name__ == "__main__":
    main()
