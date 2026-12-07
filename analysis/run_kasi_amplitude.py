#!/usr/bin/env python
"""Amplitude experiments on KASI groups 02-04 (fixed photon conversion, amplitude unknown) — RESULTS §8ao.

E1  does removing the fixed-amplitude prior change the paper's conclusions?
    train {g00: 20 nm fixed, g02: 10-40 nm unknown} x test {20 nm frames (g00), 10-40 nm frames (g02)},
    always on the directions held out in that fold (seed-42 fold of the source index, as in the benchmark).
E2  what changes with amplitude?  train g04 (0.625-160 nm, amplitude unknown) and test on the paired ladder:
    group 03 (8 fixed RMS levels) + the 20 nm frame of the same direction from g00, held-out directions only.
Estimators:
    linear   flux-matched PCA(500)->ridge on sqrt(I), fit per magnitude on the training set as delivered
             (no amplitude information), one fit per (fold, magnitude, training set)
    network  e041 (g00, 20 nm), e042 (g02), e043 (g04) — fold k's checkpoint, inference only
Noise: ``photon_fixed`` model, photons = N(m) * I / REF (REF = mean raw frame sum of the 20 nm baseline).
Test noise for a (test set, magnitude) is generated once for the WHOLE set from a fixed seed, so every fold,
model and estimator sees byte-identical frames (paired comparisons).

Phases:  --phase linear --fold k   -> <out>/linear_fold{k}.npz
         --phase dl --gpu G [--folds 0,1,..] [--models e041,e042]   -> <out>/dl_fold{k}_{exp}.npz
         --phase report            -> <out>.md / .json
"""
from __future__ import annotations
import sys as _sys
from pathlib import Path as _Path
_ROOT = _Path(__file__).resolve().parents[1]          # the repository root (README.md, "Layout")
_sys.path[:0] = [str(_ROOT / _d) for _d in ('linear', 'analysis', 'figures')] + [str(_ROOT)]   # code folders importable by name

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
from run_baselines import log, fold_split, add_photon_noise_batch, build_pca, ridge_fit, masked_rmse  # noqa: E402
from run_linear_matched_fit import make_features  # noqa: E402

DK = HERE / "data_kasi"
SEED, DIV, ZMF, EXPS = 42, 2.0e-7, 3.9e10, 1e-3
REF = 6157562.826488459                      # g00 build_meta psf_sum_mean (raw)
LEV_E1 = [0.0, 3.0, 4.0, 5.0, 5.5, 6.0, 6.5, 7.0, 7.5, 8.0, 9.0, 10.0]
LEV_E2 = [0.0, 3.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0]
TRAIN_SETS = {"g00": "e041", "g02": "e042", "g04": "e043"}
SET_CODE = {"g00": 0, "g02": 2, "g03": 3}


def arrays(g):
    d = DK / g
    return (np.load(d / "raw_cam.npy", mmap_mode="r"), np.load(d / "raw_mir.npy", mmap_mode="r"),
            np.load(d / "source_index.npy") if (d / "source_index.npy").is_file() else np.arange(10000))


def ladder_rms():
    rows = list(csv.DictReader(open(HERE / "data" / "secondary" / "03_rms_validation" / "samples.csv")))
    return np.array([float(r["target_rms_nm"]) for r in rows])


def test_rows(fold):
    """Held-out rows of each test set for this fold (sorted)."""
    _, va = fold_split(10000, 5, SEED, fold)
    vs = set(va.tolist())
    s3 = np.load(DK / "g03" / "source_index.npy")
    r3 = np.flatnonzero([s in vs for s in s3])
    return {"g00": np.sort(va), "g02": np.sort(va), "g03": r3,
            "g00_ladder": np.sort(np.unique(s3[r3]))}       # 20 nm rung of the ladder directions


def noisy_rows(g, L, rows):
    """Noise for the WHOLE set from a fixed seed, then the requested rows -> identical frames everywhere."""
    cam, _, _ = arrays(g)
    full = np.asarray(cam, np.float32)
    rng = np.random.default_rng(20261016 * 1000 + SET_CODE[g] * 100 + int(round(L * 10)))
    out = np.empty((len(rows),) + full.shape[1:])
    want = np.zeros(len(full), bool); want[rows] = True
    pos = {r: i for i, r in enumerate(rows)}
    for s in range(0, len(full), 2000):           # chunked, same stream regardless of which rows are kept
        e = min(s + 2000, len(full))
        n = add_photon_noise_batch(full[s:e], L, rng, ZMF, EXPS, ref_sum=REF)
        for j in np.flatnonzero(want[s:e]):
            out[pos[s + j]] = n[j]
    return out


def phase_linear(a):
    from ulbench.zernike import build_basis
    from scipy.ndimage import binary_erosion
    feats = make_features("sqrt")
    mask = np.load(DK / "g00" / "mask.npy")
    e1 = binary_erosion(mask, iterations=1)
    basis = build_basis(mask, 4, 36, 1)
    k = a.fold
    tr_dirs, _ = fold_split(10000, 5, SEED, k)
    trs = set(tr_dirs.tolist())
    rows = test_rows(k)
    truth = {g: np.asarray(arrays(g if g != "g00_ladder" else "g00")[1][rows[g]], np.float64) / DIV
             for g in ("g00", "g02", "g03", "g00_ladder")}
    train = {}
    for tset in ("g00", "g02", "g04"):                       # preload every training set once
        cam, mir, src = arrays(tset)
        tr = np.flatnonzero([s in trs for s in src]) if tset == "g04" else np.sort(tr_dirs)
        train[tset] = (np.asarray(cam[tr], np.float32),
                       np.concatenate([basis.fit_coeffs(np.asarray(mir[tr[s:s + 2000]], np.float64) / DIV)
                                       for s in range(0, len(tr), 2000)], axis=0))
    res = {}
    t0 = time.time()
    for L in sorted(set(LEV_E1) | set(LEV_E2)):
        # test sets scored at this magnitude: E1 grid for g00/g02, E2 grid for the ladder
        wanted = [g for g in ("g00", "g02") if L in LEV_E1] + [g for g in ("g03", "g00_ladder") if L in LEV_E2]
        frames = {g: noisy_rows("g00" if g == "g00_ladder" else g, L, rows[g]) for g in wanted}
        for tset in ("g00", "g02", "g04"):
            if L not in (LEV_E1 if tset != "g04" else LEV_E2):
                continue
            if a.sets and tset not in a.sets.split(","):      # v2 fit-only pass for some training sets
                continue
            cam_tr, C_tr = train[tset]
            if a.v2:             # recipe v2: shared cache (noise label "fixed": photon_fixed with ref_sum=REF)
                import linear_cache as lc
                from types import SimpleNamespace
                fdx = SimpleNamespace(tag=f"amp_{tset}", fold=k, seed=SEED, cam_tr=cam_tr, C_train=C_tr)
                fit = lc.fit(fdx, "F", "sqrt", L, noise="fixed",
                             noise_fn=lambda f, r, L=L: add_photon_noise_batch(f, L, r, ZMF, EXPS, ref_sum=REF),
                             device=a.device)          # g04 (16,000 frames) uses the lean GPU path automatically
                for g in wanted:
                    x = frames[g]; per = np.empty(len(x))
                    for s in range(0, len(x), 2000):
                        pr = basis.expand(lc.coeffs(fit, x[s:s + 2000], "sqrt"))
                        per[s:s + 2000] = masked_rmse(pr, truth[g][s:s + 2000], e1) * DIV * 1e9
                    res[f"{tset}|{g}|{L:g}"] = per
                log(f"fold {k} m={L:g} train {tset}: linear v2 k={fit['k']} alpha={fit['alpha']:g} " +
                    " ".join(f"{g}:{res[f'{tset}|{g}|{L:g}'].mean():.3f}" for g in wanted) + f" ({time.time()-t0:.0f}s)")
                continue
            rng = np.random.default_rng(SEED * 7919 + k * 10 + SET_CODE.get(tset, 4))
            sub = rng.permutation(len(cam_tr))[:a.pca_fit]
            mean_feat, V = build_pca(feats(add_photon_noise_batch(cam_tr[sub], L, rng, ZMF, EXPS, ref_sum=REF))
                                     .astype(np.float64), min(a.pca_k, len(sub) - 1))
            mean_feat = mean_feat.astype(np.float32); V = V.astype(np.float32)
            Z = np.empty((len(cam_tr), V.shape[1]))
            for s in range(0, len(cam_tr), 2000):
                e = min(s + 2000, len(cam_tr))
                Z[s:e] = (feats(add_photon_noise_batch(cam_tr[s:e], L, rng, ZMF, EXPS, ref_sum=REF)) - mean_feat) @ V
            zmean, zstd, cmean, Wr, alpha, _ = ridge_fit(Z, C_tr, rng, np.logspace(-3, 5, 17))
            del Z
            for g in wanted:
                x = frames[g]; per = np.empty(len(x))
                for s in range(0, len(x), 2000):
                    pr = basis.expand(((((feats(x[s:s + 2000]) - mean_feat) @ V) - zmean) / zstd) @ Wr + cmean)
                    per[s:s + 2000] = masked_rmse(pr, truth[g][s:s + 2000], e1) * DIV * 1e9
                res[f"{tset}|{g}|{L:g}"] = per
            log(f"fold {k} m={L:g} train {tset}: alpha={alpha:.3g} " +
                " ".join(f"{g}:{res[f'{tset}|{g}|{L:g}'].mean():.3f}" for g in wanted) + f" ({time.time()-t0:.0f}s)")
    if a.sets:
        log(f"fold {k}: fit-only pass for training sets {a.sets} done (no npz written)")
        return
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    np.savez(out / f"linear_fold{k}.npz", **{key.replace("|", "__"): v for key, v in res.items()})


def phase_dl(a):
    import os
    os.environ["CUDA_VISIBLE_DEVICES"] = str(a.gpu)
    import torch
    import yaml
    from scipy.ndimage import binary_erosion
    from ulbench.evaluate import _load_model
    from ulbench.registry import load_plugins
    load_plugins()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mask = np.load(DK / "g00" / "mask.npy"); e1 = binary_erosion(mask, iterations=1)
    H = mask.shape[0]; P = ((H + 31) // 32) * 32; pb = (P - H) // 2; pa = P - H - pb
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    for k in [int(x) for x in a.folds.split(",")]:
        rows = test_rows(k)
        truth = {g: np.asarray(arrays(g if g != "g00_ladder" else "g00")[1][rows[g]], np.float64) / DIV
                 for g in ("g00", "g02", "g03", "g00_ladder")}
        frames = {}
        t0 = time.time()
        for tset, exp in TRAIN_SETS.items():
            if exp not in a.models.split(","):
                continue
            res = {}
            rd = sorted(d for d in (HERE / "results" / "runs").glob(f"{exp}-f{k:02d}-*")
                        if (d / "checkpoints" / "best.ckpt").is_file())[-1]
            cfg = yaml.safe_load((rd / "resolved_config.yaml").read_text())
            model = _load_model(str(rd / "checkpoints" / "best.ckpt"), cfg).to(dev).eval()
            for g in ("g00", "g02", "g03", "g00_ladder"):
                for L in (LEV_E1 if g in ("g00", "g02") else LEV_E2):
                    key = (g, L)
                    if key not in frames:
                        frames[key] = noisy_rows("g00" if g == "g00_ladder" else g, L, rows[g])
                    x = frames[key]; per = np.empty(len(x))
                    with torch.no_grad():
                        for s in range(0, len(x), a.batch):
                            xi = np.pad((np.log1p(x[s:s + a.batch]) / 10.0).astype(np.float32),
                                        ((0, 0), (pb, pa), (pb, pa)), mode="reflect")
                            o = model(torch.from_numpy(xi[:, None]).to(dev))
                            o = (o["map"] if isinstance(o, dict) else o).float().cpu().numpy()[:, 0, pb:pb + H, pb:pb + H]
                            per[s:s + len(o)] = masked_rmse(o.astype(np.float64), truth[g][s:s + len(o)], e1)
                    res[f"{tset}|{g}|{L:g}"] = per * DIV * 1e9
            log(f"dl fold {k} {exp}: g00@6 {res[f'{tset}|g00|6'].mean():.3f} g02@6 {res[f'{tset}|g02|6'].mean():.3f} "
                f"({time.time()-t0:.0f}s)")
            np.savez(out / f"dl_fold{k}_{exp}.npz", **{key.replace("|", "__"): v for key, v in res.items()})


def crossing(x, lin, dl):
    d = np.asarray(lin) - np.asarray(dl)
    for i in range(1, len(x)):
        if x[i - 1] > 0 and d[i - 1] < 0 <= d[i]:
            return float(x[i - 1] + (x[i] - x[i - 1]) * (-d[i - 1]) / (d[i] - d[i - 1]))
    return None


def phase_report(a):
    out = Path(a.out)
    dl_dir = Path(a.dl_dir) if a.dl_dir else out
    lin = [dict(np.load(out / f"linear_fold{k}.npz")) for k in range(5)]
    dl = [{} for _ in range(5)]
    for k in range(5):
        for f in sorted(dl_dir.glob(f"dl_fold{k}_e04*.npz")):
            dl[k].update(dict(np.load(f)))
    amp = ladder_rms()
    rows_k = [test_rows(k) for k in range(5)]
    sig = {}            # true e1 RMS per test row, for relative errors
    from scipy.ndimage import binary_erosion
    e1 = binary_erosion(np.load(DK / "g00" / "mask.npy"), iterations=1)

    FOLDS = [list(range(5))]

    def pooled(src, tset, g, L, sel=None):
        """Mean RMSE over all held-out samples of the folds in use (each sample appears in exactly one fold)."""
        v = []
        for k in FOLDS[0]:
            key = f"{tset}__{g}__{L:g}"
            if key not in src[k]:
                return np.nan
            x = src[k][key]
            if sel is not None:
                x = x[sel(k)]
            v.append(x)
        return float(np.concatenate(v).mean())

    def fold_sd(src, tset, g, L, sel=None):
        v = [(src[k][f"{tset}__{g}__{L:g}"][sel(k)] if sel else src[k][f"{tset}__{g}__{L:g}"]).mean() for k in range(5)]
        return float(np.std(v, ddof=1))

    R = {"E1": {}, "E2": {}}
    md = ["# KASI amplitude experiments (fixed photon conversion, amplitude unknown to every estimator)", "",
          "Pooled over the five held-out folds (every direction scored once, by the models that never saw it). "
          "Linear = flux-matched √I fit on the named training set; network = e041 (g00) / e042 (g02) / e043 (g04). "
          "Masked e1 RMSE [nm]; paired, byte-identical noisy frames.", "",
          "## E1 — does an unknown amplitude change the conclusions? (20 nm frames vs 10–40 nm frames)", ""]
    for g, title in (("g00", "test = 20 nm frames (g00)"), ("g02", "test = 10–40 nm frames (g02)")):
        md += [f"### {title}", "", "| m | lin 20nm-train | lin 10–40-train | net e041 (20 nm) | net e042 (10–40) | "
               "ratio 20nm-trained | ratio 10–40-trained |", "|---|---|---|---|---|---|---|"]
        cur = {}
        for L in LEV_E1:
            l0, l2 = pooled(lin, "g00", g, L), pooled(lin, "g02", g, L)
            d0, d2 = pooled(dl, "g00", g, L), pooled(dl, "g02", g, L)
            cur[L] = (l0, l2, d0, d2)
            md.append(f"| {L:g} | {l0:.3f} | {l2:.3f} | {d0:.3f} | {d2:.3f} | {l0 / d0:.2f} | {l2 / d2:.2f} |")
        x0 = crossing(LEV_E1, [cur[L][0] for L in LEV_E1], [cur[L][2] for L in LEV_E1])
        x2 = crossing(LEV_E1, [cur[L][1] for L in LEV_E1], [cur[L][3] for L in LEV_E1])
        per_fold = []
        for k in range(5):
            per_fold.append(crossing(LEV_E1, [lin[k][f"g02__{g}__{L:g}"].mean() for L in LEV_E1],
                                     [dl[k][f"g02__{g}__{L:g}"].mean() for L in LEV_E1]))
        R["E1"][g] = {"table": {str(L): v for L, v in cur.items()}, "crossover_20nm_trained": x0,
                      "crossover_amplitude_unknown": x2, "crossover_amplitude_unknown_per_fold": per_fold}
        fmt = lambda v: "—" if v is None else f"{v:.2f}"
        md += ["", f"Crossover: both trained at 20 nm **{fmt(x0)}** · both trained on 10–40 nm (amplitude unknown) "
               f"**{fmt(x2)}** (per fold {', '.join(fmt(v) for v in per_fold)}).", ""]

    excl = [int(x) for x in a.e2_exclude.split(",") if x != ""]
    fold_sets = [("all five folds", list(range(5)))] + \
                ([(f"excluding fold(s) {a.e2_exclude} (both estimators, paired)", [k for k in range(5) if k not in excl])]
                 if excl else [])
    R2_all = {}
    for tag, fs in fold_sets:
        FOLDS[0] = fs
        R["E2"] = {}
        md += [f"", f"# E2 pooled over {tag}", ""]
        md += ["## E2 — what changes with amplitude? (trained on 0.625–160 nm, amplitude unknown; paired ladder)", "",
               "Rows = ladder RMS. 20 nm = the g00 frame of the same held-out directions. Linear = fit on g04; network = e043.", "",
               "| RMS [nm] | m=0 lin / net | m=3 lin / net | m=6 lin / net | m=10 lin / net | crossover m | "
               "rel. err m=6 lin / net |", "|---|---|---|---|---|---|---|"]
        levels_amp = sorted(set(amp.tolist()) | {20.0})
        for A in levels_amp:
            if A == 20.0:
                g, sel = "g00_ladder", None
                sig_k = lambda k: np.sqrt((np.asarray(arrays("g00")[1][rows_k[k]["g00_ladder"]], np.float64)[:, e1] ** 2).mean(1)) * 1e9
            else:
                g = "g03"
                sel = (lambda A_: (lambda k: amp[rows_k[k]["g03"]] == A_))(A)
                sig_k = (lambda s_: (lambda k: np.sqrt((np.asarray(arrays("g03")[1][rows_k[k]["g03"][s_(k)]], np.float64)[:, e1] ** 2)
                                                       .mean(1)) * 1e9))(sel)
            cur = {L: (pooled(lin, "g04", g, L, sel), pooled(dl, "g04", g, L, sel)) for L in LEV_E2}
            sig_mean = float(np.concatenate([sig_k(k) for k in range(5)]).mean())
            xo = crossing(LEV_E2, [cur[L][0] for L in LEV_E2], [cur[L][1] for L in LEV_E2])
            lead = "network everywhere" if all(cur[L][0] > cur[L][1] for L in LEV_E2 if L > 0) else \
                   ("linear everywhere" if all(cur[L][0] < cur[L][1] for L in LEV_E2 if L > 0) else None)
            R["E2"][f"{A:g}"] = {"table": {str(L): v for L, v in cur.items()}, "signal_e1_nm": sig_mean,
                                "crossover": xo, "lead": lead}
            md.append(f"| {A:g} | {cur[0.0][0]:.3f} / {cur[0.0][1]:.3f} | {cur[3.0][0]:.3f} / {cur[3.0][1]:.3f} | "
                      f"{cur[6.0][0]:.3f} / {cur[6.0][1]:.3f} | {cur[10.0][0]:.3f} / {cur[10.0][1]:.3f} | "
                      f"{(f'{xo:.2f}' if xo else (lead or '—'))} | "
                      f"{cur[6.0][0] / sig_mean:.3f} / {cur[6.0][1] / sig_mean:.3f} |")
        # ---- generalisation across amplitude: every estimator on every ladder rung, relative to the signal ----
        md += ["", "### Relative error on the ladder (error / signal RMS; > 1 = worse than predicting zero)", "",
               "Each estimator outside and inside its training range. Linear trained on g00 (20 nm), g02 (10–40), "
               "g04 (0.6–160); networks e041 / e042 / e043 likewise.", ""]
        for L in (0.0, 6.0, 10.0):
            md += [f"m = {L:g}", "", "| RMS [nm] | lin g00 | lin g02 | lin g04 | net e041 | net e042 | net e043 |",
                   "|---|---|---|---|---|---|---|"]
            R["E2"].setdefault("relative", {})[f"{L:g}"] = {}
            for A in levels_amp:
                if A == 20.0:
                    g, sel = "g00_ladder", None
                else:
                    g, sel = "g03", (lambda A_: (lambda k: amp[rows_k[k]["g03"]] == A_))(A)
                sigA = R["E2"][f"{A:g}"]["signal_e1_nm"]
                vals = [pooled(lin, t, g, L, sel) / sigA for t in ("g00", "g02", "g04")] + \
                       [pooled(dl, t, g, L, sel) / sigA for t in ("g00", "g02", "g04")]
                R["E2"]["relative"][f"{L:g}"][f"{A:g}"] = vals
                md.append(f"| {A:g} | " + " | ".join("—" if not np.isfinite(v) else (f"**{v:.2f}**" if v > 1 else f"{v:.2f}")
                                                     for v in vals) + " |")
            md.append("")
        R2_all[tag] = R["E2"]
    R["E2"] = R2_all
    (out.parent / (out.name + ".json")).write_text(json.dumps(R, indent=1, default=float))
    (out.parent / (out.name + ".md")).write_text("\n".join(md))
    print("\n".join(md))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", required=True, choices=["linear", "dl", "report"])
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--folds", default="0,1,2,3,4")
    ap.add_argument("--models", default="e041,e042,e043")
    ap.add_argument("--e2-exclude", default="", help="folds to drop from the E2 tables (reported as a second block)")
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--pca-k", type=int, default=500)
    ap.add_argument("--pca-fit", type=int, default=3000)
    ap.add_argument("--out", default=str(HERE / "results" / "kasi" / "amplitude"))
    ap.add_argument("--v2", action="store_true", help="linear recipe v2 (shared fits of linear_cache.py)")
    ap.add_argument("--device", default=None, help="v2: torch device for the fits (g04, n = 16,000, takes the lean GPU path)")
    ap.add_argument("--dl-dir", default=None, help="report: directory of dl_fold*_e04*.npz (default --out)")
    ap.add_argument("--sets", default=None, help="v2: fit only these training sets (e.g. g00,g02), write no npz")
    a = ap.parse_args()
    {"linear": phase_linear, "dl": phase_dl, "report": phase_report}[a.phase](a)


if __name__ == "__main__":
    main()
