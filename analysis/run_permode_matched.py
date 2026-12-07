#!/usr/bin/env python
"""Per-mode linear-vs-network comparison under the MATCHED protocol.

`run_permode_decomposition.py` produced a per-mode table whose linear column is the **mixed-fit**
baseline. That protocol was retracted: at faint flux it is 17% worse than the flux-matched fit
(14.700 vs 12.527 nm at m = 10) and on noiseless frames it is seven times worse. Any per-mode
"deep-learning premium" computed from it is therefore not comparable to anything else in the
manuscript, which is why the Results currently quote network variance-explained only.

This recomputes the linear side flux-matched on √I features — the protocol that produces the
crossover — so the question the study is actually about can be answered:

    at low flux, WHERE in spatial frequency does the linear/network difference live?

The network side is not recomputed: `results/sign_diagnostic_e021.json` already holds per-mode
sigma_z at m = 0, 6 and 10 over all 10,000 samples, in the same convention.

Also reports the three Noll indices the generator left empty. Measured on the data, j = 34, 35, 36
carry ~5e-9 nm, i.e. the wavefronts were built from 30 modes (j = 4-33), not 33. Those three are
excluded from the group aggregates and reported separately, because an estimator scores them
perfectly for free and they would otherwise flatter every mode-averaged number.

    python analysis/run_permode_matched.py --levels 0,6,10 --folds 5
"""
from __future__ import annotations
import sys as _sys
from pathlib import Path as _Path
_ROOT = _Path(__file__).resolve().parents[1]          # the repository root (README.md, "Layout")
_sys.path[:0] = [str(_ROOT / _d) for _d in ('linear', 'analysis', 'figures')] + [str(_ROOT)]   # code folders importable by name

import argparse
import json
import time
from pathlib import Path

import numpy as np
import yaml

HERE = Path(__file__).resolve().parents[1]

from run_baselines import (
    log, fold_split, add_photon_noise_batch, build_pca, ridge_fit,
)
from run_linear_matched_fit import make_features

DEAD_TOL = 1e-6      # nm; a mode below this in true signal is treated as unpopulated


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--levels", default="0,6,10")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--pca-k", type=int, default=500)
    ap.add_argument("--pca-fit", type=int, default=3000)
    ap.add_argument("--chunk", type=int, default=1000)
    ap.add_argument("--features", default="sqrt")
    ap.add_argument("--dl-json", default=str(HERE / "results" / "sign_diagnostic_e021.json"))
    ap.add_argument("--out", default=str(HERE / "results" / "permode_matched"))
    ap.add_argument("--v2", action="store_true",
                    help="linear recipe v2: the shared fits of linear_cache.py, scored on the shared validation noise "
                         "draw (seed 20261019 + 10 m); --pca-k/--pca-fit unused")
    ap.add_argument("--data-dir", default=None,
                    help="dataset dir with raw_cam/raw_mir/mask .npy (default: base.yaml data_dir)")
    a = ap.parse_args()

    from ulbench.zernike import build_basis, noll_to_nm

    cfg = yaml.safe_load((HERE / "base.yaml").read_text())
    divisor = float(cfg["val_metric_divisor"]); seed = int(cfg.get("seed", 42))
    dd = Path(a.data_dir or cfg["data_dir"])
    zmf = float(cfg.get("zero_mag_flux", 3.9e10)); exps = float(cfg.get("exposure_time", 1e-3))
    feats = make_features(a.features)
    levels = [float(x) for x in a.levels.split(",")]

    cam = np.load(dd / cfg["cam_file"], mmap_mode="r")
    mir = np.load(dd / cfg["mir_file"], mmap_mode="r")
    n = cam.shape[0]
    mask_full = np.load(dd / cfg["mask_file"]).astype(bool)
    basis = build_basis(mask_full, jmin=int(cfg["zernike_jmin"]),
                        jmax=int(cfg["zernike_jmax"]), erode_px=int(cfg["zernike_erode_px"]))
    K = basis.K
    js = list(range(int(cfg["zernike_jmin"]), int(cfg["zernike_jmax"]) + 1))
    rms_col = np.sqrt((basis.B_full ** 2).mean(axis=0))
    scale = rms_col * divisor * 1e9                     # normalised coeff -> nm of WFE RMS

    log(f"per-mode MATCHED linear: levels={levels} folds={a.folds} k={a.pca_k} "
        f"features={a.features}")

    sq = {L: np.zeros(K) for L in levels}
    agree = {L: np.zeros(K) for L in levels}            # per-mode sign agreement counts (matched fit)
    # bias controls, same definitions as run_sign_diagnostic_linear.py: true/pred positive counts and
    # agreement split by the true sign -> balanced accuracy, independence and majority baselines
    posT = {L: np.zeros(K) for L in levels}; posP = {L: np.zeros(K) for L in levels}
    agP = {L: np.zeros(K) for L in levels}; agN = {L: np.zeros(K) for L in levels}
    seen = {L: 0 for L in levels}
    sig_sq = np.zeros(K); sig_n = 0

    for fold in range(a.folds):
        t0 = time.time()
        tr, va = fold_split(n, 5, seed, fold)
        tr = np.sort(tr); va = np.sort(va)
        cam_tr = np.asarray(cam[tr], dtype=np.float32)
        cam_va = np.asarray(cam[va], dtype=np.float32)
        C_tr = np.concatenate([
            basis.fit_coeffs(np.asarray(mir[tr[s:s + 2000]], np.float64) / divisor)
            for s in range(0, len(tr), 2000)], axis=0)
        C_va = basis.fit_coeffs(np.asarray(mir[va], np.float64) / divisor)
        sig_sq += (C_va ** 2).sum(axis=0); sig_n += len(C_va)

        for L in levels:
            if a.v2:
                import linear_cache as lc
                tag = "primary" if a.data_dir is None else Path(a.data_dir).name
                fit = lc.load(tag, fold, "F", a.features, L) or lc.fit(lc.FoldData(tag, fold), "F", a.features, L)
                noisy_all = add_photon_noise_batch(cam_va, L, np.random.default_rng(lc.VAL_SEED + int(round(L * 10))),
                                                   zmf, exps)
                chat = lc.coeffs(fit, noisy_all, a.features); cv = C_va
                sq[L] += ((chat - cv) ** 2).sum(axis=0)
                ok = np.sign(chat) == np.sign(cv); tp = cv > 0
                agree[L] += ok.sum(axis=0)
                posT[L] += tp.sum(axis=0); posP[L] += (chat > 0).sum(axis=0)
                agP[L] += (ok & tp).sum(axis=0); agN[L] += (ok & ~tp).sum(axis=0)
                seen[L] += len(cam_va)
                log(f"  fold {fold} m={L:g}: linear v2 k={fit['k']}, alpha={fit['alpha']:g} ({time.time()-t0:.0f}s cumulative)")
                continue
            rng = np.random.default_rng(seed * 7919 + fold)      # same stream as the crossover fit
            sub = rng.permutation(len(cam_tr))[:a.pca_fit]
            noisy = add_photon_noise_batch(cam_tr[sub], L, rng, zmf, exps)
            mean_feat, V = build_pca(feats(noisy).astype(np.float64),
                                     min(a.pca_k, len(sub) - 1))
            mean_feat = mean_feat.astype(np.float32); V = V.astype(np.float32)
            del noisy
            Z = np.empty((len(cam_tr), V.shape[1]))
            for s in range(0, len(cam_tr), a.chunk):
                e = min(s + a.chunk, len(cam_tr))
                Z[s:e] = (feats(add_photon_noise_batch(cam_tr[s:e], L, rng, zmf, exps))
                          - mean_feat) @ V
            zmean, zstd, cmean, Wr, alpha, _ = ridge_fit(Z, C_tr, rng, np.logspace(-3, 5, 17))
            del Z
            for s in range(0, len(cam_va), a.chunk):
                e = min(s + a.chunk, len(cam_va))
                proj = (feats(add_photon_noise_batch(cam_va[s:e], L, rng, zmf, exps))
                        - mean_feat) @ V
                chat = ((proj - zmean) / zstd) @ Wr + cmean
                sq[L] += ((chat - C_va[s:e]) ** 2).sum(axis=0)
                ok = np.sign(chat) == np.sign(C_va[s:e]); tp = C_va[s:e] > 0
                agree[L] += ok.sum(axis=0)
                posT[L] += tp.sum(axis=0); posP[L] += (chat > 0).sum(axis=0)
                agP[L] += (ok & tp).sum(axis=0); agN[L] += (ok & ~tp).sum(axis=0)
            seen[L] += len(cam_va)
            log(f"  fold {fold} m={L:g}: alpha={alpha:.3g} ({time.time()-t0:.0f}s cumulative)")
        del cam_tr, cam_va

    signal = np.sqrt(sig_sq / sig_n) * scale                      # [K] per-mode signal, nm
    lin = {L: np.sqrt(sq[L] / seen[L]) * scale for L in levels}
    lin_sign = {L: agree[L] / seen[L] for L in levels}
    ctrl = {}
    for L in levels:
        n_, pT, pP = seen[L], posT[L], posP[L]
        ctrl[L] = {"balanced": 0.5 * (agP[L] / np.maximum(pT, 1) + agN[L] / np.maximum(n_ - pT, 1)),
                   "indep": (pP * pT + (n_ - pP) * (n_ - pT)) / (n_ * n_),
                   "majority": np.maximum(pT, n_ - pT) / n_, "posfrac": pT / n_}

    dl, dl_sign = {}, {}
    dj = json.load(open(a.dl_json)) if Path(a.dl_json).is_file() else {"modes": [{}], "exp": "none"}
    for L in levels:
        key = f"sigma_z_nm@{L:g}"
        if key in dj["modes"][0]:
            dl[L] = np.array([r[key] for r in dj["modes"]])
            dl_sign[L] = np.array([r[f"sign_agree@{L:g}"] for r in dj["modes"]])
        else:
            log(f"  no DL per-mode at m={L:g}; linear only")

    live = signal > DEAD_TOL
    dead_j = [js[i] for i in range(K) if not live[i]]
    low = np.array([4 <= j <= 11 for j in js]) & live
    mid = np.array([j >= 12 for j in js]) & live
    even = np.array([noll_to_nm(j)[0] % 2 == 0 for j in js]) & live    # even radial order (sign-ambiguous)
    odd = np.array([noll_to_nm(j)[0] % 2 == 1 for j in js]) & live
    q = lambda v, m: float(np.sqrt((v[m] ** 2).sum()))
    ve = lambda e, s: 1 - (e / s) ** 2

    out = {"levels": levels, "dead_modes": dead_j, "n_live": int(live.sum()),
           "config": vars(a), "groups": {}, "per_mode": []}
    for L in levels:
        g = {}
        for nm_, m in [("low (Z4-Z11)", low), ("mid (j>=12, live)", mid),
                       ("even radial order (live)", even), ("odd radial order (live)", odd),
                       ("all live", live)]:
            s = q(signal, m); e = q(lin[L], m)
            row = {"n_modes": int(m.sum()), "signal_nm": round(s, 4),
                   "linear_nm": round(e, 4), "linear_ve": round(ve(e, s), 4)}
            if L in dl:
                d = q(dl[L], m)
                row |= {"dl_nm": round(d, 4), "dl_ve": round(ve(d, s), 4),
                        "premium": round(e / d, 4)}
            row["linear_sign_agree"] = round(float(lin_sign[L][m].mean()), 4)
            for c in ("balanced", "indep", "majority", "posfrac"):
                row[f"linear_sign_{c}"] = round(float(ctrl[L][c][m].mean()), 4)
            if L in dl_sign:
                row["dl_sign_agree"] = round(float(dl_sign[L][m].mean()), 4)
            g[nm_] = row
        out["groups"][str(L)] = g
    for i, j in enumerate(js):
        r = {"noll_j": j, "nm_": list(noll_to_nm(j)), "live": bool(live[i]),
             "signal_nm": round(float(signal[i]), 5)}
        for L in levels:
            r[f"linear_nm@{L:g}"] = round(float(lin[L][i]), 5)
            r[f"linear_sign@{L:g}"] = round(float(lin_sign[L][i]), 4)
            if L in dl:
                r[f"dl_nm@{L:g}"] = round(float(dl[L][i]), 5)
                r[f"premium@{L:g}"] = round(float(lin[L][i] / max(dl[L][i], 1e-12)), 4)
        out["per_mode"].append(r)

    p = Path(a.out)
    json.dump(out, open(p.with_suffix(".json"), "w"), indent=2)

    md = ["# Per-mode decomposition under the MATCHED protocol",
          "",
          "Linear = flux-matched PCA(%d)->ridge on `%s`, alpha re-tuned per (fold, magnitude) — the"
          % (a.pca_k, a.features),
          "protocol that produces the crossover. Network = `%s`, per-mode sigma_z reused from" % dj["exp"],
          "`%s` (same convention, all 10,000 samples)." % Path(a.dl_json).name,
          "",
          "sigma_z = per-mode WFE-RMS contribution [nm]; group values are quadrature sums;",
          "VE = 1 - (error/signal)^2 within the group.",
          ""]
    if dead_j:
        md += [f"⚠️ **Noll j = {', '.join(map(str, dead_j))} carry no signal** "
               f"(< {DEAD_TOL:g} nm): the generator populated {int(live.sum())} modes, not {K}. "
               "They are excluded from every aggregate below — an estimator scores them perfectly "
               "for free and they would flatter any mode-averaged number.", ""]
    for L in levels:
        md += [f"## m = {L:g}", "",
               "| group | modes | signal [nm] | linear [nm] | linear VE | network [nm] | network VE | premium |",
               "|---|---|---|---|---|---|---|---|"]
        for nm_, r in out["groups"][str(L)].items():
            if "dl_nm" in r:
                md.append(f"| {nm_} | {r['n_modes']} | {r['signal_nm']:.3f} | {r['linear_nm']:.3f} "
                          f"| {r['linear_ve']:.1%} | {r['dl_nm']:.3f} | {r['dl_ve']:.1%} "
                          f"| **{r['premium']:.2f}x** |")
            else:
                md.append(f"| {nm_} | {r['n_modes']} | {r['signal_nm']:.3f} | {r['linear_nm']:.3f} "
                          f"| {r['linear_ve']:.1%} | — | — | — |")
        md.append("")
    md += ["## Sign agreement by radial-order parity (live modes; linear = this matched fit)", "",
           "| m | even, linear | even, network | odd, linear | odd, network |", "|---|---|---|---|---|"]
    for L in levels:
        ge, go = out["groups"][str(L)]["even radial order (live)"], out["groups"][str(L)]["odd radial order (live)"]
        md.append(f"| {L:g} | {ge['linear_sign_agree']:.3f} | {ge.get('dl_sign_agree', float('nan')):.3f} "
                  f"| {go['linear_sign_agree']:.3f} | {go.get('dl_sign_agree', float('nan')):.3f} |")
    md += ["", "## How to read",
           "",
           "The question this table exists to answer is **where in spatial frequency the",
           "linear/network difference lives at low flux**. Compare the premium column across the",
           "low and mid groups at each magnitude: a premium that is flat in spatial frequency says",
           "the difference is a global sensitivity effect; one that grows with Noll index says the",
           "network is recovering structure the linear estimator loses first at high spatial",
           "frequency.", "",
           "Both estimators are scored against the same per-group signal, so a low-amplitude mode",
           "cannot look well recovered merely by being small.", ""]
    p.with_suffix(".md").write_text("\n".join(md))

    log("=" * 76)
    for L in levels:
        g = out["groups"][str(L)]
        s = " | ".join(f"{k}: lin {v['linear_nm']:.2f}"
                       + (f" dl {v['dl_nm']:.2f} prem {v['premium']:.2f}x" if "dl_nm" in v else "")
                       for k, v in g.items())
        log(f"m={L:g}  {s}")
    log(f"dead modes: {dead_j}")
    log(f"wrote {p.with_suffix('.md')}")


if __name__ == "__main__":
    main()
