#!/usr/bin/env python
"""Sign-ambiguity / per-mode diagnostic for the single-in-focus-PSF reconstructor.

A single in-focus intensity PSF is classically degenerate in the SIGN of the
even-radial-order Zernike modes (defocus, astigmatism, spherical, ...): phi and
its parity-conjugate give the same |FFT|^2 (Quesnel et al. 2022, Eq.1). The whole
vortex/phase-diversity lineage exists to lift this. This benchmark uses ONE
in-focus (coronagraphic dark-hole) PSF and never checks it. This script settles
it empirically for a trained model:

  * per-mode RMSE sigma_z[j] (Quesnel Eq.3 analog) in nm, grouped even-n vs odd-n
  * even-mode SIGN-AGREEMENT rate: fraction of samples with sign(pred)==sign(true)
    ~50% => degenerate (sign not recovered); ~100% => the coronagraphic reference
    field breaks the degeneracy (a real positive result)
  * total masked RMSE if even-mode signs are FORCE-CORRECTED: if this collapses
    the error, magnitudes were right but signs wrong (degeneracy present)

Runs a trained checkpoint over its own val fold at a few S.M. levels. Reads only;
writes results/sign_diagnostic_<exp>.json / .md under the repository.
"""
from __future__ import annotations
import sys as _sys
from pathlib import Path as _Path
_ROOT = _Path(__file__).resolve().parents[1]          # the repository root (README.md, "Layout")
_sys.path[:0] = [str(_ROOT / _d) for _d in ('linear', 'analysis', 'figures')] + [str(_ROOT)]   # code folders importable by name

import argparse
import json
import time
from itertools import product
from pathlib import Path

import numpy as np
import yaml

HERE = Path(__file__).resolve().parents[1]


def log(m): print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def run_dir_for(exp, fold):
    cands = sorted((HERE / "results" / "runs").glob(f"{exp}-f{fold:02d}-*"))
    cands = [c for c in cands if (c / "checkpoints" / "best.ckpt").is_file()]
    return cands[-1] if cands else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", default="e021")
    ap.add_argument("--levels", default="0,6,10")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--cap", type=int, default=0, help="cap val samples/fold (0=all)")
    args = ap.parse_args()

    import os
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    import torch
    from torch.utils.data import DataLoader
    from ulbench.datamodule import BenchDataModule
    from ulbench.evaluate import _load_model
    from ulbench.zernike import build_basis, noll_to_nm
    from ulbench.registry import load_plugins
    load_plugins()

    levels = [float(x) for x in args.levels.split(",")]
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    divisor = 2.0e-7

    # basis + per-mode metadata (physical-scale coeffs => sigma_z in meters)
    data_dir = None
    basis = None
    K = None
    nm = None
    rms_col = None
    even_mask = None

    # accumulators over samples, per level:
    #   sq_err[level] -> [K] sum of (chat-c)^2 ; sign_agree[level] -> [K] count ; n[level]
    from collections import defaultdict
    sq_err = defaultdict(lambda: None)
    sign_agree = defaultdict(lambda: None)
    n_seen = defaultdict(int)
    # total masked RMSE (nm) orig vs even-sign-fixed, per level: sums
    tot = defaultdict(lambda: [0.0, 0.0, 0])   # sum_rmse_orig, sum_rmse_signfix, count
    mask_e1 = None

    for fold in range(args.folds):
        rd = run_dir_for(args.exp, fold)
        if rd is None:
            log(f"fold {fold}: no checkpoint, skip")
            continue
        cfg = yaml.safe_load((rd / "resolved_config.yaml").read_text())
        cfg["fold"] = fold
        if args.cap:
            cfg["eval_max_samples"] = int(args.cap)
        if basis is None:
            data_dir = Path(cfg["data_dir"])
            mask_full = np.load(data_dir / cfg["mask_file"]).astype(bool)
            from scipy.ndimage import binary_erosion
            mask_e1 = binary_erosion(mask_full, iterations=1)
            basis = build_basis(mask_full, jmin=int(cfg["zernike_jmin"]),
                                jmax=int(cfg["zernike_jmax"]), erode_px=int(cfg["zernike_erode_px"]))
            K = basis.K
            js = list(range(int(cfg["zernike_jmin"]), int(cfg["zernike_jmax"]) + 1))
            nm = [noll_to_nm(j) for j in js]
            # per-mode pupil-RMS of the (un-normalized) basis column, meters->nm handled later
            Bf = basis.B_full                      # [n_pupil, K]
            rms_col = np.sqrt((Bf ** 2).mean(axis=0))   # [K]
            even_mask = np.array([n % 2 == 0 for (n, m) in nm])  # even radial order = sign-ambiguous

        model = _load_model(str(rd / "checkpoints" / "best.ckpt"), cfg).to(dev).eval()
        dm = BenchDataModule(cfg); dm.setup("test")
        ds = dm.test_dataset
        # restrict the sweep to the requested levels
        ds.levels = np.asarray(levels, dtype=np.float64)
        ds.stellar_mags = ds.levels
        ds.idxs = list(product(range(len(ds.levels)), range(ds.n_samples)))
        pbh, pah, pbw, paw = ds.pad
        loader = DataLoader(ds, batch_size=args.batch, shuffle=False, num_workers=4)

        with torch.no_grad():
            for x, y, idxflat in loader:
                out = model(x.to(dev))
                if isinstance(out, dict):
                    out = out["map"]
                pred = out.cpu().numpy()[:, 0]
                yb = y.numpy()[:, 0]
                if (pbh, pah, pbw, paw) != (0, 0, 0, 0):
                    pred = pred[:, pbh:pred.shape[1] - pah, pbw:pred.shape[2] - paw]
                    yb = yb[:, pbh:yb.shape[1] - pah, pbw:yb.shape[2] - paw]
                # physical (meters) maps for coeff fit
                pred_m = pred.astype(np.float64) * divisor
                true_m = yb.astype(np.float64) * divisor
                chat = basis.fit_coeffs(pred_m)     # [B,K]
                ctru = basis.fit_coeffs(true_m)     # [B,K]
                lv = np.array([ds.levels[ds.idxs[int(j)][0]] for j in idxflat])
                # even-sign-fixed prediction coeffs: for even modes, keep |chat| but take sign(ctru)
                chat_fix = chat.copy()
                em = even_mask
                chat_fix[:, em] = np.abs(chat[:, em]) * np.sign(ctru[:, em])
                fix_maps = basis.expand(chat_fix)   # [B,H,W] meters
                for b in range(len(lv)):
                    L = float(lv[b])
                    if sq_err[L] is None:
                        sq_err[L] = np.zeros(K); sign_agree[L] = np.zeros(K)
                    d = chat[b] - ctru[b]
                    sq_err[L] += d * d
                    sign_agree[L] += (np.sign(chat[b]) == np.sign(ctru[b])).astype(float)
                    n_seen[L] += 1
                    # masked RMSE (nm) orig vs signfix, e1 pupil
                    ro = np.sqrt(((pred_m[b] - true_m[b]) ** 2)[mask_e1].mean()) * 1e9
                    rf = np.sqrt(((fix_maps[b] - true_m[b]) ** 2)[mask_e1].mean()) * 1e9
                    tot[L][0] += ro; tot[L][1] += rf; tot[L][2] += 1
        log(f"fold {fold}: done ({rd.name}), levels={levels}")

    # ---- reduce ----
    js = list(range(int(cfg["zernike_jmin"]), int(cfg["zernike_jmax"]) + 1))
    out = {"exp": args.exp, "levels": levels, "n_per_level": {str(k): n_seen[k] for k in n_seen},
           "modes": [], "per_level": {}}
    for L in levels:
        n = n_seen[L]
        sz = np.sqrt(sq_err[L] / n)                     # per-mode coeff RMSE (normalized-ish)
        sz_nm = sz * rms_col * 1e9                       # physical per-mode WFE RMS contribution [nm]
        rate = sign_agree[L] / n
        even_rate = float(rate[even_mask].mean())
        odd_rate = float(rate[~even_mask].mean())
        out["per_level"][str(L)] = {
            "n": n,
            "even_sign_agree_mean": round(even_rate, 4),
            "odd_sign_agree_mean": round(odd_rate, 4),
            "rmse_e1_orig_nm": round(tot[L][0] / tot[L][2], 4),
            "rmse_e1_evensignfix_nm": round(tot[L][1] / tot[L][2], 4),
            "sigma_z_nm_even_sum_quad": round(float(np.sqrt((sz_nm[even_mask] ** 2).sum())), 4),
            "sigma_z_nm_odd_sum_quad": round(float(np.sqrt((sz_nm[~even_mask] ** 2).sum())), 4),
        }
    # per-mode table at the clean level (levels[0]) and faint (levels[-1])
    for i, j in enumerate(js):
        n_, m_ = nm[i]
        row = {"noll_j": j, "n": n_, "m": m_, "even_order": bool(even_mask[i])}
        for L in levels:
            nn = n_seen[L]
            row[f"sigma_z_nm@{L:g}"] = round(float(np.sqrt(sq_err[L][i] / nn) * rms_col[i] * 1e9), 4)
            row[f"sign_agree@{L:g}"] = round(float(sign_agree[L][i] / nn), 4)
        out["modes"].append(row)

    outp = HERE / "results" / f"sign_diagnostic_{args.exp}.json"
    outp.write_text(json.dumps(out, indent=2))

    # markdown summary
    md = [f"# Sign-ambiguity diagnostic — {args.exp}", ""]
    md.append("Single in-focus PSF => Zernike modes of even radial order carry a classical sign ambiguity.")
    md.append("even_order modes = the sign-ambiguous set (defocus/astig/spherical/...).\n")
    md.append("| S.M. | even-mode sign-agree | odd-mode sign-agree | RMSE e1 (orig) | RMSE e1 (even-sign-fixed) |")
    md.append("|---|---|---|---|---|")
    for L in levels:
        p = out["per_level"][str(L)]
        md.append(f"| {L:g} | {p['even_sign_agree_mean']:.3f} | {p['odd_sign_agree_mean']:.3f} | "
                  f"{p['rmse_e1_orig_nm']:.3f} | {p['rmse_e1_evensignfix_nm']:.3f} |")
    md.append("")
    md.append("Interpretation: even-mode sign-agree ~0.5 AND large drop under even-sign-fix => degeneracy present. "
              "sign-agree ~1.0 AND no drop => the coronagraphic reference field lifts the degeneracy (positive result).")
    (HERE / "results" / f"sign_diagnostic_{args.exp}.md").write_text("\n".join(md))

    log("=" * 72)
    for L in levels:
        p = out["per_level"][str(L)]
        log(f"S.M.{L:g}: even sign-agree={p['even_sign_agree_mean']:.3f} odd={p['odd_sign_agree_mean']:.3f} | "
            f"RMSE e1 orig={p['rmse_e1_orig_nm']:.3f} even-sign-fixed={p['rmse_e1_evensignfix_nm']:.3f} nm")
    log(f"wrote {outp}")


if __name__ == "__main__":
    main()
