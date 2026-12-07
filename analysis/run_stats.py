#!/usr/bin/env python
"""Statistical-honesty pass over the 5-fold leaderboard.

All conditions share the SAME seed=42 5-fold split, so fold k has the identical
val set across conditions => comparisons are PAIRED. This script:
  * collects per-fold sweep-e1 / clean-e1 / faint(full) / sweep(full) for every
    condition with all 5 folds done
  * for each condition vs the anchor e021, runs a PAIRED t-test on sweep-e1 and
    reports the mean diff, its 95% CI, p, and Cohen's dz
  * flags TIES: |diff| whose 95% CI includes 0 (or p>0.05) are "no significant
    difference", not an ordering
  * contextualizes effect sizes against the ~1.6 nm noiseless capacity floor and
    notes the absence of multiple-comparison control + that the 5 folds come from
    one 10k cube (so CV std understates true uncertainty)

Reads results/leaderboard.csv; writes results/stats_pass.md / .json under the repository.
"""
from __future__ import annotations
import sys as _sys
from pathlib import Path as _Path
_ROOT = _Path(__file__).resolve().parents[1]          # the repository root (README.md, "Layout")
_sys.path[:0] = [str(_ROOT / _d) for _d in ('linear', 'analysis', 'figures')] + [str(_ROOT)]   # code folders importable by name
import csv, json
from collections import defaultdict
from pathlib import Path
import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parents[1]
NM = 1e9

METRICS = {
    "sweep_e1": "sweep_rmse_scaled_e1",
    "clean_e1": "clean_rmse_scaled_e1",
    "sweep_full": "sweep_rmse_scaled",
    "faint_full": "rmse_scaled_max",
}
LABEL = {
    "e021": "pixel unet++ (anchor)", "e017": "coeff-33", "e019": "joint",
    "e022": "pixel mit_b0", "e031": "modal-constraint λ=1", "e030": "modal-constraint λ=25",
    "e040": "modal-constraint λ=5", "e016": "Huber loss", "e015": "Charbonnier loss",
    "e032": "SegFormer decoder", "e033": "DPT decoder", "e039": "EffNetV2-M",
    "e036": "EffNet-B3", "e037": "ResNet-34", "e038": "ResNet-50",
    "e014": "pixel unet++ (P0, unmasked)",
}


# The 17 network variants of Supplementary Table S2, each compared with the anchor e021 (Bonferroni over these 17).
# Fixed here because results/leaderboard.csv also holds later five-fold conditions (flux-matched networks, the second
# dataset) that are not variants of the anchor; without this list they would enter the comparison (2026-12-07).
VARIANTS = ("e017", "e040", "e022", "e031", "e039", "e016", "e019", "e014", "e030", "e032", "e008", "e005", "e015",
            "e036", "e037", "e038", "e018")


def load():
    rows = list(csv.DictReader(open(HERE / "results" / "leaderboard.csv")))
    per = defaultdict(lambda: defaultdict(dict))   # exp -> metric -> {fold: nm}
    nfolds = defaultdict(set)
    for r in rows:
        if r.get("status") != "done":
            continue
        exp = r["exp_id"]; fold = r.get("fold")
        if fold in ("", None):
            continue
        fold = int(fold)
        nfolds[exp].add(fold)
        for key, col in METRICS.items():
            v = r.get(col)
            try:
                per[exp][key][fold] = float(v) * NM
            except (TypeError, ValueError):
                pass
    return per, {e: sorted(f) for e, f in nfolds.items()}


def paired(a: dict, b: dict):
    """paired diff a-b over common folds. returns (mean, ci_lo, ci_hi, p, dz, n, folds)."""
    folds = sorted(set(a) & set(b))
    if len(folds) < 2:
        return None
    da = np.array([a[f] for f in folds]); db = np.array([b[f] for f in folds])
    diff = da - db
    n = len(diff); m = diff.mean(); sd = diff.std(ddof=1)
    se = sd / np.sqrt(n) if sd > 0 else 0.0
    tcrit = stats.t.ppf(0.975, n - 1)
    if sd > 0:
        t = m / se; p = float(2 * stats.t.sf(abs(t), n - 1))
    else:
        p = 0.0 if m != 0 else 1.0
    dz = m / sd if sd > 0 else float("inf") if m != 0 else 0.0
    return dict(mean=m, ci_lo=m - tcrit * se, ci_hi=m + tcrit * se, p=p, dz=dz, n=n, folds=folds)


def main():
    per, nfolds = load()
    full5 = [e for e in per if len(nfolds[e]) == 5]
    anchor = "e021"

    out = {"anchor": anchor, "metrics": {}, "conditions_5fold": full5, "vs_anchor_sweep_e1": []}
    # per-condition mean+-std
    for e in sorted(full5):
        out["metrics"][e] = {}
        for key in METRICS:
            vals = np.array(list(per[e][key].values()))
            if len(vals):
                out["metrics"][e][key] = [round(float(vals.mean()), 4), round(float(vals.std(ddof=1)), 4)]

    # paired vs anchor on sweep_e1
    comps = []
    for e in sorted(full5):
        if e == anchor or e not in VARIANTS:
            continue
        r = paired(per[e]["sweep_e1"], per[anchor]["sweep_e1"])
        if r is None:
            continue
        tie = (r["ci_lo"] <= 0 <= r["ci_hi"])
        comps.append(dict(exp=e, label=LABEL.get(e, e), mean_diff=round(r["mean"], 4),
                          ci=[round(r["ci_lo"], 4), round(r["ci_hi"], 4)], p=round(r["p"], 4),
                          dz=round(r["dz"], 3), n=r["n"], tie=bool(tie)))
    comps.sort(key=lambda c: c["mean_diff"])
    out["vs_anchor_sweep_e1"] = comps

    # Bonferroni over these comparisons
    k = len(comps)
    alpha_bonf = 0.05 / k if k else 0.05
    for c in comps:
        c["sig_bonferroni"] = bool(c["p"] < alpha_bonf) and not c["tie"]
    out["bonferroni_alpha"] = round(alpha_bonf, 5)
    out["n_comparisons"] = k

    # best & floor
    means = {e: out["metrics"][e]["sweep_e1"][0] for e in full5 if "sweep_e1" in out["metrics"][e]}
    best = min(means, key=means.get)
    clean_best = min((out["metrics"][e]["clean_e1"][0] for e in full5 if "clean_e1" in out["metrics"][e]))
    out["best_sweep_e1"] = {"exp": best, "value": means[best]}
    out["capacity_floor_clean_e1"] = round(clean_best, 4)

    (HERE / "results" / "stats_pass.json").write_text(json.dumps(out, indent=2))

    # markdown
    md = ["# Statistical-honesty pass (paired, 5-fold, seed 42)", ""]
    md.append(f"All conditions share the same 5-fold split => **paired** comparisons. "
              f"n=5 folds (paired t, 4 dof). Anchor = **{anchor}** ({LABEL[anchor]}).\n")
    md.append("## Per-condition (nm, mean±std over 5 folds)")
    md.append("| exp | label | sweep e1 | clean e1 | sweep full | faint full |")
    md.append("|---|---|---|---|---|---|")
    for e in sorted(full5, key=lambda e: out["metrics"][e].get("sweep_e1", [9])[0]):
        m = out["metrics"][e]
        def f(k): return f"{m[k][0]:.3f}±{m[k][1]:.3f}" if k in m else "—"
        md.append(f"| {e} | {LABEL.get(e,e)} | {f('sweep_e1')} | {f('clean_e1')} | {f('sweep_full')} | {f('faint_full')} |")
    md.append("")
    md.append(f"## Paired vs anchor {anchor} on sweep-e1 (nm)")
    md.append(f"Bonferroni α = 0.05/{k} = {alpha_bonf:.4f} for {k} comparisons. "
              "diff<0 = better than anchor.\n")
    md.append("| exp | label | Δ sweep-e1 | 95% CI | p | Cohen dz | verdict |")
    md.append("|---|---|---|---|---|---|---|")
    for c in comps:
        if c["tie"]:
            verdict = "**TIE** (CI incl. 0)"
        elif c["sig_bonferroni"]:
            verdict = "sig (Bonferroni)"
        else:
            verdict = "sig @0.05 only"
        md.append(f"| {c['exp']} | {c['label']} | {c['mean_diff']:+.3f} | "
                  f"[{c['ci'][0]:+.3f}, {c['ci'][1]:+.3f}] | {c['p']:.3f} | {c['dz']:+.2f} | {verdict} |")
    md.append("")
    md.append("## Calibration notes")
    md.append(f"- Best sweep-e1 = **{best}** at {means[best]:.3f} nm; anchor {anchor} = {means[anchor]:.3f} nm.")
    md.append(f"- Noiseless capacity floor (best clean-e1) ≈ **{clean_best:.2f} nm** — even a perfect-signal model "
              "floors here, so sweep-e1 differences of ~0.1 nm sit at/below the floor's own scale.")
    md.append("- Signal RMS ≈ 20 nm, so a 0.1 nm gap between top models is ~0.5% of signal — statistically fragile "
              "and physically negligible for any WFS/coronagraph purpose.")
    md.append(f"- No multiple-comparison control was applied in the original write-up ({k} conditions compared); "
              "at least one 'winner' is expected by chance. Bonferroni column above corrects for this.")
    md.append("- The 5 folds are drawn from ONE 10k cube (not 5 independent experiments), so the CV std "
              "**understates** true uncertainty; treat all 'wins' inside ±0.1 nm as ties.")
    (HERE / "results" / "stats_pass.md").write_text("\n".join(md))

    print("=== paired vs anchor e021 on sweep-e1 (nm) ===")
    for c in comps:
        v = "TIE" if c["tie"] else ("sig-bonf" if c["sig_bonferroni"] else "sig@.05")
        print(f"  {c['exp']:5s} {c['label']:26s} Δ={c['mean_diff']:+.3f} CI[{c['ci'][0]:+.3f},{c['ci'][1]:+.3f}] p={c['p']:.3f} -> {v}")
    print(f"best sweep-e1: {best} {means[best]:.3f} nm | capacity floor clean-e1 ~{clean_best:.2f} nm")
    print(f"wrote results/stats_pass.md")


if __name__ == "__main__":
    main()
