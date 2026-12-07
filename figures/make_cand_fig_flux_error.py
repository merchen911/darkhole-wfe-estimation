#!/usr/bin/env python
"""Candidate figure: tolerance to a flux error (second configuration, independent set g05; fold 0 until 2026-12-01,
five-fold means since, with UL_LINEAR_V2=1).

Each flux-matched estimator is fitted (linear) or trained (network) at one magnitude m0 and applied to
frames at m0 + delta; the R-network has no flux to match. Panels: (a) m0 = 3, (b) m0 = 6.

Sources (every plotted value comes from one of these):
  results/kasi/flux_mismatch_g05.json        run_flux_mismatch.py (Supplementary Note 1 table):
      linear_fit_at_m0      -> F-linear  (PCA(500) -> ridge on sqrt(I), fitted at m0)
      e047/e048_trained_at_m0 -> F-network (trained at m0 = 3 / 6)
      e041_noise_range      -> R-network (trained on m ~ U(3, 10))
  frame-total-normalised linear (each frame divided by its own photon total, rescaled to N(m0)),
  delta in [-0.2, 0.2] only, produced by audit_norm_mismatch.py:
      --norm-json PATH   json written from a re-run of audit_norm_mismatch.py (preferred), or
      default            parsed from results/audit/norm_checks_20261022.md, section 2.
  When the json is given, it is cross-checked against the md and against flux_mismatch_g05.json.

Usage:  CUDA_VISIBLE_DEVICES="" python -B figures/make_cand_fig_flux_error.py [--norm-json PATH]
        -> results/cand_fig_flux_error.png, results/cand_fig_flux_error_numbers.md
"""
from __future__ import annotations
import sys as _sys
from pathlib import Path as _Path
_ROOT = _Path(__file__).resolve().parents[1]          # the repository root (README.md, "Layout")
_sys.path[:0] = [str(_ROOT / _d) for _d in ('linear', 'analysis', 'figures')] + [str(_ROOT)]   # code folders importable by name

import argparse
import json
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import figtext; figtext.install()  # Liberation Sans and sentence-case labels on every savefig (figtext.py)
from matplotlib.lines import Line2D  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parents[1]
R = HERE / "results"
sys.path.insert(0, str(HERE))
from photon_axis import photons  # noqa: E402
import figstyle as fs  # noqa: E402  (house style: print size, text sizes, palette)

TEAL, AMBER, GREY, INK = "#0f766e", "#b45309", "#94a3b8", "#334155"
PLUM = "#7c3aed"
fs.apply()
# series are offset horizontally so that equal values do not hide each other (finding V16); the
# offsets are display-only and stated in the caption; the numbers file lists the true delta values
DX = {"linear": -0.016, "norm": +0.016, "fm": -0.004, "rt": +0.006}

FM_JSON = R / "kasi" / "flux_mismatch_g05.json"
NORM_MD = R / "audit" / "norm_checks_20261022.md"
NETS = {3.0: "e047", 6.0: "e048"}
PUBLISHED_D0 = {3.0: (1.087, 0.827, 1.679), 6.0: (2.115, 1.773, 2.285)}   # linear, flux-matched, range-trained
# UL_LINEAR_V2=1: linear recipe v2 (kasi/flux_mismatch_g05_v2.json, audit/norm_mismatch_v2.json); the comparisons with
# the recipe-v1 values are skipped, the internal ones (U of the audit = flux_mismatch; N = U at delta 0) are kept.
import os  # noqa: E402
V2 = os.environ.get("UL_LINEAR_V2") == "1"
if V2:
    FM_JSON = R / "kasi" / "flux_mismatch_g05_v2_5fold.json"      # 2026-12-01: five-fold means (was fold 0, *_v2.json)
    PUBLISHED_D0 = {3.0: (0.848, 0.843, 1.645), 6.0: (1.978, 1.75, 2.239)}   # five-fold means at delta = 0 (Supplementary Table S6)


def load_mismatch():
    raw = json.loads(FM_JSON.read_text())
    out = {}
    for m0, rows in raw.items():
        m0 = float(m0)
        ds = sorted(float(d) for d in rows)
        g = lambda key: np.array([rows[k][key] for k in (f"{d:.1f}" if d != 0 else "0.0" for d in ds)])
        out[m0] = dict(delta=np.array(ds), m=g("m"), linear=g("linear_fit_at_m0"),
                       flux_matched=g(f"{NETS[m0]}_trained_at_m0"), range_trained=g("e041_noise_range"))
    return out


def parse_norm_md():
    """Section 2 table of norm_checks_20261022.md -> {m0: {"U": {d: v}, "N": {d: v}}}."""
    txt = NORM_MD.read_text()
    sec = txt.split("## 2.")[1].split("## 3.")[0]
    hdr = next(l for l in sec.splitlines() if l.startswith("| m₀"))
    ds = [float(c.replace("δ =", "").replace("−", "-").strip()) for c in hdr.strip("|").split("|")[2:]]
    out = {}
    for line in sec.splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) != 2 + len(ds) or not re.fullmatch(r"\d", cells[0]):
            continue
        kind = "N" if "ΣI" in cells[1] else "U"
        out.setdefault(float(cells[0]), {})[kind] = {d: float(v) for d, v in zip(ds, cells[2:])}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--norm-json", default=None, help="json from a re-run of audit_norm_mismatch.py")
    ap.add_argument("--out", default=str(R / "cand_fig_flux_error.png"))
    ap.add_argument("--numbers", default=str(R / "cand_fig_flux_error_numbers.md"))
    ap.add_argument("--frame-total-json", default=None,
                    help="optional json of an independent recomputation of the raw-frame-total variation")
    a = ap.parse_args()

    D = load_mismatch()
    norm_md = None if V2 else parse_norm_md()
    checks = []
    if V2 and not a.norm_json:
        a.norm_json = str(R / "audit" / "norm_mismatch_v2_5fold.json")      # five-fold means since 2026-12-01
    if a.norm_json and V2:
        rj = json.loads(Path(a.norm_json).read_text())
        norm = {float(m0): {k: {float(d): float(v) for d, v in r.items()} for k, r in kinds.items()}
                for m0, kinds in rj["rows"].items()}
        norm_src = f"recipe v2: {a.norm_json} (run_linear_v2_audits.py)"
    elif a.norm_json:
        rj = json.loads(Path(a.norm_json).read_text())
        norm = {float(m0): {k: {float(d): float(v) for d, v in r.items()} for k, r in kinds.items()}
                for m0, kinds in rj["rows"].items()}
        norm_src = f"re-run of audit_norm_mismatch.py ({a.norm_json}; log beside it)"
        for m0 in norm:
            for kind in ("U", "N"):
                for d, v in norm[m0][kind].items():
                    assert abs(v - norm_md[m0][kind][d]) < 5e-4, (m0, kind, d, v, norm_md[m0][kind][d])
        checks.append("re-run values equal results/audit/norm_checks_20261022.md section 2 at every entry (3 dp)")
    else:
        norm = norm_md
        norm_src = "results/audit/norm_checks_20261022.md, section 2 (parsed)"

    # ---- regression checks -------------------------------------------------------------------------
    for m0, (pl, pf, pr) in PUBLISHED_D0.items():
        d = D[m0]; i0 = int(np.where(d["delta"] == 0)[0][0])
        got = (round(d["linear"][i0], 3), round(d["flux_matched"][i0], 3), round(d["range_trained"][i0], 3))
        assert got == (pl, pf, pr), (m0, got)
        checks.append(f"m0 = {m0:g}, delta = 0 from flux_mismatch_g05.json: {got[0]:.3f} / {got[1]:.3f} / {got[2]:.3f} "
                      f"(published {pl:.3f} / {pf:.3f} / {pr:.3f}) -- equal")
        # unnormalised sqrt(I) linear refitted by the audit script must reproduce the published fit at every delta
        for dd, v in norm[m0]["U"].items():
            j = int(np.where(np.isclose(d["delta"], dd))[0][0])
            assert abs(v - round(d["linear"][j], 3)) < 5e-4, (m0, dd, v, d["linear"][j])
        checks.append(f"m0 = {m0:g}: audit refit of the unnormalised sqrt(I) linear reproduces flux_mismatch_g05.json "
                      f"at all {len(norm[m0]['U'])} deltas in [-0.2, 0.2] (3 dp)")
        diff = norm[m0]["N"][0.0] - norm[m0]["U"][0.0]
        assert abs(diff) <= 1.5e-3, (m0, diff)
        checks.append(f"m0 = {m0:g}: normalised delta = 0 {norm[m0]['N'][0.0]:.3f} vs unnormalised "
                      f"{norm[m0]['U'][0.0]:.3f} (difference {diff:+.3f} nm; equal within 0.0015 nm, the normalisation is not exactly the identity because the frame is divided by its "
                      f"realised, Poisson-noisy total and PCA/ridge are refitted on the normalised features)")

    # ---- figure ------------------------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(fs.FULL, 3.15), sharey=True)
    for ax, (letter, m0) in zip(axes, [("a", 3.0), ("b", 6.0)]):
        d = D[m0]
        nd = np.array(sorted(norm[m0]["N"])); nv = np.array([norm[m0]["N"][k] for k in nd])
        ax.axvline(0.0, color=GREY, lw=0.9, ls=":", zorder=1)
        ax.plot(d["delta"] + DX["linear"], d["linear"], "o-", color=AMBER, lw=1.4, ms=3.6, zorder=4)
        ax.plot(nd + DX["norm"], nv, "o--", color=AMBER, lw=1.2, ms=3.4, mfc="white", mew=1.0, zorder=5)
        ax.plot(d["delta"] + DX["fm"], d["flux_matched"], "s-", color=PLUM, lw=1.4, ms=3.4, zorder=4)
        ax.plot(d["delta"] + DX["rt"], d["range_trained"], "^-", color=TEAL, lw=1.4, ms=3.6, zorder=3)
        ax.set_xlim(-0.56, 0.56)
        ax.set_xticks([-0.5, -0.2, -0.1, 0, 0.1, 0.2, 0.5])
        ax.set_xticklabels(["−0.5", "−0.2", "", "0", "", "+0.2", "+0.5"])   # ±0.1 unlabelled: 8 pt labels would touch
        ax.set_xlabel(r"flux error $\delta$ [mag]: frames at $m = m_0 + \delta$")
        n0 = float(photons(m0)); e = int(np.floor(np.log10(n0)))
        fs.title(ax, letter, f"secondary dataset, fitted / trained at $m_0$ = {m0:g}\n"
                 f"({n0 / 10 ** e:.1f} × 10$^{{{e}}}$ photons per frame)", pad=27)
        sec = ax.secondary_xaxis("top", functions=(lambda x: 10 ** (-0.4 * np.asarray(x, float)),
                                                   lambda r: -2.5 * np.log10(np.maximum(np.asarray(r, float), 1e-9))))
        tk = [10 ** (-0.4 * x) for x in (-0.5, -0.2, 0.0, 0.2, 0.5)]
        sec.set_xticks(tk)
        sec.set_xticklabels([f"{(t - 1) * 100:+.0f}%".replace("-", "−") if abs(t - 1) > 1e-9 else "0" for t in tk])
        sec.set_xlabel("photons per frame relative to the fitting flux", fontsize=fs.FS, labelpad=3)
        sec.tick_params(labelsize=fs.FS_TICK)
        ax.grid(True, which="major", alpha=0.25)
    axes[0].set_ylabel(fs.RMSE_LABEL)
    axes[0].set_ylim(0, 6.0)
    for ax in axes:
        ax.text(0.02, 0.03, "← brighter", transform=ax.transAxes, fontsize=fs.FS_NOTE, color=INK, ha="left")
        ax.text(0.98, 0.03, "fainter →", transform=ax.transAxes, fontsize=fs.FS_NOTE, color=INK, ha="right")

    handles = [Line2D([], [], color=AMBER, marker="o", ls="-", lw=1.4, ms=3.6, label="F-linear (fitted at $m_0$)"),
               Line2D([], [], color=AMBER, marker="o", ls="--", lw=1.2, ms=3.4, mfc="white", mew=1.0,
                      label="F-linear, frame-total normalisation\n(valid in this simulation only)"),
               Line2D([], [], color=PLUM, marker="s", ls="-", lw=1.4, ms=3.4, label="F-network (trained at $m_0$)"),
               Line2D([], [], color=TEAL, marker="^", ls="-", lw=1.4, ms=3.6,
                      label="R-network (trained on $m$ ~ U(3, 10);\nno flux to match)")]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=2, frameon=False,
               handlelength=2.6, columnspacing=1.8)
    fig.subplots_adjust(left=0.08, right=0.99, bottom=0.17, top=0.76, wspace=0.08)
    out = Path(a.out)
    fig.savefig(out)
    print("wrote", out)

    # ---- numbers file ------------------------------------------------------------------------------
    L = ["# Numbers plotted in results/cand_fig_flux_error.png (candidate: tolerance to a flux error)", "",
         "Display offsets (2026-10-22, legibility only): each series is drawn shifted in delta by "
         + ", ".join(f"{k} {v:+.3f} mag" for k, v in DX.items())
         + " (linear, normalised linear, F-network, R-network). The tables below give the true delta.", "",
         f"Script: `make_cand_fig_flux_error.py`. Second configuration (train g00, five folds; five-fold means), independent test set g05 "
         f"(2,000 wavefronts), test noise drawn once per magnitude. Masked RMSE over the 1-px eroded pupil, nm.", "",
         "Sources:",
         f"- F-linear, F-network, R-network: `results/kasi/flux_mismatch_g05.json` "
         f"(run_flux_mismatch.py; Supplementary Note 1 table).",
         f"- frame-total-normalised linear: {norm_src}.", ""]
    for m0 in (3.0, 6.0):
        d = D[m0]; i0 = int(np.where(d["delta"] == 0)[0][0])
        L += [f"## m₀ = {m0:g}  (N(m₀) = {float(photons(m0)):.3g} photons per frame)", "",
              "| δ (mag) | m | N/N(m₀) | F-linear | linear, frame-total normalised | F-network "
              "| R-network | linear / range-trained | F-network / range-trained |",
              "|---|---|---|---|---|---|---|---|---|"]
        for j, dd in enumerate(d["delta"]):
            nv = norm[m0]["N"].get(round(float(dd), 1))
            L.append(f"| {dd:+.1f} | {d['m'][j]:g} | {10 ** (-0.4 * dd):.3f} | {d['linear'][j]:.3f} | "
                     f"{'—' if nv is None else f'{nv:.3f}'} | {d['flux_matched'][j]:.3f} | {d['range_trained'][j]:.3f} | "
                     f"{d['linear'][j] / d['range_trained'][j]:.3f} | {d['flux_matched'][j] / d['range_trained'][j]:.3f} |")
        L += ["", "Relative cost of the flux error (value at δ / value at δ = 0 − 1):", "",
              "| δ (mag) | F-linear | linear, frame-total normalised | F-network | R-network |",
              "|---|---|---|---|---|"]
        for j, dd in enumerate(d["delta"]):
            if dd == 0:
                continue
            nv = norm[m0]["N"].get(round(float(dd), 1))
            L.append(f"| {dd:+.1f} | {d['linear'][j] / d['linear'][i0] - 1:+.1%} | "
                     f"{'—' if nv is None else f'{nv / norm[m0]['N'][0.0] - 1:+.1%}'} | "
                     f"{d['flux_matched'][j] / d['flux_matched'][i0] - 1:+.1%} | "
                     f"{d['range_trained'][j] / d['range_trained'][i0] - 1:+.1%} |")
        L.append("")
    # raw-frame-total variation (caption caveat for the dashed curve): section 3 of the audit md, verbatim
    sec3 = NORM_MD.read_text().split("## 3.")[1]
    tab = [l for l in sec3.splitlines() if l.startswith("|")]
    L += ["## Raw-frame-total variation (why the dashed curve is valid in this simulation only)", "",
          "The noise model (`photon`) rescales every frame to the same expected total N(m), so dividing by the frame's own "
          "total is almost the identity here (the realised total differs from N(m) only by its Poisson scatter). In the raw "
          "frames the total depends on the wavefront even at fixed amplitude. Source: "
          "`results/audit/norm_checks_20261022.md`, section 3:", ""] + tab + [""]
    if a.frame_total_json:
        ft = json.loads(Path(a.frame_total_json).read_text())
        L += [f"Independent recomputation from the raw frames ({a.frame_total_json}):", "",
              "| set | frames | coefficient of variation | min / max over the mean | std of −2.5 log10(total/mean) [mag] |",
              "|---|---|---|---|---|"]
        for k, v in ft.items():
            L.append(f"| {k} (`{v['file']}`) | {v['n']} | {v['cv']:.2%} | {v['min_over_mean']:.2f} / "
                     f"{v['max_over_mean']:.2f} | {v['std_mag']:.3f} |")
        L.append("")
        for k, ref in (("benchmark", 0.077), ("g00", 0.067), ("g02", 0.261)):
            assert round(ft[k]["cv"], 3) == ref, (k, ft[k]["cv"])
        checks.append("raw-frame-total coefficient of variation recomputed from raw_cam.npy: benchmark "
                      f"{ft['benchmark']['cv']:.2%}, g00 {ft['g00']['cv']:.2%}, g02 {ft['g02']['cv']:.2%} "
                      "(audit md: 7.7%, 6.7%, 26.1%) -- equal")
    L += ["## Regression checks", ""] + [f"- {c}" for c in checks] + [""]
    Path(a.numbers).write_text("\n".join(L))
    print("wrote", a.numbers)
    print("\n".join(L))


if __name__ == "__main__":
    main()
