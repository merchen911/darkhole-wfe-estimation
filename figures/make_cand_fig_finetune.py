#!/usr/bin/env python
"""Candidate figure: fine-tuning the range-trained network at one flux vs training a
flux-matched network from scratch (benchmark dataset, fold 0).

Panels (a) m = 3 and (b) m = 6: validation map RMSE (eroded pupil, nm) against the number of
training epochs at that flux.

Data (all read here, nothing hard-coded):
  * scratch flux-matched networks  results/runs/e044-f00-*/metrics/run/metrics.csv  (m = 3)
                                   results/runs/e045-f00-*/metrics/run/metrics.csv  (m = 6)
  * fine-tunes of the range-trained network (fold 0 best checkpoint)
        results/finetune/e021-f00_ft_m{3,6}_<schedule>/metrics/run/metrics.csv
    In these files the FIRST val_loss row is the pre-fit validation of the unmodified
    range-trained network (`run_finetune_flux.py` calls trainer.validate before fit); it is
    plotted at epoch 0.
  * RMSE (nm) = sqrt(val_loss) * val_metric_divisor * 1e9 (= 200 nm; read from each run's
    resolved_config.yaml).
  * learning-rate halvings: from the lr-AdamW rows (logged at the first step of every epoch).
    A new lr first seen at step s was set by the plateau scheduler after the validation at
    epoch s / steps_per_epoch, so the tick is drawn on that validation point.

A run whose summary.json does not exist yet is still training: it is drawn as is and marked
"in progress". Re-run this script to refresh.

Outputs: results/cand_fig_finetune.png, results/cand_fig_finetune_numbers.md

Usage:  CUDA_VISIBLE_DEVICES="" python -B figures/make_cand_fig_finetune.py
"""
from __future__ import annotations
import sys as _sys
from pathlib import Path as _Path
_ROOT = _Path(__file__).resolve().parents[1]          # the repository root (README.md, "Layout")
_sys.path[:0] = [str(_ROOT / _d) for _d in ('linear', 'analysis', 'figures')] + [str(_ROOT)]   # code folders importable by name

import csv
import glob
import json
import math
import sys
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import figtext; figtext.install()  # Liberation Sans and sentence-case labels on every savefig (figtext.py)
import numpy as np  # noqa: E402
import yaml  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import FixedLocator, NullLocator  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"
sys.path.insert(0, str(ROOT))
from photon_axis import photons  # noqa: E402
import figstyle as fs  # noqa: E402

OUT_PNG = R / "cand_fig_finetune.png"
OUT_MD = R / "cand_fig_finetune_numbers.md"

# ---- palette (make_figure_notebooks.py) ----
TEAL, AMBER, GREY, INK = "#0f766e", "#b45309", "#94a3b8", "#334155"
PLUM = "#7c3aed"
fs.apply()

MAGS = (3, 6)
# fine-tune schedules, light -> dark teal by aggressiveness of the budget
FT = [
    # (tag suffix, label, colour, linestyle, marker)
    ("ep10_lr2e-05", r"Learning rate $2\times10^{-5}$, 10 epochs", "#5eb8ac", (0, (1, 1.4)), "o"),
    ("ep10_lr0.0001", r"Learning rate $10^{-4}$, 10 epochs", "#2c9a8c", (0, (4, 1.6)), "s"),
    ("ep200_lr0.0001_es10", r"Learning rate $10^{-4}$, early stopping", TEAL, "-", "D"),
    ("ep200_lr0.0003_es10_pp3", r"Learning rate $3\times10^{-4}$, early stopping",
     "#0b3f3a", "-", "^"),
]
SCRATCH = {3: "e044", 6: "e045"}
SCRATCH_LABEL = "F-network, trained from scratch"


def read_curve(run_dir: Path, has_prefit: bool) -> dict:
    """Validation RMSE by epoch, plus lr halvings, from a Lightning CSVLogger metrics.csv."""
    cfg = yaml.safe_load((run_dir / "resolved_config.yaml").read_text())
    div_nm = float(cfg.get("val_metric_divisor", 2e-7)) * 1e9
    rows = list(csv.DictReader(open(run_dir / "metrics" / "run" / "metrics.csv")))
    val, lr = [], []
    for r in rows:
        try:
            if r.get("val_loss"):
                val.append((int(float(r["epoch"])), int(float(r["step"])), float(r["val_loss"])))
            if r.get("lr-AdamW"):
                lr.append((int(float(r["step"])), float(r["lr-AdamW"])))
        except (TypeError, ValueError):   # a half-written last line of a run still training
            continue
    prefit = None
    if has_prefit:
        e0, s0, v0 = val[0]
        assert s0 == 0 and e0 == 0, f"{run_dir}: first val row is not a pre-fit row ({val[0]})"
        prefit = math.sqrt(v0) * div_nm
        val = val[1:]
    ep = np.array([e + 1 for e, _, _ in val])          # epoch index 0 -> after 1 epoch
    assert np.array_equal(ep, np.arange(1, len(ep) + 1)), f"{run_dir}: epochs not consecutive"
    spe = {(s + 1) // (e + 1) for e, s, _ in val}
    assert len(spe) == 1 and all((s + 1) % (e + 1) == 0 for e, s, _ in val), f"{run_dir}: steps/epoch {spe}"
    spe = spe.pop()
    rmse = np.array([math.sqrt(v) * div_nm for _, _, v in val])
    lr.sort()
    halv = []
    for (s_prev, l_prev), (s, l) in zip(lr, lr[1:]):
        if l < l_prev:
            assert s % spe == 0, f"{run_dir}: lr change at step {s} not on an epoch boundary"
            x = s // spe
            halv.append(dict(epoch=x, lr_from=l_prev, lr_to=l, ratio=l / l_prev,
                             rmse=float(rmse[x - 1]) if 1 <= x <= len(rmse) else float("nan")))
    summ = run_dir / "summary.json"
    return dict(dir=run_dir, prefit=prefit, epoch=ep, rmse=rmse, lr0=lr[0][1] if lr else None,
                halvings=halv, steps_per_epoch=spe, in_progress=not summ.exists(),
                summary=json.loads(summ.read_text()) if summ.exists() else None,
                cfg=cfg, div_nm=div_nm, mtime=(run_dir / "metrics" / "run" / "metrics.csv").stat().st_mtime)


def one(pattern: str) -> Path:
    hits = sorted(glob.glob(pattern))
    assert len(hits) == 1, f"{pattern}: {hits}"
    return Path(hits[0])


def load():
    data = {}
    for m in MAGS:
        d = dict(scratch=read_curve(one(str(R / "runs" / f"{SCRATCH[m]}-f00-*")), has_prefit=False), ft={})
        for suf, *_ in FT:
            p = R / "finetune" / f"e021-f00_ft_m{m}_{suf}"
            if (p / "metrics" / "run" / "metrics.csv").exists():
                d["ft"][suf] = read_curve(p, has_prefit=True)
        data[m] = d
    return data


def photons_label(m):
    n = float(photons(m))
    e = int(np.floor(np.log10(n)))
    return rf"{n / 10 ** e:.1f}$\times$10$^{{{e}}}$ photons per frame"


def first_below(ep, y, thr):
    idx = np.flatnonzero(y < thr)
    return int(ep[idx[0]]) if idx.size else None


def plot(data):
    # 2026-11-16: drawn at the manuscript's text width (fs.FULL = 130.7 mm) with 8 pt text. The two
    # panels are stacked so each spans the width; one y label serves both; the two reference lines are
    # named on the lines themselves, so the legend below lists only the five runs and the halving marker.
    fig, axes = plt.subplots(2, 1, figsize=(fs.FULL, 5.55), gridspec_kw=dict(hspace=0.36))
    ylims = {}
    for ax, m, letter in zip(axes, MAGS, "ab"):
        d = data[m]
        sc = d["scratch"]
        prefits = [c["prefit"] for c in d["ft"].values()]
        ref = float(np.mean(prefits))
        best = float(sc["rmse"].min())
        # y range: everything fine-tune + scratch tail; the first scratch epochs go off the top
        ft_vals = np.concatenate([np.r_[c["prefit"], c["rmse"]] for c in d["ft"].values()])
        lo = min(sc["rmse"].min(), ft_vals.min())
        hi = ft_vals.max()
        pad = 0.08 * (hi - lo)
        y0, y1 = lo - 1.6 * pad, hi + 2.4 * pad
        ylims[m] = (y0, y1)

        ax.axhline(ref, color=INK, lw=1.0, ls=(0, (6, 3)), zorder=1)
        ax.axhline(best, color=PLUM, lw=1.0, ls=(0, (1.2, 2)), alpha=0.9, zorder=1)

        # scratch, plum
        ax.plot(sc["epoch"], sc["rmse"], color=PLUM, lw=1.6, zorder=3)
        for h in sc["halvings"]:
            ax.plot(h["epoch"], h["rmse"], marker="v", ms=4.4, mew=0.9, mfc="white", mec=PLUM, zorder=4, ls="none")
        # off-scale start of the scratch curve: an up-triangle ON the top spine at epoch 1 marks where
        # the off-scale value belongs (finding V9); the note sits in the empty band between the lines
        off = sc["rmse"] > y1
        if off.any():
            k_in = int(np.flatnonzero(off)[-1]) + 1     # first epoch index after the last off-scale point
            ax.plot([sc["epoch"][0]], [y1], marker="^", ms=5.0, color=PLUM, clip_on=False, zorder=8)
            ax.text(0.03, 0.5 * (ref + best), f"From scratch, epoch 1: {sc['rmse'][0]:.1f} nm (▲, off scale);\n"
                    f"the curve comes back into view at epoch {int(sc['epoch'][k_in])}",
                    transform=ax.get_yaxis_transform(), color=INK, ha="left", va="center")

        # fine-tunes, teal shades
        for suf, lab, col, ls, mk in FT:
            if suf not in d["ft"]:
                continue
            c = d["ft"][suf]
            x = np.r_[0, c["epoch"]]
            y = np.r_[c["prefit"], c["rmse"]]
            ax.plot(x, y, color=col, lw=1.3, ls=ls, marker=mk, ms=3.4, mew=0, zorder=5)
            for h in c["halvings"]:
                ax.plot(h["epoch"], h["rmse"], marker="v", ms=4.4, mew=0.9, mfc="white", mec=col, zorder=7,
                        ls="none")
            if c["in_progress"]:
                ax.annotate(f"in progress\n(epoch {x[-1]})", xy=(x[-1], y[-1]), xytext=(-24, -42),
                            textcoords="offset points", color=INK, style="italic",
                            ha="center", va="top", arrowprops=dict(arrowstyle="-", lw=0.7, color=INK))

        # labels on the two reference lines
        ax.text(0.03, ref - 0.02 * (y1 - y0), f"Before fine-tuning, {ref:.3f} nm",
                transform=ax.get_yaxis_transform(), color=INK, ha="left", va="top")
        ax.text(0.03, best + 0.02 * (y1 - y0), f"From scratch, best epoch, {best:.3f} nm",
                transform=ax.get_yaxis_transform(), color=INK, ha="left", va="bottom")

        ax.set_xscale("symlog", linthresh=1, linscale=0.35)
        ax.set_xlim(-0.12, 200)
        ticks = [0, 1, 3, 10, 30, 100]
        ax.xaxis.set_major_locator(FixedLocator(ticks))
        ax.xaxis.set_minor_locator(NullLocator())
        ax.set_xticklabels([str(t) for t in ticks])
        ax.set_ylim(y0, y1)
        fs.title(ax, letter, f"$m$ = {m} ({photons_label(m)})", pad=6)
    axes[1].set_xlabel("Epochs of training at this flux")
    # sqrt of the epoch-mean masked MSE, NOT the mean per-frame RMSE of the paper's tables (finding F2)
    fig.supylabel(r"Validation $\sqrt{\mathrm{mean\ MSE}}$ over the eroded pupil [nm]", x=0.015)

    # two legends side by side: the four fine-tuning schedules under one title, then the from-scratch
    # curve and the halving marker
    ft_h = []
    for suf, lab, col, ls, mk in FT:
        prog = [m for m in MAGS if data[m]["ft"].get(suf, {}).get("in_progress")]
        note = (" (" + ", ".join(f"$m$ = {m}" for m in prog) + " still training)") if prog else ""
        ft_h.append(Line2D([], [], color=col, lw=1.3, ls=ls, marker=mk, ms=3.4, mew=0, label=lab + note))
    other_h = [Line2D([], [], color=PLUM, lw=1.6, label=SCRATCH_LABEL),
               Line2D([], [], color=INK, marker="v", ms=4.4, mew=0.9, mfc="white", mec=INK, ls="none",
                      label="Learning rate halved after this epoch")]
    kw = dict(frameon=False, handlelength=2.4, labelspacing=0.35, alignment="left")
    leg_ft = fig.legend(handles=ft_h, title="Fine-tuning R-network", loc="upper left",
                        bbox_to_anchor=(0.04, 0.045), **kw)
    fig.legend(handles=other_h, loc="upper left", bbox_to_anchor=(0.53, 0.024), **kw)
    fig.add_artist(leg_ft)
    fig.subplots_adjust(left=0.12, right=0.975, top=0.955, bottom=0.115)
    fig.savefig(OUT_PNG, dpi=300)
    plt.close(fig)
    return ylims


def write_md(data, ylims):
    L = ["# cand_fig_finetune — numbers plotted", "",
         f"Generated {datetime.now():%Y-%m-%d %H:%M} by `make_cand_fig_finetune.py`. Benchmark dataset, fold 0.",
         "RMSE (nm) = sqrt(val_loss) x val_metric_divisor x 1e9 (divisor 2e-7 -> 200 nm), validation loss = masked MSE "
         "over the 1-px-eroded pupil on the fold-0 validation frames at the run's single magnitude. "
         "Validation photon noise is drawn afresh at every validation pass (val dataset seed=None), so repeated "
         "validations of the same network differ slightly (see the epoch-0 spread below).",
         "",
         "**Aggregation (finding F2, 2026-10-22).** These values are sqrt of the epoch-mean masked MSE, not the mean "
         "of per-frame RMSE used in the paper's tables and in every other figure. For the same e021-f00 checkpoint "
         "the per-sample sweep gives mean per-frame RMSE 1.882 nm vs sqrt(mean MSE) 1.910 nm at m = 3 and 2.932 vs "
         "2.982 nm at m = 6 (about 1.5% and 1.7% higher); e044 fold 0: 0.993 vs 1.005 nm. Do not set these values "
         "beside Table / Fig. 3 numbers.", ""]
    for m in MAGS:
        d = data[m]
        sc = d["scratch"]
        ref = float(np.mean([c["prefit"] for c in d["ft"].values()]))
        best_sc = float(sc["rmse"].min())
        L += [f"## m = {m}  ({float(photons(m)):.3g} photons/frame)", "",
              f"y-axis limits drawn: {ylims[m][0]:.3f} – {ylims[m][1]:.3f} nm", "",
              "| curve | source | lr0 | steps/epoch | epochs run | epoch 0 (pre-fit) | epoch 1 | best (epoch) | last | "
              "status | lr halvings (epoch: from->to) |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
        rows = [("F-network, scratch", sc)] + [(f"fine-tune {s}", d["ft"][s]) for s, *_ in FT if s in d["ft"]]
        for name, c in rows:
            i = int(np.argmin(c["rmse"]))
            halv = "; ".join(f"{h['epoch']}: {h['lr_from']:.3g}->{h['lr_to']:.3g}" for h in c["halvings"]) or "none"
            src = str(c["dir"].relative_to(ROOT)) + "/metrics/run/metrics.csv"
            L.append(f"| {name} | `{src}` | {c['lr0']:.3g} | {c['steps_per_epoch']} | {len(c['rmse'])} | "
                     f"{'—' if c['prefit'] is None else format(c['prefit'], '.3f')} | "
                     f"{c['rmse'][0]:.3f} | {c['rmse'][i]:.3f} ({int(c['epoch'][i])}) | {c['rmse'][-1]:.3f} | "
                     f"{'IN PROGRESS (no summary.json)' if c['in_progress'] else 'done'} | {halv} |")
        prefits = [c["prefit"] for c in d["ft"].values()]
        L += ["", f"- Reference line (range-trained network before fine-tuning) = mean of the {len(prefits)} epoch-0 points "
              f"= {ref:.3f} nm (range {min(prefits):.3f}–{max(prefits):.3f}; spread is the fresh-noise jitter of validation).",
              f"- Flux-matched network from scratch: best {best_sc:.3f} nm at epoch {int(sc['epoch'][np.argmin(sc['rmse'])])} "
              f"of {len(sc['rmse'])}; epoch 1 {sc['rmse'][0]:.3f} nm; first epoch below the reference line: "
              f"{first_below(sc['epoch'], sc['rmse'], ref)}"
              + (f"; wall clock {sc['summary']['wall_clock_sec'] / 3600:.2f} h for {sc['summary']['epochs_run']} epochs."
                 if sc["summary"] else "."),
              "- Share of the gap recovered < 0 means the fine-tune never got below its own epoch-0 value. "
              "Wall clocks are as logged on shared GPUs (other jobs running), so compare epochs, not hours: "
              "every run here has the same 250 steps of batch 32 per epoch."]
        for s, *_ in FT:
            if s not in d["ft"]:
                continue
            c = d["ft"][s]
            b = float(c["rmse"].min())
            frac = (c["prefit"] - b) / (c["prefit"] - best_sc)
            beat = first_below(sc["epoch"], sc["rmse"], b)
            L.append(f"- fine-tune {s}: best post-fit {b:.3f} nm (epoch {int(c['epoch'][np.argmin(c['rmse'])])}); "
                     f"change vs own epoch 0 {b - c['prefit']:+.3f} nm; share of the gap to the scratch best recovered "
                     f"= (pre-fit - best)/(pre-fit - scratch best) = {100 * frac:.0f}%; scratch curve first goes below "
                     f"this best at epoch {beat}."
                     + (f" wall clock {c['summary']['wall_clock_sec'] / 3600:.2f} h." if c["summary"] else " (in progress)"))
        L.append("")
    OUT_MD.write_text("\n".join(L) + "\n")


def regression_check(data):
    """Published / RESULTS §8bd numbers recomputed from the CSVs."""
    exp = [("e044-f00 best", float(data[3]["scratch"]["rmse"].min()), 0.995),
           ("e045-f00 best", float(data[6]["scratch"]["rmse"].min()), 2.385),
           ("m=3 lr1e-4 es10 pre-fit", data[3]["ft"]["ep200_lr0.0001_es10"]["prefit"], 1.909),
           ("m=3 lr1e-4 es10 best", float(data[3]["ft"]["ep200_lr0.0001_es10"]["rmse"].min()), 1.782),
           ("m=6 lr1e-4 es10 pre-fit", data[6]["ft"]["ep200_lr0.0001_es10"]["prefit"], 2.977),
           ("m=6 lr1e-4 es10 best", float(data[6]["ft"]["ep200_lr0.0001_es10"]["rmse"].min()), 3.040)]
    out = ["## Regression check (recomputed from metrics.csv vs RESULTS §8bd / §8aw)", "",
           "| quantity | recomputed | expected | match (3 d.p.) |", "|---|---|---|---|"]
    ok = True
    for name, got, want in exp:
        good = round(got, 3) == want
        ok &= good
        out.append(f"| {name} | {got:.4f} | {want:.3f} | {'yes' if good else 'NO'} |")
        print(f"[regression] {name}: {got:.4f} (expected {want:.3f}) {'OK' if good else 'MISMATCH'}")
    with open(OUT_MD, "a") as f:
        f.write("\n".join(out) + "\n")
    return ok


def main():
    data = load()
    ylims = plot(data)
    write_md(data, ylims)
    ok = regression_check(data)
    for m in MAGS:
        for s, c in data[m]["ft"].items():
            print(f"m={m} {s}: epochs {len(c['rmse'])}, best {c['rmse'].min():.3f}, "
                  f"{'IN PROGRESS' if c['in_progress'] else 'done'}")
    print(f"wrote {OUT_PNG}\nwrote {OUT_MD}\nregression {'PASS' if ok else 'FAIL'}")


if __name__ == "__main__":
    main()
