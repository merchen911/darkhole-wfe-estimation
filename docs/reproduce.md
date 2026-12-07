[README](../README.md) · [Setup](setup.md) · [Data](data.md) · [Training](training.md) ·
[Configuration](experiments_schema.md) · [Linear](linear.md) · **Analyses** · [Figures and tables](figures_and_tables.md)

# Reproducing the analyses

This page gives the analyses in the order in which they must run (steps 1–11), with their commands. It then
describes the contents of `results/`, the scripts of `analysis/` and `figures/`, and the messages you will see. Which
command makes which figure or table, and which trained networks each item needs, is in
[docs/figures_and_tables.md](figures_and_tables.md). The terms are defined in the [README](../README.md#terms).

On this page:

- [Folds and frames used by each comparison](#folds-and-frames-used-by-each-comparison)
- [Order of the analyses](#order-of-the-analyses)
- [The results folder](#the-results-folder)
- [The scripts in `analysis/` and `figures/`](#the-scripts-in-analysis-and-figures)
- [Messages and differences you will see](#messages-and-differences-you-will-see)

## Folds and frames used by each comparison

- The main comparisons use five-fold cross-validation on the primary dataset and on the secondary dataset. The
  linear reconstructor uses the same folds as the networks.
- The secondary dataset's results are also checked on the independent set and on the test set.
- The read-noise check (Supplementary Table S16) and the fine-tuning runs (Supplementary Fig. S4, Supplementary
  Table S7) use fold 0 only.
- The comparison on the 0.625–160 nm frames uses four folds: fold 2 of the networks trained on these frames failed at
  the smallest amplitudes and is left out (step 8d, `--e2-exclude 2`).

## Order of the analyses

Each step needs the outputs of the steps before it. Run every command from the repository root. The comment above
each group of commands names the items of the paper that its outputs feed.

- `--gpu 0` and `--device cuda:0` select the GPU. Every script that takes `--gpu` defaults to GPU 0, except
  `analysis/verify_read_noise.py`, which runs on the CPU unless `--gpu` is given.
- A script that needs a linear fit that is not in the cache fits it; step 3 makes the fits in advance.

### Step 1. Data

```bash
python -B prepare_data.py all
```

See [docs/data.md](data.md).

### Step 2. Networks

Train the conditions that a result needs ([docs/training.md](training.md#commands)), and the fine-tuning runs
([docs/training.md](training.md#fine-tuning-runs)). Every analysis that runs a network loads the
`checkpoints/best.ckpt` of its training runs.

### Step 3. Linear fits (optional in advance)

The `linear/linear_cache.py` commands of [docs/linear.md](linear.md#making-the-fits).

### Step 4. Primary dataset: paired evaluation on shared noisy frames

```bash
# Table 1 and Supplementary Table S4; also read by Figs. 1, 2 and 4 and Supplementary Fig. S2
python -B analysis/verify_flux_matched_pair.py --gpu 0 --folds 0,1,2,3,4 --levels 3,4.5,6,9,10 --out flux_matched_pair_5fold
python -B linear/recompute_linear_table1.py --compute
python -B linear/recompute_linear_table1.py --merge
```

### Step 5. Primary dataset: linear curves and scans

```bash
# F-linear and R-network on the 71-magnitude grid: Figs. 2 and 4, Supplementary Figs. S2 and S7, Supplementary Tables S5 and S12
python -B linear/run_crossover_scan.py --v2 --folds 5 --features sqrt --out results/crossover_sqrt_full_v2_5fold
# the crossing: Fig. 2, Supplementary Fig. S2
python -B linear/run_crossover_scan.py --v2 --folds 5 --features sqrt --lo 5.8 --hi 7.0 --out results/crossover_sqrt_confirm_v2
# fold 0 alone: Supplementary Table S12
python -B linear/run_crossover_scan.py --v2 --folds 1 --features sqrt --out results/crossover_sqrt_full_v2
# R-linear: Fig. 2
python -B linear/run_linear_noise_curve.py --v2 --out results/linear_noise_curve_v2.csv
# three feature sets: Supplementary Table S3
for f in sqrt log1p raw; do python -B linear/run_linear_matched_fit.py --v2 --features $f --levels 0,3,5.5,10 --out results/linear_matched_${f}_v2; done
# noise-free frames: Supplementary Table S17
python -B linear/run_linear_v2_noisefree.py
```

### Step 6. Primary dataset: network diagnostics

`figures/make_cand_fig_composition.py` requires `norm_diagnostic.json` to hold both the network values and the
linear values of the earlier recipe, which the runs of `analysis/run_norm_diagnostic.py` without `--v2` compute. It
takes every linear value it draws from `norm_diagnostic_v2_linear.json`.

```bash
# size and direction of the error: Fig. 3, Supplementary Fig. S5, Supplementary Tables S8, S9 and S17
python -B analysis/run_norm_diagnostic.py --levels 0,3,6,8,9,10 --exp e021 --gpu 0
python -B analysis/run_norm_diagnostic.py --levels 5.8,6.0,6.2,6.4 --exp e021 --gpu 0 --out results/norm_diagnostic_xover
python -B analysis/run_norm_diagnostic.py --levels 3   --exp e044 --skip-linear --gpu 0 --out results/norm_diagnostic_e044
python -B analysis/run_norm_diagnostic.py --levels 4.5 --exp e049 --gpu 0 --out results/norm_diagnostic_e049
python -B analysis/run_norm_diagnostic.py --levels 6   --exp e045 --skip-linear --gpu 0 --out results/norm_diagnostic_e045
python -B analysis/run_norm_diagnostic.py --levels 9   --exp e046 --skip-linear --gpu 0 --out results/norm_diagnostic_e046
python -B analysis/run_norm_diagnostic.py --levels 10  --exp e050 --gpu 0 --out results/norm_diagnostic_e050
python -B analysis/run_norm_diagnostic.py --v2 --skip-dl --levels 0,3,4.5,6,8,9,10 --out results/norm_diagnostic_v2_linear
# even and odd Zernike modes: Supplementary Fig. S6, Supplementary Tables S9, S10 and S11
python -B analysis/run_sign_diagnostic.py --exp e021 --levels 0,6,10 --gpu 0
python -B analysis/run_permode_matched.py --v2 --levels 0,6,10 --dl-json results/sign_diagnostic_e021.json --out results/permode_matched_v2
python -B analysis/run_fold_spread.py --v2 --gpu 0 --out results/fold_spread_v2
# read noise: Supplementary Table S16
python -B analysis/verify_read_noise.py --v2 --gpu 0 --out results/read_noise_check_v2
# one map across the range on frames divided by their total: Supplementary Note "The estimators"
python -B linear/run_linear_v2_audits.py --only mixed
# the training conditions compared: Supplementary Tables S2 and S17
python -B analysis/run_stats.py
# geometry of the mean frame: the legend of Supplementary Fig. S1; read by Fig. 1
python -B analysis/run_psf_geometry_viz.py
```

### Step 7. Secondary dataset: curves, scans and diagnostics

```bash
# F-linear and R-network on the 71-magnitude grid and their crossing: Fig. 4, Supplementary Tables S12 and S13
python -B linear/run_crossover_scan.py --v2 --folds 5 --features sqrt --data-dir data_kasi/g00 --dl-exp e041 --out results/kasi/crossover_g00_full_v2_5fold
# F-linear at the magnitudes of Supplementary Table S13
python -B linear/run_crossover_scan.py --v2 --folds 5 --features sqrt --levels 0,3,5,5.5,6,7,8,9,10 --data-dir data_kasi/g00 --dl-exp e041 --out results/kasi/crossover_g00_table_v2
# the crossing, read by the report of step 8a: Supplementary Table S13
python -B linear/run_crossover_scan.py --v2 --folds 5 --features sqrt --lo 6.2 --hi 7.4 --data-dir data_kasi/g00 --dl-exp e041 --out results/kasi/crossover_g00_confirm_v2
# fold 0 alone, and the fold-0 and five-fold summary: Supplementary Table S12
python -B linear/run_crossover_scan.py --v2 --folds 1 --features sqrt --data-dir data_kasi/g00 --dl-exp e041 --out results/kasi/crossover_g00_full_v2
python -B linear/summarise_linear71_5fold.py
# R-linear: Supplementary Table S13
python -B linear/run_linear_noise_curve.py --v2 --data-dir data_kasi/g00 --out results/kasi/linear_noise_curve_g00_v2.csv
# even and odd Zernike modes: Supplementary Tables S10, S11 and S15
python -B analysis/run_sign_diagnostic.py --exp e041 --levels 0,6,8,10 --gpu 0
python -B analysis/run_permode_matched.py --v2 --levels 0,6,8,10 --data-dir data_kasi/g00 --dl-json results/sign_diagnostic_e041.json --out results/kasi/permode_matched_g00_v2
python -B analysis/run_fold_spread.py --v2 --gpu 0 --data-dir data_kasi/g00 --exp e041 --out results/kasi/fold_spread_g00_v2
# R-network error growth and floor: Supplementary Table S12 (recomputed by analysis/summarise_tables.py)
python -B analysis/run_kasi_g00_compare.py
# the Zernike modes that each dataset populates: results/mode_range_check.md (docs/data.md)
python -B analysis/check_mode_ranges.py
```

### Step 8. Secondary dataset: independent set, bound, flux-error check, amplitude comparison

#### 8a. Independent set

Supplementary Tables S13 ("CV per fold"), S14 and S15, and Fig. 4.

```bash
L=0,3,5,5.5,6,6.2,6.3,6.4,6.5,6.6,6.7,6.8,6.9,7,7.1,7.2,7.3,7.4,8,9,10
# R-network (e041) and the linear reconstructors on the independent set
python -B analysis/run_kasi_independent.py --phase dl --gpu 0 --levels $L --out results/kasi/independent_g05_v2
for k in 0 1 2 3 4; do python -B analysis/run_kasi_independent.py --phase linear --fold $k --v2 --levels $L --out results/kasi/independent_g05_v2; done
python -B analysis/run_kasi_independent.py --phase report --out results/kasi/independent_g05_v2 --ref-scans crossover_g00_table_v2,crossover_g00_confirm_v2
# the F-networks e047 and e048 on the independent set
python -B analysis/run_kasi_independent.py --phase dl --exp e047 --gpu 0 --out results/kasi/independent_g05_fm/e047
python -B analysis/run_kasi_independent.py --phase dl --exp e048 --gpu 0 --out results/kasi/independent_g05_fm/e048
```

#### 8b. Cramér–Rao bound and the F-networks on the independent set

Supplementary Tables S14 and S15, and Fig. 4.

```bash
# analysis/combine_fm_independent.py reads the R-network's errors from results/kasi/independent_g05/
mkdir -p results/kasi/independent_g05 && cp results/kasi/independent_g05_v2/dl_fold*.npz results/kasi/independent_g05/
python -B analysis/run_kasi_crb.py --ind results/kasi/independent_g05_v2 --permode results/kasi/permode_matched_g00_v2.json --out results/kasi/crb_g01_v2
python -B analysis/combine_fm_independent.py --lin-dir results/kasi/independent_g05_v2 --crb results/kasi/crb_g01_v2.json --out results/kasi/flux_matched_independent_g05_5fold_v2
```

#### 8c. Flux-error check

Supplementary Fig. S3 and Supplementary Table S6.

```bash
for k in 0 1 2 3 4; do
  python -B analysis/run_flux_mismatch.py --v2 --fold $k --gpu 0 --out results/kasi/flux_mismatch_g05_v2_f$k
  python -B linear/run_linear_v2_audits.py --only mismatch --fold $k
done
# analysis/combine_flux_mismatch_5fold.py compares the fold-0 run with this file
cp results/kasi/flux_mismatch_g05_v2_f0.json results/kasi/flux_mismatch_g05_v2.json
python -B analysis/combine_flux_mismatch_5fold.py
```

#### 8d. Amplitude comparison

Fig. 4.

```bash
python -B analysis/run_kasi_amplitude.py --phase dl --gpu 0
for k in 0 1 2 3 4; do python -B analysis/run_kasi_amplitude.py --phase linear --fold $k --v2 --out results/kasi/amplitude_v2; done
python -B analysis/run_kasi_amplitude.py --phase report --out results/kasi/amplitude_v2 --dl-dir results/kasi/amplitude --e2-exclude 2
```

`--e2-exclude 2` leaves out fold 2 of the networks trained on the 0.625–160 nm frames, the network that failed at the
smallest amplitudes (Methods). The linear phase of `analysis/run_kasi_amplitude.py` accepts `--device cuda:0`.

### Step 9. Test set

Needs the fits of the secondary dataset from steps 3, 7 and 8; `analysis/run_test3.py` only loads fits.

```bash
# Supplementary Table S14 (test set)
python -B analysis/run_test3.py --set t3_144 --device cuda:0
python -B analysis/run_test3.py --set t3_144 --draws 10 --device cuda:0   # nine more noise draws (r = 1-9)
python -B analysis/run_test3.py --report
```

`analysis/summarise_test3_cv.py` also reads `results/kasi/fm_cv_vs_independent_5fold.json`, which no script in this
repository writes. Make it with the commands in the fold below, then run the two summaries.

<details>
<summary>Write <code>results/kasi/fm_cv_vs_independent_5fold.json</code>: the F-networks' cross-validated and
independent-set errors per fold, from the noise sweeps of e047 and e048 and the files of step 8a</summary>

```bash
python -B - <<'EOF'
import csv, glob, json
import numpy as np
out = {}
for exp, m in (("e047", 3.0), ("e048", 6.0)):
    rows = []
    for k in range(5):
        sweep = sorted(glob.glob(f"results/runs/{exp}-f{k:02d}-*/noise_sweep/noise_sweep_summary_by_magnitude.csv"))[-1]
        cv = [float(r["rmse_scaled_mean_e1"]) * 1e9 for r in csv.DictReader(open(sweep))
              if r["noise_level"] and round(float(r["noise_level"]), 2) == m][0]
        z = np.load(f"results/kasi/independent_g05_fm/{exp}/dl_fold{k}.npz")
        ind = float(z["test"][[round(float(x), 2) for x in z["levels"]].index(m)])
        rows.append({"fold": k, "cv_nm": cv, "independent_nm": ind, "diff_pct": 100 * (ind / cv - 1)})
    out[exp] = {"m": m, "per_fold": rows,
                "mean_cv": float(np.mean([r["cv_nm"] for r in rows])),
                "mean_indep": float(np.mean([r["independent_nm"] for r in rows]))}
open("results/kasi/fm_cv_vs_independent_5fold.json", "w").write(json.dumps(out, indent=1))
EOF
```

</details>

```bash
# agreement with cross-validation: Supplementary Table S14 (test set)
python -B analysis/summarise_test3_cv.py
# spread over the ten noise draws of the test set: Supplementary Note "Secondary dataset"
python -B analysis/summarise_test3_noise.py
```

`python -B analysis/run_test3.py --set t3_180` scores the primary dataset's estimators on the 180 × 180 images; the
paper does not report that comparison.

### Step 10. Results view for the notebooks

The notebooks run with `UL_LINEAR_V2=1` read their inputs from `results/_v2_view/`: links to the files of linear
recipe v2 under the names the notebooks read, and one merged file. Create the folder with the commands in the fold.

<details>
<summary>Create <code>results/_v2_view/</code>: ten links, a link to <code>runs/</code>, and the merged
<code>norm_diagnostic.csv</code></summary>

```bash
mkdir -p results/_v2_view
while read link target; do ln -sfn "$target" "results/_v2_view/$link"; done <<'EOF'
crossover_sqrt_confirm.csv ../crossover_sqrt_confirm_v2.csv
crossover_sqrt_full.csv ../crossover_sqrt_full_v2_5fold.csv
flux_matched_pair_5fold_summary.json ../flux_matched_pair_5fold_v2_summary.json
fold_spread.json ../fold_spread_v2.json
linear_matched_sqrt.json ../linear_matched_sqrt_v2.json
linear_noise_curve.csv ../linear_noise_curve_v2.csv
norm_diagnostic_xover.csv ../norm_diagnostic_xover.csv
permode_matched.json ../permode_matched_v2.json
permode_matched_signcheck_orig.json ../permode_matched_v2.json
sign_diagnostic_e021.json ../sign_diagnostic_e021.json
runs ../runs
EOF
{ grep -v '^linear,4.5,' results/norm_diagnostic_v2_linear.csv; grep '^dl,' results/norm_diagnostic.csv; } > results/_v2_view/norm_diagnostic.csv
```

</details>

### Step 11. Tables and figures

```bash
python -B analysis/summarise_tables.py
```

Then run the commands of [docs/figures_and_tables.md](figures_and_tables.md), item by item.

## The results folder

`results/` is empty in the repository; the commands on this page write into it. The main outputs:

| Path under `results/` | Content |
|---|---|
| `runs/<exp>-fNN-<stamp>/`, `ledger.csv`, `leaderboard.csv` | the training runs ([docs/training.md](training.md#what-a-run-writes)) |
| `finetune/` | the fine-tuning runs |
| `linear_v2_fits/` | the linear fits (about 6 GB for every fit of the paper) |
| `crossover_sqrt_*`, `linear_noise_curve_v2.csv`, `linear_matched_*_v2.*`, `noisefree_v2.*` | scans and curves |
| `flux_matched_pair_5fold*`, `table1_v2_scores.json` | the paired evaluation |
| `norm_diagnostic*`, `fold_spread_v2.*`, `permode_matched_v2.*`, `sign_diagnostic_e0*.json` | the size-and-direction and parity diagnostics |
| `read_noise_check_v2.*`, `stats_pass.*` | the read-noise check; the comparison of the training conditions (Supplementary Table S2) |
| `psf_geometry.md`, `mode_range_check.md` | the data descriptions |
| `cand_fig_*_numbers.md` | the values each figure script draws, and its consistency checks (`PASS` or `FAIL`) |
| `kasi/` | secondary dataset, independent set |
| `audit/` | the linear side of the flux-error check, and `norm_mixed_v2.json` (step 6) |
| `test3_2026-11-27/` | test-set results (the scripts use this fixed folder name) |
| `_v2_view/` | links to the files of linear recipe v2 and a merged `norm_diagnostic.csv`, read by the notebooks under `UL_LINEAR_V2=1` ([step 10](#step-10-results-view-for-the-notebooks)) |

**Keep one set of training runs per condition.** Several scripts average over every run folder of a condition that
they find (`linear/run_crossover_scan.py`, `figures/make_cand_fig_readings.py`, the notebook `fig3_noise_scaling`,
`analysis/run_kasi_g00_compare.py`). `figures/make_cand_fig_finetune.py` stops if it finds more than one run folder
for e044-f00 or e045-f00. `figures/make_cand_fig_method.py` compares the networks with the per-frame errors stored by
`analysis/verify_flux_matched_pair.py`, so those must come from the same networks.

## The scripts in `analysis/` and `figures/`

The scripts in `linear/`, `analysis/` and `figures/` put these three folders and the repository root on `sys.path`
when they start, so they import one another by name. For example, `linear/linear_cache.py` imports
`linear/run_baselines.py` and `linear/run_linear_matched_fit.py`, `analysis/run_flux_mismatch.py` imports
`analysis/run_kasi_independent.py`, and `figures/make_cand_fig_method.py` imports
`analysis/verify_flux_matched_pair.py`.

Still, run every command from the repository root: `base.yaml` gives the data location as the relative path
`data/primary`, `experiments.csv` gives `data_kasi/g00` and similar, and the test scripts add the current directory
to `sys.path`.

`analysis/`, by purpose:

- **Analyses that run trained networks** (they load `results/runs/<exp>-fNN-*/checkpoints/best.ckpt`):
  `verify_flux_matched_pair.py`, `run_norm_diagnostic.py`, `run_fold_spread.py`, `run_sign_diagnostic.py`,
  `run_flux_mismatch.py`, `run_kasi_independent.py`, `run_kasi_amplitude.py`, `verify_read_noise.py`, `run_test3.py`,
  `run_finetune_flux.py` (and `figures/make_cand_fig_method.py`).
- **Analyses and summaries of result files:** `run_permode_matched.py` (fits the linear side, reads the networks'
  per-mode errors from `run_sign_diagnostic.py`), `run_kasi_crb.py` (Cramér–Rao bound),
  `combine_flux_mismatch_5fold.py`, `combine_fm_independent.py`, `run_kasi_g00_compare.py`, `run_stats.py`,
  `summarise_test3_cv.py`, `summarise_test3_noise.py`, `summarise_tables.py`.
- **Data descriptions:** `run_psf_geometry_viz.py`, `check_mode_ranges.py`.

`figures/`:

- **Figure scripts:** `make_cand_fig_method.py`, `make_cand_fig_readings.py`, `make_cand_fig_composition.py`,
  `make_kasi_figure.py`, `make_cand_fig_flux_error.py`, `make_cand_fig_finetune.py`.
- **Notebooks:** `make_figure_notebooks.py` writes the five notebooks of `notebooks/` (one for each of Supplementary
  Figs. S1, S2, S5, S6 and S7), stored without outputs; its other notebooks are not used for the paper.
- **Shared modules:** `figstyle.py` (palette, print widths, labels), `figtext.py` (typeface and label case),
  `photon_axis.py` (photons per frame).

The scripts of `linear/` are listed in [docs/linear.md](linear.md#the-scripts-in-linear). `tests/verify_parity.py`
checks the harness's dataset against `reference/dataset.py` ([docs/setup.md](setup.md#checking-the-installation)).

## Messages and differences you will see

- **Internal references.** Comments and docstrings cite sections of the authors' internal laboratory notebook
  ("RESULTS §8aw" and similar) and carry labels from the authors' working notes (manuscript version numbers such as
  v105, and identifiers of internal checks). That notebook is not part of this repository; the scripts' docstrings
  and the paper describe what each script does.
- **Rounding.** The printed numbers were rounded from the files named in
  [docs/figures_and_tables.md](figures_and_tables.md). Bounds quoted in the text were rounded outward: for example,
  the largest difference between a held-out error and its cross-validated value, 1.24% in
  `results/test3_2026-11-27/cv_agreement.md`, is printed as "within 1.3%".
- **Values compared with earlier versions.** Some scripts compare their results with values hard-coded from earlier
  versions of the manuscript, made with the earlier linear recipe, and print the differences as `INFO` or label them
  "published" (for example `figures/make_cand_fig_composition.py` and `analysis/run_kasi_g00_compare.py`). Under
  linear recipe v2 these differences are expected; the internal consistency checks are the ones marked `PASS` or
  `FAIL`.
- **`results/kasi/g00_replication.md`.** In this file, which `analysis/run_kasi_g00_compare.py` writes, the
  "original" columns are such hard-coded values, and the linear columns show `nan` because the script looks for scan
  files of the earlier recipe. Only its network columns and floor fit are used, and `analysis/summarise_tables.py`
  recomputes the printed ones.
- **Retrained networks.** Numbers that depend on a retrained network will differ from the printed ones
  ([docs/training.md](training.md#training-is-not-bit-reproducible)). Keep numpy at the pinned version
  ([docs/setup.md](setup.md#packages)).
- **Photon budget.** `base.yaml` does not set `zero_mag_flux` or `exposure_time`, and several analysis scripts repeat
  the two numbers ([docs/experiments_schema.md](experiments_schema.md#noise_model)).

---

Previous: [The linear reconstructor](linear.md) · Next: [Figures and tables](figures_and_tables.md)
