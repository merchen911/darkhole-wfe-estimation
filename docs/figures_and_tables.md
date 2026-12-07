[README](../README.md) · [Setup](setup.md) · [Data](data.md) · [Training](training.md) ·
[Configuration](experiments_schema.md) · [Linear](linear.md) · [Analyses](reproduce.md) · **Figures and tables**

# Figures and tables

This page maps every figure and table of the paper to the command that makes it, the files it reads and writes, and
the trained networks it needs. The analyses that write its inputs are the numbered steps of
[docs/reproduce.md](reproduce.md#order-of-the-analyses). The terms are defined in the [README](../README.md#terms).
Every figure script and notebook writes a PNG and, next to it, a vector PDF of the same figure (same name,
`.pdf`); the paper uses the PDFs.

On this page:

- [How to read this page](#how-to-read-this-page)
- [Index](#index)
- [Main text](#main-text): [Fig. 1](#fig-1) · [Fig. 2](#fig-2) · [Fig. 3](#fig-3) · [Fig. 4](#fig-4) ·
  [Table 1](#table-1)
- [Supplementary figures](#supplementary-figures)
- [Supplementary tables](#supplementary-tables)
- [Values checked by `analysis/summarise_tables.py`](#values-checked-by-analysissummarise_tablespy)

## How to read this page

- **Paths** are under `results/` unless stated. "Fits" means the linear fits of [docs/linear.md](linear.md); "data"
  means the prepared arrays.
- **Tables.** The values of a table were typed into the manuscript from the results file named first in its
  section, and the printed values are rounded from it. The command is the one that writes that file.
- **Needs** gives the steps of [docs/reproduce.md](reproduce.md#order-of-the-analyses) whose outputs the item reads,
  and the conditions whose trained networks they come from.
- **Notebook names** keep the figure numbers of an earlier draft: `figS1_norm_diagnostic.ipynb` draws Supplementary
  Fig. S5, not S1, and `figA1_psf_geometry.ipynb` draws Supplementary Fig. S1.

On the authors' result files, the figure commands reproduce the paper's figure files byte for byte with the versions
of `requirements.txt` and Liberation Sans (checked for Figs. 2–4 and Supplementary Figs. S1–S7).

## Index

| Item | Script or notebook | Steps | Trained conditions |
|---|---|---|---|
| [Fig. 1](#fig-1) | `figures/make_cand_fig_method.py` | 1–4, 6 | e021, e044–e046, e049, e050 |
| [Fig. 2](#fig-2) | `figures/make_cand_fig_readings.py` | 2, 4, 5 | e021, e044–e046, e049, e050 |
| [Fig. 3](#fig-3) | `figures/make_cand_fig_composition.py` | 6 | e021, e044–e046, e049, e050 |
| [Fig. 4](#fig-4) | `figures/make_kasi_figure.py` | 4, 5, 7, 8 | e021, e044–e046, e049, e050, e041–e043, e047, e048 |
| [Table 1](#table-1) | `linear/recompute_linear_table1.py` | 1–4 | e021, e044–e046, e049, e050 |
| [Supplementary Fig. S1](#supplementary-fig-s1) | notebook `figA1_psf_geometry` | 1 | none |
| [Supplementary Fig. S2](#supplementary-fig-s2) | notebook `fig5_crossover` | 4, 5, 10 | e021, e044–e046, e049, e050 |
| [Supplementary Fig. S3](#supplementary-fig-s3) | `figures/make_cand_fig_flux_error.py` | 8 | e041, e047, e048 |
| [Supplementary Fig. S4](#supplementary-fig-s4) | `figures/make_cand_fig_finetune.py` | 2 | fine-tuning runs, e044-f00, e045-f00 |
| [Supplementary Fig. S5](#supplementary-fig-s5) | notebook `figS1_norm_diagnostic` | 6, 10 | e021 |
| [Supplementary Fig. S6](#supplementary-fig-s6) | notebook `fig2_permode` | 6, 10 | e021 |
| [Supplementary Fig. S7](#supplementary-fig-s7) | notebook `fig3_noise_scaling` | 2, 5, 10 | e021 |
| [Supplementary Table S1](#supplementary-table-s1) | `analysis/summarise_tables.py` | 2 | all 31 |
| [Supplementary Table S2](#supplementary-table-s2) | `analysis/run_stats.py` | 2, 6 | e021 and the 17 variants |
| [Supplementary Table S3](#supplementary-table-s3) | `linear/run_linear_matched_fit.py` | 1, 3, 5 | none |
| [Supplementary Table S4](#supplementary-table-s4) | as Table 1 | 1–4 | as Table 1 |
| [Supplementary Table S5](#supplementary-table-s5) | `linear/run_crossover_scan.py` | 1–3, 5 | e021 |
| [Supplementary Table S6](#supplementary-table-s6) | `analysis/combine_flux_mismatch_5fold.py` | 1–3, 8 | e041, e047, e048 |
| [Supplementary Table S7](#supplementary-table-s7) | `figures/make_cand_fig_finetune.py` | 2 | fine-tuning runs, e044-f00, e045-f00 |
| [Supplementary Table S8](#supplementary-table-s8) | `figures/make_cand_fig_composition.py` | 6 | as Fig. 3 |
| [Supplementary Table S9](#supplementary-table-s9) | `analysis/run_norm_diagnostic.py` | 6 | e021 |
| [Supplementary Table S10](#supplementary-table-s10) | `analysis/run_fold_spread.py` | 6, 7 | e021, e041 |
| [Supplementary Table S11](#supplementary-table-s11) | `analysis/run_permode_matched.py` | 6, 7 | e021, e041 |
| [Supplementary Table S12](#supplementary-table-s12) | `linear/summarise_linear71_5fold.py` | 2, 5, 7 | e021, e041 |
| [Supplementary Table S13](#supplementary-table-s13) | several (see the section) | 2, 7, 8 | e041 |
| [Supplementary Table S14](#supplementary-table-s14) | `analysis/combine_fm_independent.py`, `analysis/run_test3.py` | 8, 9 | e041, e047, e048 |
| [Supplementary Table S15](#supplementary-table-s15) | `analysis/run_kasi_crb.py` | 1, 7, 8 | e041, e047, e048 |
| [Supplementary Table S16](#supplementary-table-s16) | `analysis/verify_read_noise.py` | 1, 2, 6 | fold 0 of e021, e044–e046, e051–e053 |
| [Supplementary Table S17](#supplementary-table-s17) | `linear/run_linear_v2_noisefree.py` | 5, 6 | e021 |

## Main text

### Fig. 1

```bash
python -B figures/make_cand_fig_method.py --v2 --check 200 --png results/cand_fig_method_v2.png \
    --alt-png results/cand_fig_method_alt_frame_v2.png --md results/cand_fig_method_v2_numbers.md
```

- **Reads:** `data/primary/`; the checkpoints of e044-f00 and e046-f00; linear fits (primary dataset, fold 0,
  m = 3 and 9); `flux_matched_pair_5fold_v2.json`, `flux_matched_pair_5fold_v2_summary.json`; `psf_geometry.md`.
- **Writes:** `cand_fig_method_v2.png`, the variant with the other frame tied at the median
  (`cand_fig_method_alt_frame_v2.png`), and `cand_fig_method_v2_numbers.md`. Without `--png`, `--alt-png` and
  `--md` the three files are named without `_v2`.
- **Needs:** steps 1–4 and 6; the networks of step 4 (e021, e044–e046, e049, e050).

The script runs on the CPU. It re-scores the shown frames and 200 others (`--check all`, the default, re-scores all
2,000), and stops without drawing if they differ from the per-frame errors stored in step 4 by more than 0.001 nm.
The stored files must therefore come from the same networks as the checkpoints it loads.

### Fig. 2

```bash
UL_LINEAR_V2=1 python -B figures/make_cand_fig_readings.py
```

- **Reads:** `linear_noise_curve_v2.csv`, `crossover_sqrt_full_v2_5fold.csv`, `crossover_sqrt_confirm_v2.csv`,
  `crossover_sqrt_confirm_v2_linear.csv`, `flux_matched_pair_5fold_v2.json`,
  `flux_matched_pair_5fold_v2_summary.json`, `runs/e021-f0*/noise_sweep/`.
- **Writes:** `cand_fig_readings_v2.png` and `cand_fig_readings_v2_numbers.md`; no PNG if a consistency check fails.
- **Needs:** steps 2, 4 and 5; e021, and the networks of step 4.

### Fig. 3

```bash
UL_LINEAR_V2=1 python -B figures/make_cand_fig_composition.py
```

- **Reads:** `norm_diagnostic.json`; `norm_diagnostic_e044.json`, `_e049.json`, `_e045.json`, `_e046.json` and
  `_e050.json`; `norm_diagnostic_v2_linear.json`.
- **Writes:** `cand_fig_composition_v2.png`, `cand_fig_composition_v2_numbers.md`.
- **Needs:** step 6; e021, e044–e046, e049, e050.

### Fig. 4

```bash
UL_LINEAR_V2=1 python -B figures/make_kasi_figure.py
```

- **Reads:** `crossover_sqrt_full_v2_5fold.csv`, `kasi/crossover_g00_full_v2_5fold.csv`, `kasi/amplitude_v2.json`,
  `flux_matched_pair_5fold_v2_summary.json`, `kasi/flux_matched_independent_g05_5fold_v2.json`,
  `kasi/crb_g01_v2.json`, `kasi/independent_g05_fm/e047/` and `e048/` (`dl_fold{0-4}.npz`).
- **Writes:** `figK_second_configuration_v2.png`.
- **Needs:** steps 4, 5, 7 and 8; the networks of step 4, and e041, e042, e043, e047, e048.

### Table 1

Values from `flux_matched_pair_5fold_v2.md`; photons per frame N(m) as computed by `figures/photon_axis.py`. Step 4
writes the file:

```bash
python -B analysis/verify_flux_matched_pair.py --gpu 0 --folds 0,1,2,3,4 --levels 3,4.5,6,9,10 --out flux_matched_pair_5fold
python -B linear/recompute_linear_table1.py --compute
python -B linear/recompute_linear_table1.py --merge
```

- **Reads:** `flux_matched_pair_5fold.json` and `flux_matched_pair_5fold_summary.json` (the networks on the shared
  noisy frames, from `analysis/verify_flux_matched_pair.py`); `table1_v2_scores.json` (the linear fits scored on the
  same frames, from `--compute`).
- **Writes:** `flux_matched_pair_5fold_v2.md`, `.json` and `_summary.json` (from `--merge`).
- **Needs:** steps 1–3; e021, e044–e046, e049, e050.

## Supplementary figures

### Supplementary Fig. S1

Run the notebook without `UL_LINEAR_V2`. The script writes the numbers of the legend.

```bash
jupyter nbconvert --to notebook --execute --inplace notebooks/figA1_psf_geometry.ipynb
python -B analysis/run_psf_geometry_viz.py
```

- **Reads:** `data/primary/raw_cam.npy` and `mask.npy`.
- **Writes:** `psf_geometry.png` (the notebook); `psf_geometry.md` and `psf_geometry_viz.png` (the script).
- **Needs:** step 1; no trained network.

### Supplementary Fig. S2

```bash
UL_LINEAR_V2=1 jupyter nbconvert --to notebook --execute --inplace notebooks/fig5_crossover.ipynb
```

- **Reads:** `_v2_view/crossover_sqrt_confirm.csv`, `_v2_view/crossover_sqrt_full.csv`,
  `_v2_view/flux_matched_pair_5fold_summary.json`.
- **Writes:** `_v2_view/crossover_sqrt_confirm.png`; also `_v2_view/crossover_sqrt_full.png`, which is not printed.
- **Needs:** steps 4, 5 and 10; e021, and the networks of step 4.

### Supplementary Fig. S3

```bash
UL_LINEAR_V2=1 python -B figures/make_cand_fig_flux_error.py --out results/cand_fig_flux_error_v2.png --numbers results/cand_fig_flux_error_v2_numbers.md
```

- **Reads:** `kasi/flux_mismatch_g05_v2_5fold.json`, `audit/norm_mismatch_v2_5fold.json`.
- **Writes:** `cand_fig_flux_error_v2.png`, `cand_fig_flux_error_v2_numbers.md`. Without `--out` and `--numbers` the
  files are named without `_v2`.
- **Needs:** step 8 (8c, the flux-error check); e041, e047, e048.

### Supplementary Fig. S4

```bash
python -B figures/make_cand_fig_finetune.py
```

- **Reads:** `finetune/e021-f00_ft_m{3,6}_*/`, `runs/e044-f00-*/`, `runs/e045-f00-*/` (`metrics/run/metrics.csv`,
  `resolved_config.yaml`, `summary.json`).
- **Writes:** `cand_fig_finetune.png`, `cand_fig_finetune_numbers.md`.
- **Needs:** step 2: the fine-tuning runs ([docs/training.md](training.md#fine-tuning-runs)), e044-f00 and
  e045-f00.

### Supplementary Fig. S5

```bash
UL_LINEAR_V2=1 jupyter nbconvert --to notebook --execute --inplace notebooks/figS1_norm_diagnostic.ipynb
```

- **Reads:** `_v2_view/norm_diagnostic.csv`, `_v2_view/norm_diagnostic_xover.csv`.
- **Writes:** `_v2_view/norm_diagnostic.png`.
- **Needs:** steps 6 and 10; e021.

### Supplementary Fig. S6

```bash
UL_LINEAR_V2=1 jupyter nbconvert --to notebook --execute --inplace notebooks/fig2_permode.ipynb
```

- **Reads:** `_v2_view/permode_matched.json`, `_v2_view/fold_spread.json`, `_v2_view/sign_diagnostic_e021.json`,
  `_v2_view/permode_matched_signcheck_orig.json`.
- **Writes:** `_v2_view/fig2_permode_parity.png`.
- **Needs:** steps 6 and 10; e021.

### Supplementary Fig. S7

```bash
UL_LINEAR_V2=1 jupyter nbconvert --to notebook --execute --inplace notebooks/fig3_noise_scaling.ipynb
```

- **Reads:** `_v2_view/crossover_sqrt_full.csv`, `runs/e021-f0*/noise_sweep/`.
- **Writes:** `_v2_view/fig3_noise_scaling.png`.
- **Needs:** steps 2, 5 and 10; e021.

## Supplementary tables

### Supplementary Table S1

Values printed to the terminal by `analysis/summarise_tables.py`.

```bash
python -B analysis/summarise_tables.py
```

- **Reads:** `leaderboard.csv` (columns `epochs_run` and `wall_clock_sec`).
- **Needs:** step 2; all 31 conditions.

### Supplementary Table S2

Values from `stats_pass.md`: the section "Paired vs anchor e021", and the per-condition table for the errors.

```bash
python -B analysis/run_stats.py
```

- **Reads:** `leaderboard.csv`.
- **Writes:** `stats_pass.md`, `stats_pass.json`.
- **Needs:** step 2 (the command is part of step 6); e021 and the 17 variants.

### Supplementary Table S3

Values from `linear_matched_sqrt_v2.md`, `linear_matched_log1p_v2.md` and `linear_matched_raw_v2.md` (step 5).

```bash
for f in sqrt log1p raw; do python -B linear/run_linear_matched_fit.py --v2 --features $f --levels 0,3,5.5,10 --out results/linear_matched_${f}_v2; done
```

- **Reads:** fits, data.
- **Writes:** the three `.md` files and their `.json`.
- **Needs:** steps 1 and 3; no trained network.

### Supplementary Table S4

Values from `flux_matched_pair_5fold_v2.md`, with the commands, inputs and networks of [Table 1](#table-1).

### Supplementary Table S5

Values from `crossover_sqrt_full_v2_5fold.csv` (F-linear mean and s.d., R-network mean; per-fold F-linear in
`crossover_sqrt_full_v2_5fold_linear.csv`); R-network s.d. from `analysis/summarise_tables.py`.

```bash
python -B linear/run_crossover_scan.py --v2 --folds 5 --features sqrt --out results/crossover_sqrt_full_v2_5fold
python -B analysis/summarise_tables.py
```

- **Reads:** fits, data, `runs/e021-f0*/noise_sweep/`.
- **Writes:** `crossover_sqrt_full_v2_5fold.csv`, `_linear.csv`, `.md`, `.png`.
- **Needs:** steps 1–3 (the scan is part of step 5); e021.

### Supplementary Table S6

Values from `kasi/flux_mismatch_g05_v2_5fold.md` and `audit/norm_mismatch_v2_5fold.json`.

```bash
python -B analysis/combine_flux_mismatch_5fold.py
```

- **Reads:** `kasi/flux_mismatch_g05_v2_f{0-4}.json`, `kasi/flux_mismatch_g05_v2.json`,
  `audit/norm_mismatch_v2.json`, `audit/norm_mismatch_v2_f{1-4}.json`.
- **Writes:** `kasi/flux_mismatch_g05_v2_5fold.md` and `.json`, `audit/norm_mismatch_v2_5fold.json`.
- **Needs:** steps 1–3, and step 8c, which writes the inputs; e041, e047, e048.

### Supplementary Table S7

Values from `cand_fig_finetune_numbers.md`, with the command, inputs and runs of
[Supplementary Fig. S4](#supplementary-fig-s4).

### Supplementary Table S8

Values from `cand_fig_composition_v2_numbers.md`, with the command and inputs of [Fig. 3](#fig-3). r/R, cos θ and
s\* are the `per_cell` entries `norm_ratio`, `cos_theta` and `s_star` of `norm_diagnostic_v2_linear.json` (F-linear)
and of `norm_diagnostic_e0NN.json` (F-networks).

- **Needs:** step 6; as Fig. 3.

### Supplementary Table S9

Values from the `per_cell` entries `dl@m` of `norm_diagnostic.json` (R-network) and `linear@m` of
`norm_diagnostic_v2_linear.json` (F-linear), which the notebook `figS1_norm_diagnostic` also prints. The ± on the
angular-error ratio comes from `analysis/summarise_tables.py`.

```bash
python -B analysis/summarise_tables.py
```

- **Reads:** the two files and `fold_spread_v2.json`.
- **Needs:** step 6; e021.

### Supplementary Table S10

Values from `fold_spread_v2.md` (primary dataset) and `kasi/fold_spread_g00_v2.md` (secondary dataset) for the
premiums; "even − odd" and its ranges from `analysis/summarise_tables.py`.

```bash
python -B analysis/run_fold_spread.py --v2 --gpu 0 --out results/fold_spread_v2
python -B analysis/run_fold_spread.py --v2 --gpu 0 --data-dir data_kasi/g00 --exp e041 --out results/kasi/fold_spread_g00_v2
python -B analysis/summarise_tables.py
```

- **Reads:** `fold_spread_v2.json`, `kasi/fold_spread_g00_v2.json`.
- **Needs:** steps 6 and 7; e021, e041.

### Supplementary Table S11

Values from the section "Sign agreement by radial-order parity" of `permode_matched_v2.md` and
`kasi/permode_matched_g00_v2.md`.

```bash
python -B analysis/run_permode_matched.py --v2 --levels 0,6,10 --dl-json results/sign_diagnostic_e021.json --out results/permode_matched_v2
python -B analysis/run_permode_matched.py --v2 --levels 0,6,8,10 --data-dir data_kasi/g00 --dl-json results/sign_diagnostic_e041.json --out results/kasi/permode_matched_g00_v2
```

- **Reads:** `sign_diagnostic_e021.json`, `sign_diagnostic_e041.json` (from `analysis/run_sign_diagnostic.py`,
  steps 6 and 7), fits, data.
- **Writes:** the two `.md` files and their `.json`.
- **Needs:** steps 6 and 7; e021, e041.

### Supplementary Table S12

F-linear columns from `linear71_5fold_summary.md`; R-network columns from `analysis/summarise_tables.py`.

```bash
python -B linear/summarise_linear71_5fold.py
python -B analysis/summarise_tables.py
```

- **Reads:** `crossover_sqrt_full_v2.csv`, `crossover_sqrt_full_v2_5fold.csv`, `kasi/crossover_g00_full_v2.csv`,
  `kasi/crossover_g00_full_v2_5fold.csv` (and their `_linear.csv`), `runs/e021-f0*/noise_sweep/` and
  `runs/e041-f0*/noise_sweep/`. `linear/summarise_linear71_5fold.py` also counts the fits in `linear_v2_fits/` and
  their fitting time.
- **Writes:** `linear71_5fold_summary.md` and `.json`.
- **Needs:** steps 2, 5 and 7; e021, e041.

### Supplementary Table S13

The columns come from four places:

- R-linear: `kasi/linear_noise_curve_g00_v2.csv` (`linear/run_linear_noise_curve.py --v2`, step 7);
- F-linear: `kasi/crossover_g00_table_v2.csv` and its `_linear.csv` (`linear/run_crossover_scan.py --v2`, step 7);
- R-network mean ± s.d. over the five `runs/e041-f0*/noise_sweep/` files: `analysis/summarise_tables.py`;
- the crossings: `kasi/crossover_g00_full_v2_5fold.md`, and "CV per fold" in `kasi/independent_g05_v2.md` (step 8a).

```bash
python -B analysis/summarise_tables.py
```

- **Reads:** fits, data, and the files above.
- **Needs:** steps 2, 7 and 8; e041.

### Supplementary Table S14

Independent set: values from `kasi/flux_matched_independent_g05_5fold_v2.md` (`analysis/combine_fm_independent.py`,
step 8b). Test set: values from `test3_2026-11-27/summary.md`, `cv_agreement.md` (and `.json`) and `noise_draws.md`
(`analysis/run_test3.py` and `analysis/summarise_test3_cv.py`, step 9).

- **Reads:** the per-frame errors of every estimator on both sets.
- **Writes:** the files named above.
- **Needs:** steps 8 and 9; e041, e047, e048.

### Supplementary Table S15

Values from `kasi/crb_g01_v2.md`; the F-networks' ratios to the bound from
`kasi/flux_matched_independent_g05_5fold_v2.md`. Both are written in step 8b:

```bash
python -B analysis/run_kasi_crb.py --ind results/kasi/independent_g05_v2 --permode results/kasi/permode_matched_g00_v2.json --out results/kasi/crb_g01_v2
python -B analysis/combine_fm_independent.py --lin-dir results/kasi/independent_g05_v2 --crb results/kasi/crb_g01_v2.json --out results/kasi/flux_matched_independent_g05_5fold_v2
```

- **Reads:** `data/secondary/01_mode_sensitivity/`, `data/secondary/00_gui_baseline_20nm/coefficients_opd_m.fits`,
  `data_kasi/g00/`, `kasi/independent_g05_v2/`, `kasi/permode_matched_g00_v2.json`.
- **Writes:** `kasi/crb_g01_v2.md`, `.json` and `.png`.
- **Needs:** steps 1, 7 and 8; e041, e047, e048.

### Supplementary Table S16

Values from `read_noise_check_v2.md`.

```bash
python -B analysis/verify_read_noise.py --v2 --gpu 0 --out results/read_noise_check_v2
```

- **Reads:** the fold-0 checkpoints of e051–e053, e044–e046 and e021; data. The script makes its own fits.
- **Writes:** `read_noise_check_v2.md` and `.json`.
- **Needs:** steps 1 and 2 (the command is part of step 6); fold 0 of e021, e044–e046 and e051–e053.

### Supplementary Table S17

Linear reconstructors: values from `noisefree_v2.json` (full precision) and `noisefree_v2.md`. R-network: the
noise-free error of e021, column "clean e1" of `stats_pass.md` (also the `per_cell` entry `dl@0` of
`norm_diagnostic.json`).

```bash
python -B linear/run_linear_v2_noisefree.py
```

- **Reads:** fits, data.
- **Writes:** `noisefree_v2.md` and `.json`.
- **Needs:** steps 5 and 6; e021.

## Values checked by `analysis/summarise_tables.py`

Some printed values were computed by hand from result files: Supplementary Table S1, the R-network s.d. of Table S5,
the ± on the angular-error ratio of Table S9, "even − odd" and its ranges in Table S10, and the R-network columns of
Tables S12 and S13.

`python -B analysis/summarise_tables.py` recomputes them from the result files and prints each next to the printed
value, with "match" or "DIFFERS"; it exits with status 0 only when every value matches. On the authors' result files
all 100 values and checks match. With retrained networks the network values will differ.

---

Previous: [Analyses in order](reproduce.md) · Back to the [README](../README.md)
