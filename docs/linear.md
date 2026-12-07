[README](../README.md) · [Setup](setup.md) · [Data](data.md) · [Training](training.md) ·
[Configuration](experiments_schema.md) · **Linear** · [Analyses](reproduce.md) · [Figures and tables](figures_and_tables.md)

# The linear reconstructor

This page describes linear recipe v2, the linear reconstructor used for every linear result of the paper, the cache
in which every fit is stored, the noise draws on which the fits are scored, the commands that make the fits, and the
flag that selects linear recipe v2 in the scripts that also contain the earlier recipe. The terms (F-linear,
R-linear, fold, ...) are defined in the [README](../README.md#terms).

On this page:

- [Linear recipe v2](#linear-recipe-v2)
- [The fit cache](#the-fit-cache)
- [Noise draws used for scoring](#noise-draws-used-for-scoring)
- [Making the fits](#making-the-fits)
- [Options of `linear_cache.py`](#options-of-linear_cachepy)
- [The linear-recipe flag](#the-linear-recipe-flag)
- [The scripts in `linear/`](#the-scripts-in-linear)

## Linear recipe v2

`linear/linear_recipe.py` holds the recipe. One fit uses the training frames of a fold: 8,000 in a 10,000-frame
dataset, and 16,000 for the fits on the 0.625–160 nm frames (`amp_g04` below).

1. Four photon-noise draws of every training frame. A fit without noise (m = 0) uses one draw.
2. Principal components of the features of the first draw of all training frames.
3. The scores of all draws on these components.
4. The number of components k (250, 500, 1000, 1500, 2000, 3000, 4000, 6000 or 7999) and the ridge penalty α (21
   values from 10⁻⁵ to 10⁵, logarithmically spaced) are chosen together on a 10% inner holdout of the training
   frames. All draws of a held-out frame are held out.
5. The ridge solution is recomputed on all training frames at the chosen k and α.

The fit predicts the coefficients of the 33 Zernike modes and never sees the validation frames.

Two protocols are used:

| Protocol | Fit | Estimator |
|---|---|---|
| F | at one magnitude | F-linear |
| R | once, on frames whose magnitude is drawn uniformly in 3–10 for every frame and draw | R-linear |

The main results use three feature sets:

| Features | Map of the noisy frame I | Used for |
|---|---|---|
| `sqrt` | √I/10 | F-linear |
| `log1p` | log(1 + I)/10, the network's input | R-linear |
| `raw` | I/ΣI × 10³ | Supplementary Tables S3 and S17 |

Three scripts fit further feature maps for checks, defined in their docstrings:

- `linear/run_linear_v2_noisefree.py` (Supplementary Table S17): `rawI`, I/N0 × 10³, and `sqrtn`, √(I/ΣI · N0)/10,
  where N0 is the mean frame total of the dataset;
- `analysis/verify_read_noise.py` (Supplementary Table S16): the generalised Anscombe transform √(I + 3/8 + σ²)/10;
- `linear/run_linear_v2_audits.py`: √(I/ΣI · N(m0))/10, the normalised F-linear of the flux-error check
  (Supplementary Table S6 and Supplementary Fig. S3), and √(I/ΣI · 10⁶) for one map across the range.

## The fit cache

`linear/linear_cache.py` stores each fit as

```text
results/linear_v2_fits/<dataset>/<protocol>_<features>_<noise>_f<fold>_m<level>.npz
```

holding the affine map, the chosen k and α, and the inner-holdout error. `<dataset>` is `primary`, `g00` (the
secondary dataset), or `amp_g00`, `amp_g02`, `amp_g04` (the fits of the
[amplitude comparison](../README.md#terms)). Protocol R writes `range` as the level
(`R_log1p_photon_f<fold>_mrange.npz`).

Every script obtains its fits through this cache: it loads the fit if the file exists, and otherwise fits and saves
it. The exceptions are `analysis/run_test3.py` and `analysis/summarise_test3_cv.py`, which only load.

## Noise draws used for scoring

The validation frames are scored with one noise draw per dataset, fold and magnitude, seeded with
20261019 + round(10 m). This draw is shared by every linear fit and by the paired network evaluations (Table 1,
Supplementary Table S4, Fig. 1 and the diagnostics).

The [noise sweep](../README.md#terms) that each training run makes (the R-network values of Supplementary Tables S5,
S12 and S13 and of Figs. 2, S2 and S7) uses its own seeded draws.

The fits use fixed seeds as well. The paper's fits were made partly on CPUs and partly on GPUs.

## Making the fits

Making the fits in advance is optional: a script that needs a fit that is not in the cache fits it. The fits made
through the command line:

```bash
# primary dataset
python -B linear/linear_cache.py --dataset primary --protocol F --features sqrt  --folds 0,1,2,3,4 --levels 3:10:0.1
python -B linear/linear_cache.py --dataset primary --protocol F --features sqrt  --folds 0,1,2,3,4 --levels 0
python -B linear/linear_cache.py --dataset primary --protocol R --features log1p --folds 0,1,2,3,4
python -B linear/linear_cache.py --dataset primary --protocol F --features log1p --folds 0,1,2,3,4 --levels 0,3,5.5,10
python -B linear/linear_cache.py --dataset primary --protocol F --features raw   --folds 0,1,2,3,4 --levels 0,3,5.5,10
# secondary dataset (needs data_kasi/g00)
python -B linear/linear_cache.py --dataset g00 --protocol F --features sqrt  --folds 0,1,2,3,4 --levels 3:10:0.1
python -B linear/linear_cache.py --dataset g00 --protocol F --features sqrt  --folds 0,1,2,3,4 --levels 0
python -B linear/linear_cache.py --dataset g00 --protocol R --features log1p --folds 0,1,2,3,4
```

The other fits are made by the scripts that need them: `linear/run_linear_v2_noisefree.py`,
`analysis/verify_read_noise.py`, `linear/run_linear_v2_audits.py` and
`analysis/run_kasi_amplitude.py --phase linear --v2`.

In the authors' runs, the 284 fits of the 71-magnitude grid in folds 1–4 took 26.3 h of process time for the primary
dataset and 19.5 h for the secondary dataset, on a mix of CPUs and GPUs. `linear/summarise_linear71_5fold.py`
reports these times in `results/linear71_5fold_summary.md`.

## Options of `linear_cache.py`

| Option | Effect |
|---|---|
| `--levels` | a comma list, or `lo:hi:step` (71 magnitudes for `3:10:0.1`) |
| `--device cuda:0` | runs steps 2–5 of the fit on a GPU; the environment variable `LC_DEVICE=cuda:0` does the same for the scripts that call the cache |
| `--shard i/N` | the process takes every N-th job starting at i |
| `--score` | also logs each fit's validation error |

Parallel processes may also share one job list, because each job is claimed with a lock file `<fit>.npz.lock`. A
crashed process leaves its lock file behind: delete it before running again.

## The linear-recipe flag

Several scripts also contain the earlier recipe (v1: 500 components computed from 3,000 training frames, one noise
draw per frame), which is not used for any printed number. They select linear recipe v2 with a flag or an
environment variable; every command in this documentation sets it where it is needed.

**`--v2`:**

- `figures/make_cand_fig_method.py`
- `linear/run_crossover_scan.py`, `linear/run_linear_noise_curve.py`, `linear/run_linear_matched_fit.py`
- `analysis/run_norm_diagnostic.py`, `analysis/run_fold_spread.py`, `analysis/run_permode_matched.py`,
  `analysis/run_flux_mismatch.py`, `analysis/verify_read_noise.py`
- `analysis/run_kasi_independent.py` and `analysis/run_kasi_amplitude.py` (linear phase)

**`UL_LINEAR_V2=1`** (environment variable):

- `figures/make_cand_fig_readings.py`, `figures/make_cand_fig_composition.py`, `figures/make_kasi_figure.py`,
  `figures/make_cand_fig_flux_error.py`
- the notebooks `fig2_permode`, `fig3_noise_scaling`, `fig5_crossover` and `figS1_norm_diagnostic`, which then read
  their inputs through `results/_v2_view/`. Run `figA1_psf_geometry` without it.

**Always linear recipe v2** (no flag):

- `linear/linear_cache.py`, `linear/recompute_linear_table1.py`, `linear/run_linear_v2_noisefree.py`,
  `linear/run_linear_v2_audits.py`, `linear/summarise_linear71_5fold.py`
- `analysis/run_test3.py`, `analysis/summarise_test3_cv.py`, `analysis/combine_flux_mismatch_5fold.py`

**Linear recipe v2 through the file arguments:**

- `analysis/run_kasi_crb.py` (`--ind`, `--permode`, `--out`)
- `analysis/combine_fm_independent.py` (`--lin-dir`, `--crb`, `--out`)

## The scripts in `linear/`

| Script | Role |
|---|---|
| `linear_recipe.py` | the fitting recipe |
| `linear_cache.py` | fits and caches every linear reconstructor; command line for batch fitting |
| `run_baselines.py` | helpers shared by the linear scripts (photon noise, folds, metric); its own command line runs the earlier recipe, not used for the paper |
| `run_linear_matched_fit.py` | linear reconstructors fitted at a few magnitudes, one per feature set (Supplementary Table S3) |
| `run_linear_noise_curve.py` | R-linear error at every magnitude of the range |
| `run_crossover_scan.py` | F-linear error on a magnitude grid, next to the noise sweep of a network (`--dl-exp`, default e021) |
| `recompute_linear_table1.py` | the linear side of Table 1, and the merge with the networks' errors |
| `run_linear_v2_noisefree.py` | the fits and errors without noise (Supplementary Table S17) |
| `run_linear_v2_audits.py` | further checks: one map across the range on frames divided by their total (`--only mixed`), and the linear side of the flux-error check (`--only mismatch`) |
| `summarise_linear71_5fold.py` | F-linear on the 71-magnitude grid: fold 0 against the five-fold mean, and the fitting times (Supplementary Table S12) |

The commands that run these scripts for the paper are in [docs/reproduce.md](reproduce.md#order-of-the-analyses).

---

Previous: [Configuration reference](experiments_schema.md) · Next: [Analyses in order](reproduce.md)
