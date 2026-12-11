# darkhole-wfe-estimation

Code that estimates the wavefront error of a coronagraphic instrument from one noisy image of its dark hole, with a
convolutional network and with a linear reconstructor, and compares the two.

> W. Jo, J. Lee, J.-H. Baek and K. Ahn (Korea Astronomy and Space Science Institute), "Deep-learning wavefront
> estimation in photon-limited coronagraphic imaging: effect of fitting to the photon flux on the comparison with
> linear reconstruction", submitted to *Scientific Reports*.

[![Licence: Apache-2.0](https://img.shields.io/badge/licence-Apache--2.0-blue.svg)](LICENSE)
![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)

The network is a U-Net++ decoder on an EfficientNetV2-S encoder that predicts the wavefront-error map pixel by pixel.
The linear reconstructor takes principal components of the image and applies ridge regression to predict the
coefficients of 33 Zernike modes (Noll j = 4–36).

Each noise-free simulated frame is scaled to the photon count of a stellar magnitude m between 3 and 10
(2.5 × 10⁶ to 3.9 × 10³ photons per frame) and Poisson-sampled. Each estimator is fitted either at the flux of the
frames it is scored on (F-network, F-linear) or once over the whole range (R-network, R-linear); see [Terms](#terms).

**Contents:** [What is here](#what-is-here-and-what-is-not) · [Quick start](#quick-start) ·
[Documentation](#documentation) · [Repository layout](#repository-layout) ·
[Reproducing the paper](#reproducing-the-paper) · [Terms](#terms) · [Licence](#licence) · [Citation](#citation)

## What is here, and what is not

- **Here: the code.** The training harness, the linear reconstructor, the analysis scripts, the figure scripts and
  notebooks, and the tests.
- **Not here: the datasets.** They are published on Zenodo in three records: the primary dataset
  (https://doi.org/10.5281/zenodo.25037674); the secondary dataset with its independent set and test set, and the
  response images (https://doi.org/10.5281/zenodo.25038744); and the 10–40 nm frames, the frames at eight RMS levels
  and the 0.625–160 nm frames (https://doi.org/10.5281/zenodo.25038746); see [docs/data.md](docs/data.md#obtaining-the-data).
- **Not here: trained network weights.** Every result that needs a network requires training it again
  ([docs/training.md](docs/training.md)).
- **Not here: result files.** `results/` holds only `.gitkeep`. The training and analysis commands write into it, and
  every figure and table is drawn from the files they write.

## Quick start

Run every command from the repository root. The `-B` in `python -B` only stops Python from writing `.pyc` files and
can be left out.

### 1. Install

Python 3.12 is required, and training needs a CUDA GPU; [docs/setup.md](docs/setup.md) gives the reasons and the
other requirements, such as the typeface of the figures.

```bash
git clone https://github.com/merchen911/darkhole-wfe-estimation.git
cd darkhole-wfe-estimation
python3.12 -m venv .venv && . .venv/bin/activate
pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
```

### 2. Data

Download the three Zenodo records and put their files under `data/primary/`, `data/secondary/` and `data/testset/`
([docs/data.md](docs/data.md#obtaining-the-data) gives the commands), then convert them into the arrays the code reads:

```bash
python -B prepare_data.py all      # primary, secondary, testset, then check against data_prep/data_checksums.json
```

### 3. Check the installation

[docs/setup.md](docs/setup.md#checking-the-installation) lists every test and what a pass looks like.

```bash
python -B tests/test_config_types.py     # no data needed
python -B tests/test_losses_extra.py     # no data needed
python -B tests/verify_parity.py         # needs data/primary/
python -B run_benchmark.py --smoke       # trains one small network for one epoch on ten frames of data/primary/
```

### 4. Reproduce one figure (no training needed)

Supplementary Fig. S1 needs only the primary dataset (`python -B prepare_data.py primary` is enough) and the typeface
of the figures ([docs/setup.md](docs/setup.md#typeface-for-the-figures)):

```bash
jupyter nbconvert --to notebook --execute --inplace notebooks/figA1_psf_geometry.ipynb   # results/psf_geometry.png
python -B analysis/run_psf_geometry_viz.py                                               # legend numbers: results/psf_geometry.md
```

Supplementary Table S3 needs only linear fits. Every other figure and table needs trained networks; the index of
[docs/figures_and_tables.md](docs/figures_and_tables.md#index) lists which ones each item needs.

## Documentation

The pages in reading order:

| Page | What it covers |
|---|---|
| [docs/setup.md](docs/setup.md) | Python version, packages, GPU, typeface, disk space, checking the installation, third-party licences |
| [docs/data.md](docs/data.md) | the datasets and how they relate, where to put the files, `prepare_data.py` |
| [docs/training.md](docs/training.md) | the training conditions and recipe, commands, what a run writes, the fine-tuning runs |
| [docs/experiments_schema.md](docs/experiments_schema.md) | configuration reference: every column of `experiments.csv` and every key of `base.yaml` |
| [docs/linear.md](docs/linear.md) | linear recipe v2, the fit cache, the fitting commands, the linear-recipe flag |
| [docs/reproduce.md](docs/reproduce.md) | the analyses in order (steps 1–11), the `results/` folder, messages you will see |
| [docs/figures_and_tables.md](docs/figures_and_tables.md) | every figure and table of the paper: its command, inputs, outputs and the trained networks it needs |

## Repository layout

```text
darkhole-wfe-estimation/
├── README.md           this page
├── run_benchmark.py    training entry point: trains the rows of experiments.csv
├── prepare_data.py     converts the data files into the arrays the code reads
├── base.yaml           default training configuration, inherited by every row of experiments.csv
├── experiments.csv     the 31 training conditions of the paper, one row each
├── requirements.txt    pinned Python packages
├── LICENSE             Apache License 2.0
├── NOTICE              notices that come with the licence
├── CITATION.cff        citation metadata
├── .gitignore          keeps data/, data_kasi/ and the contents of results/ out of git
├── ulbench/            training harness: configuration, data, noise models, training, evaluation
├── reference/          four modules of the earlier training pipeline on which ulbench/ is built
├── linear/             linear reconstructor: the recipe, the fit cache, the linear scans
├── analysis/           analyses that run networks, combine and summarise results
├── figures/            figure scripts and style; make_figure_notebooks.py writes notebooks/
├── notebooks/          five notebooks (Supplementary Figs. S1, S2, S5, S6, S7), stored without outputs
├── data_prep/          conversion of the secondary dataset and the test set; data_checksums.json
├── tests/              six test scripts and verify_parity.py
├── docs/               documentation (listed above)
└── results/            holds only .gitkeep; the training and analysis scripts write their output here
```

Two folders are created when you set up the data: `data/` (the data files) and `data_kasi/` (the arrays
`prepare_data.py` makes from the secondary dataset and the test set).

The notebook names keep the figure numbers of an earlier draft: `figA1_psf_geometry` draws Supplementary Fig. S1,
`fig5_crossover` S2, `figS1_norm_diagnostic` S5, `fig2_permode` S6 and `fig3_noise_scaling` S7.

What each script does is listed per folder: `ulbench/` and `reference/` in
[docs/training.md](docs/training.md#the-code-of-the-harness), `linear/` in
[docs/linear.md](docs/linear.md#the-scripts-in-linear), `analysis/` and `figures/` in
[docs/reproduce.md](docs/reproduce.md#the-scripts-in-analysis-and-figures).

## Reproducing the paper

Training the 143 runs of the paper took about 400 GPU hours, with one NVIDIA TITAN Xp per run
([docs/setup.md](docs/setup.md#gpu)), and their run folders take about 150 GB
([disk space](docs/setup.md#disk-space)).

The pipeline has five stages; each needs the outputs of the stages before it. The step numbers are those of
[docs/reproduce.md](docs/reproduce.md).

1. **Data (step 1):** `python -B prepare_data.py all` writes the arrays. See [docs/data.md](docs/data.md).
2. **Networks (step 2):** `run_benchmark.py` trains the 31 conditions of `experiments.csv` (143 training runs), and
   `analysis/run_finetune_flux.py` makes the fine-tuning runs. See [docs/training.md](docs/training.md).
3. **Linear fits (step 3):** `linear/linear_cache.py` fits and stores every linear reconstructor (optional in
   advance; the analyses fit what is missing). See [docs/linear.md](docs/linear.md).
4. **Analyses (steps 4–10):** the scripts of `analysis/` and `linear/` write the result files. See
   [docs/reproduce.md](docs/reproduce.md#order-of-the-analyses).
5. **Figures and tables (step 11):** the scripts of `figures/`, the notebooks and `analysis/summarise_tables.py`
   read the result files. See [docs/figures_and_tables.md](docs/figures_and_tables.md).

The main-text items and their scripts are below; [docs/figures_and_tables.md](docs/figures_and_tables.md) gives the
full command, the inputs and the trained networks of every item.

| Item | Script | Linear-recipe flag ([why](docs/linear.md#the-linear-recipe-flag)) | Output under `results/` |
|---|---|---|---|
| Fig. 1 | `figures/make_cand_fig_method.py` | `--v2` | `cand_fig_method.png`; `cand_fig_method_v2.png` with the output arguments of [the full command](docs/figures_and_tables.md#fig-1) |
| Fig. 2 | `figures/make_cand_fig_readings.py` | `UL_LINEAR_V2=1` | `cand_fig_readings_v2.png` |
| Fig. 3 | `figures/make_cand_fig_composition.py` | `UL_LINEAR_V2=1` | `cand_fig_composition_v2.png` |
| Fig. 4 | `figures/make_kasi_figure.py` | `UL_LINEAR_V2=1` | `figK_second_configuration_v2.png` |
| Table 1 | `linear/recompute_linear_table1.py --merge` | none (always linear recipe v2) | `flux_matched_pair_5fold_v2.md` |

## Terms

The documentation uses these terms with one meaning each.

| Term | Meaning |
|---|---|
| primary dataset | 10,000 simulated frames of 180 × 180 pixels (`data/primary/`) |
| secondary dataset | 10,000 simulated frames of 144 × 144 pixels at 20 nm RMS; frame k has the wavefront direction of frame k of the primary dataset (`data_kasi/g00/`) |
| independent set | 2,000 further frames delivered with the secondary dataset (`data_kasi/g05/`) |
| test set | 2,000 frames of 180 × 180 pixels and their central 144 × 144 pixels (`data_kasi/t3_180/`, `data_kasi/t3_144/`) |
| 10–40 nm frames, 0.625–160 nm frames | groups 02 and 04 of the secondary dataset's delivery, whose wavefront-error amplitude varies from frame to frame (`data_kasi/g02/`, `data_kasi/g04/`) |
| F-network, F-linear | network or linear reconstructor fitted at the flux of the frames it is scored on |
| R-network, R-linear | network or linear reconstructor fitted once over the whole range m = 3–10 |
| m, N(m) | stellar magnitude, and its photons per frame N(m) = 3.9 × 10¹⁰ × 10^(−0.4 m) × 10⁻³ |
| condition | one row of `experiments.csv`, with its `exp_id` `eNNN` |
| training run | one fold of a condition, with the id `eNNN-fNN` |
| fold | one of the five cross-validation folds of a 10,000-frame dataset: 8,000 training and 2,000 validation frames |
| anchor | e021, the R-network of the primary dataset, against which the 17 network variants of Supplementary Table S2 are compared |
| noise sweep | the evaluation that each training run makes after training: on its validation frames without noise and at every magnitude of its range |
| linear recipe v2 | the linear reconstructor of the paper ([docs/linear.md](docs/linear.md)); some scripts also hold an earlier recipe (v1) that no printed number uses |
| amplitude comparison | estimators fitted or trained on the secondary dataset, on the 10–40 nm frames or on the 0.625–160 nm frames, and scored on held-out wavefront directions of these frames and of frames at eight fixed RMS levels (Fig. 4) |
| flux-error check | an estimator fitted or trained at magnitude m0 and scored on frames at m0 + δ (Supplementary Fig. S3, Supplementary Table S6) |

No estimator saw the independent set or the test set during fitting, training or selection.

Names in scripts and files:

| Name | Meaning |
|---|---|
| `cand_fig_*` | figure scripts and their outputs (working name "candidate figure") |
| `kasi`, `data_kasi/` | the secondary dataset; `data_kasi/` also holds the test set |
| `g00`–`g05` | groups 00–05 of `data/secondary/`: g00 the secondary dataset, g01 the response images, g02 the 10–40 nm frames, g03 the frames at eight RMS levels, g04 the 0.625–160 nm frames, g05 the independent set |
| `t3_144`, `t3_180`, `test3` | the test set |
| `_v2` | linear recipe v2 |
| `flux_matched`, `fm` | F-network and F-linear |
| `dl` | the networks |
| `crossover`, `xover` | F-linear on a magnitude grid next to R-network, and the magnitude at which their errors cross |
| `crb` | Cramér–Rao bound |
| `_e1` (in column names such as `rmse_scaled_e1`) | computed over the pupil eroded by one pixel, the pupil of the paper's wavefront-error RMSE |
| `eNNN-fNN` | a training run: condition `eNNN`, fold `NN` |

## Licence

The code is released under the Apache License 2.0 ([LICENSE](LICENSE)); [NOTICE](NOTICE) holds the notices that come
with it. Some pretrained encoder weights and one encoder's code carry their own terms, including non-commercial
restrictions ([docs/setup.md](docs/setup.md#third-party-software-and-weights)).

## Citation

If you use this code, please cite the paper. [CITATION.cff](CITATION.cff) holds the citation metadata. The volume,
article number and DOI will be added on publication.

```bibtex
@article{Jo_darkhole_wfe,
  author  = {Jo, Wonkeun and Lee, Jiwoo and Baek, Ji-Hye and Ahn, Kyohoon},
  title   = {Deep-learning wavefront estimation in photon-limited coronagraphic imaging: effect of fitting to the
             photon flux on the comparison with linear reconstruction},
  journal = {Scientific Reports},
  year    = {2026},
  note    = {Submitted}
}
```
