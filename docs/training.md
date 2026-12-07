[README](../README.md) · [Setup](setup.md) · [Data](data.md) · **Training** ·
[Configuration](experiments_schema.md) · [Linear](linear.md) · [Analyses](reproduce.md) · [Figures and tables](figures_and_tables.md)

# Training the networks

This page explains how the training conditions are defined, which conditions the paper trained, how to train them,
and what each run writes. Every result that needs a network requires training it again, because no trained weights
are distributed. The terms (F-network, R-network, primary dataset, ...) are defined in the
[README](../README.md#terms).

On this page:

- [How conditions are defined](#how-conditions-are-defined)
- [The training recipe of the paper's networks](#the-training-recipe-of-the-papers-networks)
- [The 31 conditions of the paper](#the-31-conditions-of-the-paper)
- [Commands](#commands)
- [What a run writes](#what-a-run-writes)
- [Training is not bit-reproducible](#training-is-not-bit-reproducible)
- [Fine-tuning runs](#fine-tuning-runs)
- [The code of the harness](#the-code-of-the-harness)

## How conditions are defined

`base.yaml` holds the defaults. Each row of `experiments.csv` is one training condition: every non-empty cell
overrides the `base.yaml` key of the same name, and an empty cell inherits it.
[docs/experiments_schema.md](experiments_schema.md) describes every column and every key.

The model defaults of `base.yaml` (MAnet decoder, EfficientNetV2-M encoder with random initialisation, batch size 64)
are not the paper's settings. Every released row sets the decoder and the encoder explicitly, with
`encoder_weights=imagenet` and `batch_size=32`. The columns that differ between rows are:

| Column | What it selects |
|---|---|
| `encoder_type` | the decoder: `unet`, `unet++`, `segformer`, or the coefficient outputs `zernike_coeff` and `zernike_joint` |
| `encoder_name` | the encoder |
| `loss` | the training loss |
| `litmodule` | the training module ([litmodule](experiments_schema.md#litmodule)) |
| `loss_mask`, `lambda_coeff` | the loss over the eroded pupil only (`true`); the weight of the Zernike penalty |
| `noise_model` | the noise added to the noise-free frames |
| `min_sm`, `max_sm` | the magnitude range drawn for every training frame; equal values train an F-network |
| `sm_step` | the step of the noise sweep after training |
| `data_dir`, `photon_ref_sum`, `fold_groups_file` | the data folder, the fixed photon conversion, the grouping of frames into folds |

With `n_folds: 5` (`base.yaml`) a row becomes five training runs, `<exp>-f00` to `<exp>-f04`, one for each fold of a
single permutation of the frames with seed 42. In a 10,000-frame dataset that gives 8,000 training and 2,000
validation frames per fold, and every frame is validated once. The linear reconstructor uses the same folds.

The runner never edits `experiments.csv`. It reads the `status` column only to skip rows marked `skip`, and keeps the
state of every run in `results/ledger.csv`.

## The training recipe of the paper's networks

The training recipe of the paper's networks (rows such as `e021`):

| Element | Setting |
|---|---|
| network | U-Net++ decoder, EfficientNetV2-S encoder initialised from ImageNet weights |
| input | log(1 + I)/10, reflect-padded from 180 to 192 pixels (144 to 160 in the secondary dataset) |
| target | the wavefront-error map divided by 2 × 10⁻⁷ m |
| loss | mean squared error over the pupil eroded by one pixel |
| optimisation | AdamW, learning rate 10⁻³, weight decay 10⁻⁴, batch size 32, gradient-norm clipping at 1.0, 16-bit mixed precision |
| schedule | learning rate halved whenever the validation loss has not improved for more than five epochs |
| stopping | after ten epochs without improvement, or after 500 epochs; the checkpoint with the lowest validation loss is kept |

After training, each run is evaluated on its validation frames without noise and at every magnitude from `min_sm` to
`max_sm` in steps of `sm_step`, with seeded noise. This evaluation is called the noise sweep.

## The 31 conditions of the paper

Fourteen conditions are the R-networks and F-networks of the paper:

| Role in the paper | exp_id | Data (`data_dir`) | Training m | Folds trained |
|---|---|---|---|---|
| R-network, primary dataset; the anchor of Supplementary Table S2 and the source of the fine-tuning runs | e021 | `data/primary` | 3–10, drawn for every frame | 5 |
| F-networks, primary dataset | e044, e049, e045, e046, e050 | `data/primary` | 3, 4.5, 6, 9, 10 | 5 |
| F-networks with photon noise and 1 e⁻ read noise (`noise_model: photon_read1`; Supplementary Table S16) | e051, e052, e053 | `data/primary` | 3, 6, 9 | fold 0 only |
| R-network, secondary dataset | e041 | `data_kasi/g00` | 3–10 | 5 |
| F-networks, secondary dataset | e047, e048 | `data_kasi/g00` | 3, 6 | 5 |
| R-network on the 10–40 nm frames (`noise_model: photon_fixed`, one fixed photon conversion `photon_ref_sum`) | e042 | `data_kasi/g02` | 3–10 | 5 |
| R-network on the 0.625–160 nm frames (`photon_fixed`; folds by wavefront direction through `fold_groups_file: source_index.npy`; noise sweep in steps of 0.5) | e043 | `data_kasi/g04` | 3–10 | 5 |

The other 17 conditions are the variants of the anchor e021 compared in Supplementary Table S2 (primary dataset,
training m = 3–10, five folds each): e017, e040, e022, e031, e039, e016, e019, e014, e030, e032, e008, e005, e015,
e036, e037, e038 and e018. What each variant changes, and the column values that make it, are listed in
[docs/experiments_schema.md](experiments_schema.md#rows-of-the-released-file). In the paper, e018 (coefficient
output, MiT-B0 encoder) is the failed run of Supplementary Table S2 (error 19.476 nm, the error of predicting zero to
within 0.01%).

## Commands

`--only` takes a comma-separated list of `exp_id` values (no spaces). `--gpus` sets the GPU pool (default: every GPU
`nvidia-smi` lists), and `--parallel N` runs up to N runs at once, one per GPU.

```bash
python -B run_benchmark.py --dry-run --only e021       # one-line summary of each fold's configuration; no data needed
python -B run_benchmark.py --once --only e021 --gpus 0 # train the five folds of e021 one after another
```

The paper's conditions, in groups:

```bash
# R-network and F-networks of the primary dataset
python -B run_benchmark.py --once --only e021,e044,e049,e045,e046,e050 --gpus 0,1,2,3 --parallel 4
# secondary dataset and the frames whose amplitude varies
python -B run_benchmark.py --once --only e041,e047,e048,e042,e043 --gpus 0,1,2,3 --parallel 4
# read noise: fold 0 only (--max-runs 1 stops after the first run, which is fold 0; keep --parallel at 1)
python -B run_benchmark.py --once --only e051 --max-runs 1 --gpus 0
python -B run_benchmark.py --once --only e052 --max-runs 1 --gpus 0
python -B run_benchmark.py --once --only e053 --max-runs 1 --gpus 0
# the 17 variants of Supplementary Table S2
python -B run_benchmark.py --once --only e017,e040,e022,e031,e039,e016,e019,e014,e030,e032,e008,e005,e015,e036,e037,e038,e018 --gpus 0,1,2,3 --parallel 4
```

Following and repeating runs:

```bash
python -B run_benchmark.py status --only e021          # state and metrics of each run
python -B run_benchmark.py --once --retry --only e021  # run again the runs that failed (an interrupted run is
                                                       # first marked failed by this call; run it a second time)
```

Without `--only`, every row of `experiments.csv` is queued: 155 training runs, 5 per condition, including folds 1–4
of e051–e053, which the paper did not train. After the `--max-runs 1` commands those four folds stay `pending` in
`results/ledger.csv`.

To train fold 0 only, as the paper did for e051–e053, keep `n_folds=5`, so that fold 0 holds the same validation
frames as in the other conditions, and stop after one run with `--max-runs 1`. With the default `--parallel 1` the
runs start in the order `f00`, `f01`, .... Setting `n_folds=1` would instead train on a 90/10 hold-out split.

## What a run writes

Each run writes one folder, `results/runs/<exp>-fNN-<YYYYmmdd-HHMMSS>/`:

| File or folder | Content |
|---|---|
| `spec.json`, `worker.log`, `resolved_config.yaml` | what the runner passes to the training process, that process's log, and the complete configuration the run used |
| `checkpoints/` | the three best epochs, `best.ckpt` and `checkpoint_manifest.json` |
| `metrics/run/metrics.csv` | the losses and the learning rate logged during training |
| `samples/val_sample_*.png` | validation samples (omitted with `--no-samples`) |
| `noise_sweep/` | `noise_sweep_per_sample.csv`, `noise_sweep_summary_by_magnitude.csv`, `noise_sweep_meta.json` |
| `summary.json` | the run's status (`done` when it succeeded) and its metrics |

The runner also writes, under `results/`:

- `ledger.csv`, the state of every run (do not edit it), and the lock file `ledger.lock`;
- `leaderboard.csv`, one row per finished run (a new run replaces the row of the same `<exp>-fNN`), and
  `leaderboard_by_condition.csv`;
- `orchestrator.log`.

Keep one set of training runs per condition: several analysis scripts average over every run folder of a condition
that they find ([docs/reproduce.md](reproduce.md#the-results-folder)).

## Training is not bit-reproducible

The photon noise of the training and validation frames is drawn anew every epoch from generators that are not seeded
(`reference/dataset.py`, `addPhotonNoise` with `rng=None`; `ulbench/datamodule.py` builds the training and validation
datasets with `seed=None`). The validation noise drives early stopping and the choice of checkpoint, and the trainer
does not request deterministic GPU kernels.

A network trained again is therefore a new sample of the same recipe, not the paper's network, and the numbers that
depend on it will differ from the printed ones. Only the noise of the scored frames (the noise sweep and every
analysis script) is seeded.

## Fine-tuning runs

The fine-tuning runs of Supplementary Fig. S4 and Supplementary Table S7 continue the training of R-network fold 0
(the newest `results/runs/e021-f00-*/checkpoints/best.ckpt`) at one magnitude. `analysis/run_finetune_flux.py` does
not use `experiments.csv` or the ledger; choose the GPU with `CUDA_VISIBLE_DEVICES`.

```bash
for m in 3 6; do
  python -B analysis/run_finetune_flux.py --mag $m --epochs 10 --lr 2e-5
  python -B analysis/run_finetune_flux.py --mag $m --epochs 10 --lr 1e-4
  python -B analysis/run_finetune_flux.py --mag $m --epochs 200 --lr 1e-4 --early-stop 10
  python -B analysis/run_finetune_flux.py --mag $m --epochs 200 --lr 3e-4 --early-stop 10 --plateau-patience 3
done
```

Each command writes `results/finetune/e021-f00_ft_m<m>_ep<epochs>_lr<lr>[_es<N>][_pp<N>]/` (`resolved_config.yaml`,
`metrics/run/metrics.csv`, `checkpoints/`, `summary.json`). The from-scratch curves of the same figure are those of
e044-f00 (m = 3) and e045-f00 (m = 6).

## The code of the harness

`run_benchmark.py` is the entry point; the harness itself is the package `ulbench/`:

| Module | Role |
|---|---|
| `cli.py` | command line |
| `orchestrator.py`, `ledger.py`, `_worker.py` | run queue and GPU scheduling |
| `config.py` | configuration |
| `registry.py` | the name registries of the swappable components (models, noise models, transforms, losses, Lightning modules) |
| `dataset.py`, `datamodule.py` | dataset and photon noise |
| `noise_base.py` | the interface of a noise model |
| `litmodule.py`, `patched_litmodule.py`, `zernike_litmodule.py` | Lightning modules |
| `trainer.py` | training |
| `evaluate.py` | the noise sweep run after training |
| `zernike.py` | the Zernike basis |
| `plots.py` | plotting |
| `refbridge.py` | the bridge to `reference/` |

`ulbench/plugins/` registers the models, noise models, losses and transforms that `experiments.csv` selects by name:
photon noise, photon noise with a fixed photon conversion, photon plus 1 e⁻ read noise, Huber and Charbonnier
losses, Zernike-coefficient outputs, SegFormer and DPT decoders. A new component is one module in `ulbench/plugins/`
that registers a factory ([docs/experiments_schema.md](experiments_schema.md#noise_model), last paragraph).

`reference/` holds four modules of the earlier training pipeline on which the harness is built:

- `model.py`: U-Net, U-Net++ and MAnet from segmentation-models-pytorch;
- `dataset.py`: photon-noise functions, with zero point 3.9 × 10¹⁰ s⁻¹ and exposure time 10⁻³ s;
- `lightning_module.py`: loss, AdamW, learning-rate schedule;
- `datamodule.py`: imported, not used.

`ulbench/refbridge.py` puts `reference/` first on `sys.path`; the environment variable `BENCH_REF_DIR` points it
elsewhere. Do not add modules named `model`, `dataset`, `datamodule` or `lightning_module` to the repository root or
to `linear/`, `analysis/` or `figures/`, which the scripts also put on `sys.path`.

---

Previous: [Data](data.md) · Next: [Configuration reference](experiments_schema.md), then [The linear reconstructor](linear.md)
