[README](../README.md) · **Setup** · [Data](data.md) · [Training](training.md) ·
[Configuration](experiments_schema.md) · [Linear](linear.md) · [Analyses](reproduce.md) · [Figures and tables](figures_and_tables.md)

# Setup

This page lists what the code needs to run (Python, packages, GPU, typeface, operating system, disk space and network
access), how to check an installation, and the licences of the third-party software and weights it uses. The short
version of the installation is in the [README](../README.md#1-install).

On this page:

- [Python version](#python-version)
- [Packages](#packages)
- [GPU](#gpu)
- [Network access for pretrained weights](#network-access-for-pretrained-weights)
- [Typeface for the figures](#typeface-for-the-figures)
- [Operating system](#operating-system)
- [Disk space](#disk-space)
- [Checking the installation](#checking-the-installation)
- [Third-party software and weights](#third-party-software-and-weights)

## Python version

Use Python 3.12. The results of the paper were produced with CPython 3.12.13 on Ubuntu 22.04 with CUDA 12.4.

- Python 3.11 is too old: the pinned numpy, scipy, pandas and astropy accept it, but `analysis/combine_fm_independent.py`
  and `figures/make_cand_fig_flux_error.py` stop with a syntax error, because they use f-string syntax introduced in
  Python 3.12.
- Python 3.13 cannot be used: the pinned torch 2.4.1 has no wheels for it.

## Packages

`requirements.txt` pins the versions used for every result. Install a CUDA build of torch first, from the PyTorch
index, then the rest:

```bash
python3.12 -m venv .venv && . .venv/bin/activate
pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
```

Keep numpy at the pinned version: the fold split and the noise draws use numpy's `default_rng`, whose streams numpy
does not guarantee across versions. Training itself is not bit-reproducible
([docs/training.md](training.md#training-is-not-bit-reproducible)).

## GPU

Training needs a CUDA GPU. Every training run of the paper used one NVIDIA TITAN Xp (12 GB) with 16-bit mixed
precision (`precision: 16-mixed` in `base.yaml`) and batch size 32.

The 143 training runs of the paper took about 400 GPU hours in total, as recorded by the harness (column
`wall_clock_sec` of `results/leaderboard.csv`), of which 215 h were for the 17 variants of Supplementary Table S2.

The linear fits run on the CPU by default and can use a GPU ([docs/linear.md](linear.md#options-of-linear_cachepy)).
The figure scripts run on the CPU.

## Network access for pretrained weights

The ImageNet-initialised encoders are downloaded from the Hugging Face Hub at the first training run; for the paper's
networks this is `timm/tf_efficientnetv2_s.in21k_ft_in1k`.

Loading a checkpoint builds the encoder with these weights again before the checkpoint's own weights are loaded. The
analysis scripts that run networks therefore also need the download cache or network access. Set `HF_HUB_OFFLINE=1`
once the weights are cached.

## Typeface for the figures

The figures use Liberation Sans (`sudo apt install fonts-liberation` on Debian and Ubuntu). `figures/figtext.py`
looks for `LiberationSans-*.ttf` in `/usr/share/fonts/truetype/liberation`; set the environment variable
`UL_FONT_DIR` to another folder that holds these files. The figure scripts stop with an error if the typeface is not
found.

## Operating system

The results were produced on Linux. The run queue of the training harness locks its files with `fcntl`, which is not
available on Windows.

## Disk space

Approximate sizes:

| What | Size |
|---|---|
| `data/primary/`: the two FITS cubes, and the arrays `prepare_data.py` makes from them | 2.6 GB + 2.6 GB |
| `data/secondary/`: the secondary dataset, as used for the paper | 37 GB |
| `data/testset/`: the test set | 2.8 GB |
| `data_kasi/`: the arrays made from the secondary dataset and the test set | 8.6 GB |
| `results/runs/`: one training run of an EfficientNetV2-S network (four checkpoints of 273 MB) | 1.1 GB |
| `results/runs/`: all 143 training runs of the paper | about 150 GB |
| `results/finetune/`: the eight fine-tuning runs of Supplementary Fig. S4 | 3.3 GB |
| `results/linear_v2_fits/`: every linear fit of the paper | 6.2 GB |

The analysis scripts read only `checkpoints/best.ckpt` of each training run.

## Checking the installation

The commands below need the arrays of the primary dataset (`python -B prepare_data.py primary`,
[docs/data.md](data.md#preparing-the-arrays)), except the two tests marked "no data needed" and the `status` command.

```bash
python -B tests/test_config_types.py                   # no data needed
python -B tests/test_losses_extra.py                   # no data needed
python -B tests/test_eval_dual_mask.py                 # needs data/primary/mask.npy
python -B tests/test_loss_mask.py                      # needs data/primary/mask.npy
python -B tests/test_zernike.py                        # needs data/primary/mask.npy and raw_mir.npy
python -B tests/test_zernike_models.py                 # needs data/primary/mask.npy
python -B tests/verify_parity.py                       # needs data/primary/sample_raw_*.npy
python -B run_benchmark.py --smoke --dry-run           # needs data/primary/sample_raw_*.npy; trains nothing
python -B run_benchmark.py --smoke                     # needs data/primary/sample_raw_*.npy; trains one tiny network
python -B run_benchmark.py status --results results/_smoke
```

What a pass looks like:

- **Test scripts:** each prints `OK` and exits with status 0. They are plain scripts with `assert` statements, not
  pytest tests (`pytest` would only import them), so run them one at a time. Run them from the repository root: they
  add the current directory to `sys.path`.
- **`tests/verify_parity.py`:** runs six checks on the sample frames on the CPU and ends with `ALL CHECKS PASSED`.
- **`--smoke`:** trains one small network (U-Net decoder, ResNet-18 encoder, random initialisation, so nothing is
  downloaded) for one epoch on the ten frames of `data/primary/sample_raw_cam.npy` and `sample_raw_mir.npy` (six for
  training, four for validation). It evaluates the network without noise and at m = 3, 3.5 and 4, and writes
  everything under `results/_smoke/`.

The smoke run uses the first GPU that `nvidia-smi` lists (GPU 0 if `nvidia-smi` finds none); the authors' smoke run
took 13.6 s on one GPU. A finished smoke run is not repeated; delete `results/_smoke/` to run it again.

A run has succeeded when the worker exits with status 0, its `summary.json` has `"status": "done"`, and the
leaderboard (`results/_smoke/leaderboard.csv` for the smoke run) has its row.

## Third-party software and weights

- The Python packages of `requirements.txt` keep their own licences, which are permissive (BSD, MIT, Apache-2.0, the
  Matplotlib licence and the MIT-CMU licence of Pillow); the exception is the MiT encoder code inside
  segmentation-models-pytorch, below.
- The EfficientNetV2-S encoder of the paper's networks is initialised from the timm weights
  `tf_efficientnetv2_s.in21k_ft_in1k` (Apache-2.0), trained on ImageNet-21k and fine-tuned on ImageNet-1k. ImageNet's
  terms of access restrict the use of its images to non-commercial research and education.
- The variants of Supplementary Table S2 with a MiT-B0 encoder (e005, e022, e018;
  [docs/experiments_schema.md](experiments_schema.md#rows-of-the-released-file)) use NVIDIA's SegFormer (MiT)
  encoder. Its code in segmentation-models-pytorch (`encoders/mix_transformer.py`) is under the NVIDIA Source Code
  License, which allows non-commercial use only. Its ImageNet weights (`smp-hub/mit_b0.imagenet`) come from NVIDIA's
  SegFormer release under a non-commercial licence.
- The other ImageNet-initialised encoders of Supplementary Table S2 are downloaded the same way, under the licences
  given on their model cards.
- No trained weights are distributed with this repository.
- The datasets are not part of this repository and are not covered by its licence ([docs/data.md](data.md)).

---

Next: [Data](data.md)
