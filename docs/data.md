[README](../README.md) · [Setup](setup.md) · **Data** · [Training](training.md) ·
[Configuration](experiments_schema.md) · [Linear](linear.md) · [Analyses](reproduce.md) · [Figures and tables](figures_and_tables.md)

# Data

This page describes the datasets of the paper, where to put their files, and how `prepare_data.py` converts them into
the arrays the code reads. The terms (primary dataset, secondary dataset, independent set, test set, 10–40 nm and
0.625–160 nm frames) are defined in the [README](../README.md#terms).

On this page:

- [Obtaining the data](#obtaining-the-data)
- [The datasets and how they relate](#the-datasets-and-how-they-relate)
- [Where to put the files](#where-to-put-the-files)
- [Preparing the arrays](#preparing-the-arrays)
- [What each output holds](#what-each-output-holds)
- [Checking the arrays](#checking-the-arrays)

## Obtaining the data

The data are published on Zenodo under the Creative Commons Attribution 4.0 licence, in three records. They are not
covered by the licence of this repository.

| Record | DOI | Content | Size |
|---|---|---|---|
| Primary dataset | [10.5281/zenodo.25037674](https://doi.org/10.5281/zenodo.25037674) | the two FITS cubes | 2.6 GB |
| Secondary dataset | [10.5281/zenodo.25038744](https://doi.org/10.5281/zenodo.25038744) | groups 00, 01 and 05 of the secondary dataset and the test set, as tar parts, and the delivery's top-level files | 15.7 GB |
| Frames of the amplitude comparison | [10.5281/zenodo.25038746](https://doi.org/10.5281/zenodo.25038746) | groups 02, 03 and 04 of the secondary dataset, as tar parts | 26.3 GB |

Each record has a README that lists its files, and a `SHA256SUMS` file. The groups are split into tar parts of about
1 GB (`<group>_part01.tar`, `<group>_part02.tar`, ...). Each part holds whole files of one group and extracts on its
own, and together the parts restore the group's folder.

Download every file of the three records, for example with this shell function, and check the checksums (Zenodo may
refuse a request that names no client, hence `-A`):

```bash
download() {   # download <record id> <folder>
  mkdir -p "$2" && curl -s -A darkhole-wfe-estimation "https://zenodo.org/api/records/$1" |
    python -c "import json, sys; [print(f['links']['self']) for f in json.load(sys.stdin)['files']]" |
    while read -r url; do name=${url%/content}; curl -L -A darkhole-wfe-estimation -o "$2/${name##*/}" "$url"; done
}
download 25037674 zenodo/primary
download 25038744 zenodo/secondary
download 25038746 zenodo/amplitude
for d in zenodo/primary zenodo/secondary zenodo/amplitude; do (cd $d && sha256sum -c SHA256SUMS); done
```

Then put the files where the code expects them ([below](#where-to-put-the-files)):

```bash
mkdir -p data/primary data/secondary data/testset
cp zenodo/primary/*.fits data/primary/
for f in zenodo/secondary/*_part*.tar zenodo/amplitude/*_part*.tar; do
  case $f in
    */testset_*) tar -xf "$f" -C data/testset ;;
    *)           tar -xf "$f" -C data/secondary ;;
  esac
done
(cd zenodo/secondary && cp pupil_basis.fits baseline.fits references.fits jacobian.fits \
   source_coefficients_opd_m.fits zernike_convention.csv manifest.json ../../data/secondary/)
```

The `zenodo/` folder can be deleted afterwards.

## The datasets and how they relate

| Delivered folder | Content | Frames | Image size | Prepared as |
|---|---|---|---|---|
| `data/primary/` | the primary dataset: noise-free coronagraphic images and wavefront-error maps | 10,000 | 180 × 180 | `data/primary/*.npy` |
| `data/secondary/00_gui_baseline_20nm/` | the secondary dataset, at 20 nm RMS | 10,000 | 144 × 144 | `data_kasi/g00/` |
| `data/secondary/01_mode_sensitivity/` | response images: each of the 30 delivered modes (Noll j = 4–33) moved by ±1 nm at 100 working points | | | read directly |
| `data/secondary/02_rms_10_40/` | the 10–40 nm frames | 10,000 | 144 × 144 | `data_kasi/g02/` |
| `data/secondary/03_rms_validation/` | frames at eight fixed RMS levels (test frames of the [amplitude comparison](../README.md#terms)) | 8,000 | 144 × 144 | `data_kasi/g03/` |
| `data/secondary/04_rms_training/` | the 0.625–160 nm frames | 20,000 | 144 × 144 | `data_kasi/g04/` |
| `data/secondary/05_new_20nm/` | the independent set | 2,000 | 144 × 144 | `data_kasi/g05/` |
| `data/testset/` | the test set: 180 × 180 images and their central 144 × 144 pixels | 2,000 | 180 × 180, 144 × 144 | `data_kasi/t3_180/`, `data_kasi/t3_144/` |

How the datasets relate:

- **Primary and secondary dataset.** Frame k of the secondary dataset has the wavefront direction of frame k of the
  primary dataset, renormalised to 20 nm RMS: `analysis/check_mode_ranges.py` finds a cosine of 1.000000 between the
  two coefficient vectors of frame k, at its minimum over the 10,000 frames. The same fold split is applied to both
  datasets.
- **Modes of the secondary dataset.** Its wavefronts contain the 30 modes j = 4–33 only.
  `data_prep/build_kasi_g00.py` renders its target maps on the 33-mode basis of the code (j = 4–36), with the
  coefficients of j = 34–36 set to zero.
- **The 0.625–160 nm frames.** Each of the 10,000 wavefront directions of the secondary dataset occurs in two frames;
  training on these frames keeps the frames of one direction in one fold
  ([docs/experiments_schema.md](experiments_schema.md#columns-of-experimentscsv), column `fold_groups_file`).
- **Independent set and test set.** No estimator saw these frames during fitting, training or selection. They check
  the results of the secondary dataset ([docs/reproduce.md](reproduce.md#order-of-the-analyses), steps 8 and 9).

## Where to put the files

```text
data/
├── primary/
│   ├── darkhole_psf_raw_cube_10000.fits      noise-free coronagraphic images, 10,000 × 180 × 180
│   └── random_zernike_wfe_cube_10000.fits    wavefront-error maps (m), 10,000 × 180 × 180
├── secondary/
│   ├── 00_gui_baseline_20nm/   the secondary dataset: 10,000 frames at 20 nm RMS
│   ├── 01_mode_sensitivity/    response images: each of the 30 delivered modes moved by ±1 nm at 100 working points
│   ├── 02_rms_10_40/           the 10–40 nm frames
│   ├── 03_rms_validation/      frames at eight fixed RMS levels (test frames of the amplitude comparison)
│   ├── 04_rms_training/        the 0.625–160 nm frames
│   ├── 05_new_20nm/            the independent set: 2,000 frames
│   ├── baseline.fits  jacobian.fits  manifest.json  pupil_basis.fits
│   └── references.fits  source_coefficients_opd_m.fits  zernike_convention.csv
└── testset/
    ├── 01_psf_180/01_psf_180/            the test set: 2,000 frames, 180 × 180 images
    └── 02_psf_144_crop/02_psf_144_crop/  their central 144 × 144 pixels
```

Each group folder of the secondary dataset and of the test set holds `samples_*.fits`, `coefficients_opd_m.fits` and
`samples.csv`. The `.gitignore` of the repository keeps `data/` and `data_kasi/` out of git.

## Preparing the arrays

Run from the repository root:

```bash
python -B prepare_data.py all          # = primary, secondary, testset, check
python -B prepare_data.py primary      # one step at a time ...
python -B prepare_data.py secondary
python -B prepare_data.py testset      # needs data_kasi/g00/ and data_kasi/g05/ from the secondary step
python -B prepare_data.py check        # repeat the comparison with the arrays used for the paper
```

| Step | Runs | Writes |
|---|---|---|
| `primary` | `prepare_data.py` itself | `data/primary/raw_cam.npy`, `raw_mir.npy`, `mask.npy`, `sample_raw_cam.npy`, `sample_raw_mir.npy` |
| `secondary` | `data_prep/build_kasi_g00.py` for the groups 00, 02, 03, 04 and 05 | `data_kasi/g00/`, `g02/`, `g03/`, `g04/`, `g05/` |
| `testset` | `data_prep/build_test3.py` | `data_kasi/t3_144/`, `data_kasi/t3_180/` |
| `check` | `prepare_data.py` itself | nothing; prints one line per array |

`data_prep/verify_kasi_content.py` is an optional further check of the secondary dataset's files against their stated
content and against the primary dataset; it writes `data_prep/kasi_verify/content_check.json`.

```bash
python -B data_prep/verify_kasi_content.py
```

## What each output holds

- **`data/primary/`:** `raw_cam.npy` (the noise-free images) and `raw_mir.npy` (the wavefront-error maps in metres),
  float32, 10,000 × 180 × 180; `mask.npy`, the pupil, `binary_fill_holes(mean(raw_mir) != 0)`, 25,448 pixels;
  `sample_raw_cam.npy` and `sample_raw_mir.npy`, the first ten frames, used by `run_benchmark.py --smoke` and
  `tests/verify_parity.py`.
- **`data_kasi/g00/` to `g05/`:** images, target maps re-rendered on the 144 × 144 grid from the delivered Zernike
  coefficients, pupil mask, coefficients, source indices and `build_meta.json`. The frames per folder are in the
  table [above](#the-datasets-and-how-they-relate); the file names, and the conditions that train on each folder, are
  in [docs/experiments_schema.md](experiments_schema.md#data-folders).
- **`data_kasi/t3_144/` and `t3_180/`:** the test set as arrays, on the 144 × 144 and the 180 × 180 grid.
- **Read directly, not converted:** group 01 (the response images) and the file `03_rms_validation/samples.csv` are
  read from `data/secondary/` by `analysis/run_kasi_crb.py` and `analysis/run_kasi_amplitude.py`.

The docstrings of `data_prep/build_kasi_g00.py` and `data_prep/build_test3.py` describe how the targets are rendered.

## Checking the arrays

`python -B prepare_data.py check` hashes the 40 prepared arrays listed in `data_prep/data_checksums.json` (dtype,
shape and bytes) and compares them with the hashes of the arrays used for the paper. It prints `ok`, `DIFFERS` or
`MISSING` for each array, and exits with status 1 if any array is missing or differs.

---

Previous: [Setup](setup.md) · Next: [Training the networks](training.md)
