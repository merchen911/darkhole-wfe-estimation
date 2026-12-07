[README](../README.md) · [Setup](setup.md) · [Data](data.md) · [Training](training.md) ·
**Configuration** · [Linear](linear.md) · [Analyses](reproduce.md) · [Figures and tables](figures_and_tables.md)

# Configuration reference: experiments.csv and base.yaml

`experiments.csv` defines the network trainings run by `run_benchmark.py` (package `ulbench/`). One row is one
condition. **An empty cell inherits the value in `base.yaml`**: fill in only the columns you want to
change and leave the others empty.

The released file holds the 31 conditions behind the networks of the paper, all with `status=pending` (see
[Rows of the released file](#rows-of-the-released-file)). Trained weights are not distributed, so every result that
needs a network needs its row to be trained again.

On this page:

- [How a row becomes a configuration](#how-a-row-becomes-a-configuration) ([empty cells](#empty-cells),
  [cell types](#cell-types))
- [Columns of experiments.csv](#columns-of-experimentscsv) ([status](#status), [n_folds](#n_folds),
  [fold_groups_file](#fold_groups_file), [encoder_type](#encoder_type), [litmodule](#litmodule),
  [noise_model](#noise_model))
- [Data folders](#data-folders)
- [Keys of base.yaml](#keys-of-baseyaml) ([further keys read by the code](#further-keys-read-by-the-code))
- [Examples](#examples) ([training part of a row](#training-part-of-a-row))
- [Rows of the released file](#rows-of-the-released-file)

## How a row becomes a configuration

1. The configuration starts as a copy of `base.yaml` (or of the file given with `--base`).
2. Every non-empty cell overwrites the key of the same name. Any column name is accepted, and a column that
   `base.yaml` does not define adds a key. A `base.yaml` key that has no column in the released header (for example
   `model`, `mask_file` or `gradient_clip_val`) is set for one row by adding a column of that name to the header and
   leaving it empty in the other rows.
3. The cell text is converted to the key's type ([Cell types](#cell-types)).
4. Some values of `encoder_type` replace `model` and `litmodule` ([encoder_type](#encoder_type)).
5. Every planned row is validated before anything is trained: the registry names, `encoder_type`, `train_ratio`,
   `min_sm`, `max_sm`, `sm_step`, `n_folds`, `pad_to_multiple`, `pad_mode`, and, except with `--dry-run`, that
   `data_dir/cam_file` and `data_dir/mir_file` exist. One invalid row stops the run with a `ConfigError` before any
   training starts.
6. The row is expanded into training runs: one per fold if `n_folds` > 1 (`<exp_id>-f00`, `<exp_id>-f01`, ...),
   otherwise `repeats` runs (`<exp_id>-r00`, ...). Each training run trains in its own process, started in the
   repository root, and writes to `results/runs/<run id>-<YYYYMMDD-HHMMSS>/`, including `resolved_config.yaml`, the
   complete configuration it used.

Three settings are checked only when a training run starts, so `--dry-run` does not catch them: a missing
`photon_ref_sum` with `noise_model=photon_fixed`, an unusable `fold_groups_file`, and a missing `mask_file` where the
loss mask or the Zernike basis needs it. The training run then ends with status `failed`.

To see how rows resolve without training anything:

```
python -B run_benchmark.py --dry-run --only e021,e044
```

### Empty cells

- A cell that is blank, contains only spaces, or reads `nan` (any case) is empty and inherits the `base.yaml` value.
- `none`, `null` and `default` are not empty. In a text column they are values: `encoder_weights=none` means random
  initialisation, `noise_model=none` means no noise, and `default` is an alias in several registries. In a numeric
  column they are an error (`ValueError` when the file is read).
- An empty cell cannot switch off something that `base.yaml` switches on; write the value instead:
  `pad_to_multiple=1` for no padding, `gradient_clip_val=0` for no gradient clipping, `loss_mask=false`. The comments
  in `base.yaml` that say "empty disables" apply to `base.yaml` itself, not to cells of `experiments.csv`.
- `repeats` is read by the runner directly from the cell: empty means 1, but `nan` is an error.

### Cell types

| type | keys | conversion |
|---|---|---|
| integer | `seed`, `batch_size`, `num_workers`, `max_epochs`, `early_stop_patience`, `checkpoint_save_top_k`, `repeats`, `n_folds`, `fold`, `pad_to_multiple`, `mask_erode_px`, `loss_mask_erode_px`, `zernike_jmin`, `zernike_jmax`, `zernike_erode_px` | `int(float(text))`: `5.0` is read as 5, and `5.7` is truncated to 5 |
| float | `lr`, `weight_decay`, `gradient_clip_val`, `train_ratio`, `val_metric_divisor`, `min_sm`, `max_sm`, `sm_step`, `target_divisor`, `zero_mag_flux`, `exposure_time`, `photon_thresh`, `lambda_coeff`, `lambda_cons` | `float(text)` |
| boolean | `loss_mask`, `mmap`, `checkpoint_save_last`, `output_versioned` | true for `1`, `true`, `yes`, `y`, `t` (any case); any other text is false |
| text | every other key, including `data_dir`, `photon_ref_sum`, `fold_groups_file`, `precision`, `eval_max_samples` | kept as text; the code converts it to a number where it uses one |

Registry names (`model`, `litmodule`, `noise_model`, `input_transform`, `target_transform`, `loss`) are not
case-sensitive. Write `encoder_type` in lower case: the validation accepts `UNet`, but the model builder compares
`unet`, `unet++` and `manet` exactly and builds no network for `UNet`.

## Columns of experiments.csv

The released header has 34 columns, in this order. "base (x)" means that an empty cell inherits x from `base.yaml`.

| column | type | empty cell | meaning and allowed values |
|---|---|---|---|
| `exp_id` | text | `e` and the row's position, three digits (`e001` for the first row below the header) | Identifier of the condition. Must be unique in the file; a duplicate stops the run. Used in the ids of the training runs, run-folder names and `--only`. |
| `status` | text | the row is planned | Only `skip` has an effect: see [status](#status). |
| `repeats` | integer | 1 | With `n_folds` = 1, the number of training runs of the condition, with seeds `seed`, `seed`+1, .... Ignored when `n_folds` > 1, because the folds replace the repeats. Read from the cell only; a `repeats` key in `base.yaml` has no effect. |
| `n_folds` | integer | base (5) | Number of cross-validation folds; 1 for one hold-out split: see [n_folds](#n_folds). |
| `encoder_type` | text | base (`manet`) | Architecture: see [encoder_type](#encoder_type). |
| `encoder_name` | text | base (`tu-efficientnetv2_m`) | Encoder name in segmentation-models-pytorch; the prefix `tu-` selects a timm encoder. The released rows use `tu-tf_efficientnetv2_s`, `tu-tf_efficientnetv2_m`, `tu-efficientnet_b3`, `resnet34`, `resnet50` and `mit_b0`. The `base.yaml` value has no pretrained weights in timm 1.0.27, so it works only with `encoder_weights=none`. |
| `encoder_weights` | text | base (`none`) | `none`: random initialisation. `imagenet`: pretrained weights, downloaded from the Hugging Face Hub by segmentation-models-pytorch or timm the first time they are used. For `tu-` encoders the value only switches pretraining on: `imagenet` loads timm's default pretrained weights of that model (for `tf_efficientnetv2_s`: `in21k_ft_in1k`). All released rows use `imagenet`. |
| `loss` | text | base (`mse`) | Training loss: `mse`; `l1` (alias `mae`); `charbonnier`, the mean of √(d² + ε²) with ε = `charbonnier_eps` (default 1e-3); `huber` (alias `smoothl1`), with δ = `huber_delta` (default 1.0). This choice is applied by `litmodule` `bench`, `zernike` and `zernike_constraint`. With `litmodule=default` the reference module trains on MSE when `loss=mse` and on L1 for every other value, so `charbonnier` and `huber` need `litmodule=bench`. |
| `lr` | float | base (0.001) | AdamW learning rate. It is halved when `val_loss` has not improved for more than 5 epochs (ReduceLROnPlateau, patience 5; fixed in the code). |
| `weight_decay` | float | base (0.0001) | AdamW weight decay. |
| `batch_size` | integer | base (64) | Frames per batch in training, validation and evaluation. All released rows use 32. |
| `max_epochs` | integer | base (500) | Upper limit on the number of epochs; early stopping usually ends training earlier. |
| `early_stop_patience` | integer | base (10) | Training stops after this many epochs without a lower `val_loss`. The checkpoint with the lowest `val_loss` is copied to `checkpoints/best.ckpt` and evaluated. |
| `litmodule` | text | base (`default`) | Training module: see [litmodule](#litmodule). |
| `noise_model` | text | base (`photon`) | Noise applied to the noise-free frames: see [noise_model](#noise_model). |
| `min_sm` | float | base (3.0) | Brightest stellar magnitude m. In training, each frame receives a magnitude drawn uniformly between `min_sm` and `max_sm`, and a new noise draw, every time it is loaded. Must not exceed `max_sm`. |
| `max_sm` | float | base (10.0) | Faintest stellar magnitude. `min_sm` = `max_sm` trains at one magnitude (the F-networks, rows e044 to e053). |
| `sm_step` | float | base (0.1) | Step of the magnitude grid of the evaluation that follows training: the noise-free frames, then `numpy.arange(min_sm, max_sm, sm_step)`, then `max_sm`. For m = 3 to 10 in steps of 0.1 that is 71 magnitudes; with `min_sm` = `max_sm` it is the noise-free frames and that one magnitude. No effect on training. Must be > 0. |
| `input_transform` | text | base (`log1p_div10`) | Applied to the noisy frame I before the network. `log1p_div10` (alias `default`): log(1 + I)/10, used by all released rows. `identity`. `sqrt`: √max(I, 0). `anscombe` (alias `vst`): 2√(max(I, 0) + 3/8). `asinh`: asinh(I / `asinh_scale`), default scale 1. `zscore` (alias `standardize`): (I − mean)/(std + `zscore_eps`) per frame, clipped to ±`zscore_clip` (defaults 1e-8 and 20; `zscore_clip=0` switches the clipping off). |
| `target_transform` | text | base (`div`) | Applied to the wavefront-error map (in metres) to make the training target. `div` (aliases `default`, `div_2e-7`) divides by `target_divisor`, which defaults to `val_metric_divisor` (2e-7). No other target transform is registered. |
| `cam_file` | text | base (`raw_cam.npy`) | Input array in `data_dir`: the noise-free coronagraphic images, shape (N, H, W). `run_benchmark.py --smoke` ignores `experiments.csv` and uses `sample_raw_cam.npy` and `sample_raw_mir.npy` (the first ten frames, written by `prepare_data.py primary`). |
| `mir_file` | text | base (`raw_mir.npy`) | Target array in `data_dir`: the wavefront-error maps in metres, of the same shape as `cam_file`. |
| `train_ratio` | float | base (0.9) | Training fraction of the hold-out split: the first int(N × `train_ratio`) frames of a permutation seeded with `seed` are trained on, the rest validated. Used only when `n_folds` = 1, but always checked to lie strictly between 0 and 1. |
| `seed` | integer | base (42) | With k-fold cross-validation it fixes the permutation that defines the folds (another seed puts other frames in each fold) and seeds training (Lightning `seed_everything`) in every fold. With repeats, training run r uses `seed` + r for both. It also seeds the noise draws of the evaluation. All released rows use 42. |
| `precision` | text | base (`16-mixed`) | Passed to the Lightning `Trainer`, for example `16-mixed`, `bf16-mixed` or `32`. |
| `num_workers` | integer | base (4) | DataLoader worker processes; 0 loads the data in the main process. |
| `gpus` | text | not read | Not read by any code. GPUs are chosen on the command line (`--gpus`, `--parallel`); each training run runs with `CUDA_VISIBLE_DEVICES` set to one GPU. Leave empty. |
| `notes` | text | empty | Free text, copied to `results/leaderboard.csv` and `results/leaderboard_by_condition.csv`. Enclose it in double quotes if it contains a comma. |
| `loss_mask` | boolean | base (false) | true: the training and validation loss are computed only over the pupil, `mask_file` eroded by `loss_mask_erode_px` pixels (default 1). Applied by `litmodule` `bench`, `zernike` and `zernike_constraint`; ignored without a warning by `litmodule=default`. The evaluation uses the pupil mask whatever this setting. |
| `zernike_jmax` | integer | base (36) | Highest Noll index of the Zernike basis. The lowest is `zernike_jmin` (default 4), so the default basis holds the 33 modes j = 4 to 36. Used by `encoder_type` `zernike_coeff` and `zernike_joint` (the number of predicted coefficients) and by `litmodule=zernike_constraint` (the coefficients fitted to the predicted and the true map); no effect otherwise. No released row sets it. |
| `lambda_coeff` | float | base (1.0) | Weight of the coefficient term of `litmodule=zernike_constraint` (rows e031, e040 and e030 use 1, 5 and 25) and of `litmodule=zernike` (row e019 uses the default). No effect with the other modules. |
| `data_dir` | text | base (`data/primary`) | Folder holding `cam_file`, `mir_file`, `mask_file` and `fold_groups_file` ([Data folders](#data-folders)). A relative path is taken from the current directory, so run `run_benchmark.py` from the repository root; the training processes always start there. |
| `photon_ref_sum` | text, read as a number | not set | Required by `noise_model=photon_fixed` and ignored by the other noise models: the raw frame total that receives exactly N(m) photons. Rows e042 and e043 use 6157562.826488459, the mean total of the 10,000 noise-free frames in `data_kasi/g00` (the secondary dataset), so that the 10–40 nm frames and the 0.625–160 nm frames receive the secondary dataset's photon budget on average. |
| `fold_groups_file` | text | not set | A `.npy` file in `data_dir` that keeps groups of frames in one fold: see [fold_groups_file](#fold_groups_file). |

### status

Only `skip` (any case) has an effect: the row is not run. Any other value, including `pending` and an empty cell,
plans the row.

Whether a training run has run is recorded in `results/ledger.csv`, which the runner writes (do not edit it). Runs
already `done` are not run again, and failed ones are run again only with `--retry`. The ledger does not compare
configurations, so after editing a row whose runs are done, give the row a new `exp_id`.

### n_folds

- **k > 1:** k-fold cross-validation. The frames are permuted once with `seed` and cut into k nearly equal parts
  (`numpy.random.default_rng(seed).permutation`, then `numpy.array_split`). Training run `fNN` validates on part NN
  and trains on the other k − 1, so every frame is validated exactly once. All folds use the same seed.
- **1:** one hold-out split with `train_ratio`, run `repeats` times. 0 behaves as 1; a negative value is an error.

`results/leaderboard_by_condition.csv` gives the mean and the population standard deviation over the folds that
finished.

### fold_groups_file

Used only when `n_folds` > 1. A `.npy` file in `data_dir` with one non-negative integer group id per frame. The seeded
permutation is then applied to the group ids 0 to max instead of to the frames, and all frames of a group fall in the
same fold.

In `data_kasi/g04` (row e043), `source_index.npy` gives each frame's wavefront direction as the index of the frame of
the secondary dataset with that direction; each of the 10,000 directions occurs in two frames. With the same seed and
number of folds, every direction therefore falls in the fold of that index in a 10,000-frame dataset, and no direction
is in both the training and the validation frames.

`data_kasi/g05/source_index.npy` holds −1 for every frame and cannot be used. In `data_kasi/g02`, `source_index.npy`
is 0 to 9,999 in order, so a group split there would equal the plain split.

### encoder_type

| value | network | `model`, `litmodule` |
|---|---|---|
| `unet` | segmentation-models-pytorch `Unet` decoder on `encoder_name` | as set |
| `unet++` | `UnetPlusPlus` decoder (the anchor's) | as set |
| `manet` | `MAnet` decoder | as set |
| `segformer` | `Segformer` (encoder `encoder_name` with the SegFormer MLP decoder) | set to `segformer`, `bench` |
| `dpt` | `DPT`; timm (`tu-`) encoders only. No released row uses it. | set to `dpt`, `bench` |
| `zernike_coeff` | encoder, global average pooling and a linear layer that outputs the coefficients of the Zernike modes `zernike_jmin` to `zernike_jmax`, expanded to a map through the fixed basis | set to `zernike_coeff`, `bench` |
| `zernike_joint` | `UnetPlusPlus` map output plus a coefficient head on the encoder's last feature map | set to `zernike_joint`, `zernike` |

`UnetPlusPlus` and `MAnet` require image sides divisible by 32; `pad_to_multiple` (32 in `base.yaml`) provides that.
The `zernike_coeff` and `zernike_joint` models assume 180 × 180 frames (the primary dataset).

### litmodule

All modules use AdamW with ReduceLROnPlateau on `val_loss`.

| value | aliases | network | loss |
|---|---|---|---|
| `default` | `ref`, `lit` | reference `build_unet` (`encoder_type` `unet`, `unet++` or `manet`); `model` is not read | MSE if `loss=mse`, otherwise L1; `loss_mask` is ignored. This is the reference module, with the logged `val_rmse` computed in float32 (`ulbench/patched_litmodule.py`). |
| `bench` | | `model` | `loss`, over the pupil if `loss_mask` is true |
| `zernike_constraint` | | `model` | `loss` on the map + `lambda_coeff` × the mean squared difference between the Zernike coefficients fitted by least squares (on the pupil eroded by `zernike_erode_px` pixels) to the predicted map and to the true map |
| `zernike` | | `model=zernike_joint` (set by `encoder_type=zernike_joint`) | `loss` on the map + `lambda_coeff` × the mean squared error of the coefficient head against the coefficients fitted to the true map + `lambda_cons` × `loss` between the map expanded from the predicted coefficients and the predicted map; the last term passes no gradient to the map output |

### noise_model

The photon budget N(m) ([README](../README.md#terms)) is `zero_mag_flux` · 10^(−0.4 m) · `exposure_time`. The
defaults, 3.9 × 10¹⁰ s⁻¹ and 10⁻³ s, are constants of `reference/dataset.py`; `base.yaml` does not set them. Several
analysis scripts repeat the two numbers, so setting `zero_mag_flux` or `exposure_time` in a row or in `base.yaml`
changes the training and the noise sweep only, not every script.

| value | aliases | applied to each noise-free frame I at magnitude m |
|---|---|---|
| `photon` | `default` | I is divided by its own total and multiplied by N(m); each pixel is then drawn from a Poisson distribution, or, where the expected count exceeds `photon_thresh` (default 10⁶), from a rounded Gaussian approximation; negative values are set to 0. |
| `photon_fixed` | | expected counts N(m) · I / `photon_ref_sum`, one factor for all frames, so the photon number follows the frame total; then drawn as in `photon`. Requires `photon_ref_sum`. Rows e042 and e043. |
| `photon_read1` | | `photon`, then Gaussian read noise of 1 e⁻ per pixel (fixed in the code), with negative values set to 0. Rows e051 to e053. |
| `none` | `clean`, `identity` | no noise; the evaluation scores the noise-free frames only. |
| `gaussian` | `gauss` | example plugin, not used by the paper: additive Gaussian noise whose standard deviation is the level times the standard deviation of the frame, with negative values set to 0. Levels come from `gauss_min`, `gauss_max` and `gauss_step`, which fall back to `min_sm`, `max_sm` and `sm_step`. |

New components are added by placing one module under `ulbench/plugins/` that registers a factory with the matching
registry in `ulbench/registry.py`; the name then becomes a valid value of the column.

## Data folders

`data_dir` names a folder that `prepare_data.py` writes; [docs/data.md](data.md#the-datasets-and-how-they-relate)
gives the content, frames and image size of each. Each holds `raw_cam.npy`, `raw_mir.npy` and `mask.npy`; the folders
under `data_kasi/` also hold the delivered coefficients (`coeffs_kasi_opd_m.npy`) and `source_index.npy` (for `g00`,
the frames in order, 0 to 9,999). `data/primary` also holds `sample_raw_cam.npy` and `sample_raw_mir.npy`.

| `data_dir` | released rows |
|---|---|
| `data/primary` | every row with an empty `data_dir` |
| `data_kasi/g00` | e041, e047, e048 |
| `data_kasi/g02` | e042 |
| `data_kasi/g04` | e043 |

No released row trains on `data_kasi/g03`, `g05`, `t3_144` or `t3_180`; the analysis scripts read them.

## Keys of base.yaml

Every key of `base.yaml` can be set per row: keys with a column in the released header directly, the others by adding
a column ([How a row becomes a configuration](#how-a-row-becomes-a-configuration)). Keys that have a column are
described under [Columns of experiments.csv](#columns-of-experimentscsv), with their `base.yaml` values; the table
below lists the keys without a column.

| key | value in base.yaml | effect |
|---|---|---|
| `mask_file` | `mask.npy` | Pupil mask (H, W), boolean, in `data_dir`. Used by the evaluation metrics, `loss_mask` and the Zernike basis. If the file is missing, or its shape differs from the frames (a message is printed then), the evaluation scores every pixel. |
| `mmap` | `true` | Memory-map the arrays instead of reading them into memory. |
| `pad_to_multiple` | 32 | Pads input and target symmetrically up to the next multiple (180 → 192, 144 → 160). Metrics are computed on the unpadded region. 1 switches the padding off; 0 is an error. |
| `pad_mode` | `reflect` | `reflect`, `edge`, `symmetric` or `constant` (modes of `numpy.pad`). |
| `model` | `unet_smp` | Network builder: `unet_smp` (aliases `default`, `smp`; the reference `build_unet`), `segformer`, `dpt`, `zernike_coeff`, `zernike_joint`. Read by `litmodule` `bench`, `zernike` and `zernike_constraint`; usually set through `encoder_type`. |
| `val_metric_divisor` | 2.0e-7 | Converts network outputs and targets back to metres for the logged `val_rmse` (in nm) and the `*_scaled` evaluation metrics; also the default of `target_divisor`, so changing it alone also changes the scale of the training target. |
| `gradient_clip_val` | 1.0 | Gradient-norm clipping; 0 switches it off. |
| `checkpoint_save_top_k` | 3 | Number of checkpoints kept, ranked by `val_loss`. |
| `checkpoint_save_last` | `false` | Also keep the checkpoint of the last epoch. |
| `output_dir` | `outputs` | Not read. Run folders are written under `results/runs/`; `--results DIR` moves them, together with the ledger and the leaderboards, to `DIR`. |
| `output_versioned` | `true` | Not read. |
| `mask_erode_px` | 0 | Erosion, in pixels, of `mask_file` for the main evaluation metrics (`rmse_scaled`, `mae_scaled` and the unscaled ones). The evaluation also always reports `rmse_scaled_e1`, over the pupil eroded by one pixel, which is the pupil over which the paper's errors are computed. |
| `loss_mask_erode_px` | 1 | Erosion, in pixels, of the loss mask. |
| `zernike_jmin` | 4 | Lowest Noll index of the Zernike basis. |
| `zernike_erode_px` | 1 | Erosion, in pixels, of the pupil on which Zernike coefficients are fitted. |
| `lambda_cons` | 0.1 | Weight of the consistency term of `litmodule=zernike`. |

### Further keys read by the code

These keys are not in `base.yaml`; the defaults below apply when they are not set. None of the released rows sets
them.

| key | default | read by |
|---|---|---|
| `target_divisor` | `val_metric_divisor` | `target_transform=div` |
| `eval_max_samples` | all validation frames | the evaluation, which then scores only the first n validation frames of the fold |
| `zero_mag_flux`, `exposure_time` | 3.9e10, 1e-3 | `noise_model` `photon`, `photon_fixed`, `photon_read1` (N(m) above) |
| `photon_thresh` | 1e6 | `noise_model` `photon`, `photon_fixed`, `photon_read1` |
| `gauss_min`, `gauss_max`, `gauss_step` | `min_sm`, `max_sm`, `sm_step` | `noise_model=gaussian` |
| `zscore_eps`, `zscore_clip` | 1e-8, 20 | `input_transform=zscore` |
| `asinh_scale` | 1.0 | `input_transform=asinh` |
| `charbonnier_eps` | 1e-3 | `loss=charbonnier` |
| `huber_delta` | 1.0 | `loss=huber` |
| `encoder_att` | not set (no attention) | the reference `build_unet`: `decoder_attention_type` of `Unet` and `UnetPlusPlus` (`scse`) |
| `in_channels`, `classes` | 1, 1 | the `segformer`, `dpt` and `zernike_*` builders; the frames have one channel, so leave them unset |
| `progress_bar` | false | the Lightning progress bar. It is not in the boolean list, so in a cell any non-empty text, `false` included, switches it on; set it in `base.yaml`. |
| `fold` | set by the runner | the fold of a training run; a value in `experiments.csv` is overwritten |

## Examples

Rows use the column order of the released header:

```
exp_id,status,repeats,n_folds,encoder_type,encoder_name,encoder_weights,loss,lr,weight_decay,batch_size,max_epochs,early_stop_patience,litmodule,noise_model,min_sm,max_sm,sm_step,input_transform,target_transform,cam_file,mir_file,train_ratio,seed,precision,num_workers,gpus,notes,loss_mask,zernike_jmax,lambda_coeff,data_dir,photon_ref_sum,fold_groups_file
```

An F-network at m = 7 on the primary dataset, otherwise as row e044 (5 training runs, `e100-f00` to `e100-f04`):

```
e100,pending,,5,unet++,tu-tf_efficientnetv2_s,imagenet,mse,,,32,,,bench,photon,7.0,7.0,,,,,,,,,,,F-network at m=7 (e044 recipe),true,,,,,
```

An F-network at m = 9 on the secondary dataset, otherwise as row e047:

```
e101,pending,,5,unet++,tu-tf_efficientnetv2_s,imagenet,mse,,,32,,,bench,photon,9.0,9.0,,,,,,,,,,,"secondary dataset, F-network at m=9 (e047 recipe)",true,,,data_kasi/g00,,
```

A U-Net decoder on a randomly initialised ResNet-34 encoder, trained on L1 with the reference module (`litmodule`
empty, so `default`), on 90/10 hold-out splits with three seeds (training runs `e102-r00` to `e102-r02`, seeds 42, 43
and 44; each seed also draws its own split):

```
e102,pending,3,1,unet,resnet34,none,l1,,,32,,,,,,,,,,,,,,,,,"hold-out split, three seeds, U-Net resnet34, L1",,,,,,
```

Check the rows, then train one of them:

```
python -B run_benchmark.py --dry-run --only e100,e101,e102
python -B run_benchmark.py --once --only e100
```

### Training part of a row

- To train fold 0 only, as the paper did for rows e051 to e053, see [docs/training.md](training.md#commands). The
  same section gives the number of training runs that `python -B run_benchmark.py --once` plans without `--only`.
- A trained run replaces the row of the same run id in `results/leaderboard.csv`. To keep the runs of a new row
  apart, write them elsewhere with `--results DIR`, which moves the run folders, the ledger and the leaderboards to
  `DIR`.

## Rows of the released file

All released rows use `batch_size=32`, `encoder_weights=imagenet` and five folds. R-network, the anchor, is row e021:
a U-Net++ decoder on an EfficientNetV2-S encoder, trained on frames with magnitudes drawn between 3 and 10, on
log(1 + I)/10, with the mean squared error over the pupil eroded by one pixel. An F-network is trained the same way at
one magnitude.

| rows | network | difference from e021 |
|---|---|---|
| e021 | R-network, primary dataset | |
| e044, e049, e045, e046, e050 | F-networks, primary dataset, m = 3, 4.5, 6, 9, 10 | `min_sm` = `max_sm` |
| e051, e052, e053 | F-networks with read noise, primary dataset, m = 3, 6, 9; the paper trained fold 0 only | `noise_model=photon_read1`, `min_sm` = `max_sm` |
| e041 | R-network, secondary dataset | `data_dir=data_kasi/g00` |
| e047, e048 | F-networks, secondary dataset, m = 3, 6 | `data_dir=data_kasi/g00`, `min_sm` = `max_sm` |
| e042 | R-network, 10–40 nm frames | `data_dir=data_kasi/g02`, `noise_model=photon_fixed`, `photon_ref_sum` |
| e043 | R-network, 0.625–160 nm frames | `data_dir=data_kasi/g04`, `noise_model=photon_fixed`, `photon_ref_sum`, `fold_groups_file=source_index.npy`, `sm_step=0.5` |

The other 17 rows are the network variants compared with the anchor, each changing one or more elements of it:

| row | variant | difference from e021 |
|---|---|---|
| e017 | coefficient output | `encoder_type=zernike_coeff` |
| e040 | Zernike penalty, λ = 5 | `litmodule=zernike_constraint`, `lambda_coeff=5` |
| e022 | U-Net decoder, MiT-B0 encoder | `encoder_type=unet`, `encoder_name=mit_b0` |
| e031 | Zernike penalty, λ = 1 | `litmodule=zernike_constraint`, `lambda_coeff=1` |
| e039 | EfficientNetV2-M encoder | `encoder_name=tu-tf_efficientnetv2_m` |
| e016 | Huber loss | `loss=huber` |
| e019 | map and coefficient outputs | `encoder_type=zernike_joint` |
| e014 | loss over the whole map | `litmodule` and `loss_mask` empty (`default`, false) |
| e030 | Zernike penalty, λ = 25 | `litmodule=zernike_constraint`, `lambda_coeff=25` |
| e032 | SegFormer decoder | `encoder_type=segformer` |
| e008 | U-Net decoder, loss over the whole map | `encoder_type=unet`, `litmodule` and `loss_mask` empty |
| e005 | U-Net decoder, MiT-B0 encoder, loss over the whole map | `encoder_type=unet`, `encoder_name=mit_b0`, `litmodule` and `loss_mask` empty |
| e015 | Charbonnier loss | `loss=charbonnier` |
| e036 | EfficientNet-B3 encoder | `encoder_name=tu-efficientnet_b3` |
| e037 | ResNet-34 encoder | `encoder_name=resnet34` |
| e038 | ResNet-50 encoder | `encoder_name=resnet50` |
| e018 | coefficient output, MiT-B0 encoder | `encoder_type=zernike_coeff`, `encoder_name=mit_b0` |

---

Previous: [Training the networks](training.md) · Next: [The linear reconstructor](linear.md)
