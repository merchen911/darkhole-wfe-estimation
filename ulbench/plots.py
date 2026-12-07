"""Trained-model visualization: RMSE-vs-magnitude + error-case panels.

Replicates the reference ``predict_noise_sweep.ipynb`` plots ("## 5. RMSE vs
stellar magnitude" and the error-case visualization) WITHOUT importing the
reference predict scripts (they mutate env/argv at import). The RMSE-vs-magnitude
figure is built from the already-saved ``noise_sweep_per_sample.csv`` (no GPU);
the error cases run the checkpoint on only the chosen samples.

nm scaling:
    rmse_nm        = rmse_scaled * 1e9          (rmse_scaled = rmse * divisor[m])
    target_nm      = target_tensor * divisor * 1e9
    pred_nm        = pred_tensor   * divisor * 1e9
``divisor`` is ``val_metric_divisor`` from the resolved config (never hardcoded).
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

NM_PER_METER = 1e9
DEFAULT_MAGS = (3.0, 5.0, 7.0, 8.0, 9.0, 10.0)


# --------------------------------------------------------------------------- #
# RMSE vs stellar magnitude (CSV-only, no GPU)
# --------------------------------------------------------------------------- #
def load_per_sample_df(run_dir: str | Path) -> pd.DataFrame:
    """Load noise_sweep_per_sample.csv and add ``stellar_mag`` + ``rmse_nm``."""
    run_dir = Path(run_dir)
    csv = run_dir / "noise_sweep" / "noise_sweep_per_sample.csv"
    if not csv.is_file():
        raise FileNotFoundError(f"missing sweep csv: {csv}")
    df = pd.read_csv(csv)
    # noise_level is blank for the clean (has_noise=0) baseline -> stellar_mag 0
    df["stellar_mag"] = pd.to_numeric(df["noise_level"], errors="coerce").fillna(0.0)
    df["rmse_nm"] = df["rmse_scaled"].astype(float) * NM_PER_METER
    return df


def plot_rmse_vs_magnitude(df: pd.DataFrame, out_path: str | Path,
                           title: Optional[str] = None) -> Path:
    """2-panel figure: per-sample scatter (left) + percentile bands (right)."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plot_df = df.query("stellar_mag > 0").copy()

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    sns.scatterplot(data=plot_df, x="stellar_mag", y="rmse_nm",
                    hue="sample_index", alpha=0.6, ax=axes[0], legend=False, s=8)
    axes[0].set_xlabel("Stellar magnitude")
    axes[0].set_ylabel("RMSE [nm]")
    axes[0].set_title("Per-sample RMSE")

    grouped = plot_df.groupby("stellar_mag")["rmse_nm"]
    p01, p10, p25 = grouped.quantile(0.01), grouped.quantile(0.10), grouped.quantile(0.25)
    p50 = grouped.quantile(0.50)
    p75, p90, p99 = grouped.quantile(0.75), grouped.quantile(0.90), grouped.quantile(0.99)
    x = p50.index
    axes[1].fill_between(x, p01, p99, alpha=0.2, label="1~99%")
    axes[1].fill_between(x, p10, p90, alpha=0.2, label="10~90%")
    axes[1].fill_between(x, p25, p75, alpha=0.4, label="25~75%")
    axes[1].plot(x, p50, label="median", linewidth=2)
    axes[1].set_xlabel("Stellar Magnitude based on Noise")
    axes[1].set_ylabel("RMSE [nm]")
    axes[1].legend()

    if title:
        fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


# --------------------------------------------------------------------------- #
# Error cases (load checkpoint, run inference on chosen samples only)
# --------------------------------------------------------------------------- #
def select_cases(df: pd.DataFrame) -> dict:
    """lowest / median / largest per-sample mean rmse_nm (over noisy levels)."""
    means = (df.query("stellar_mag > 0")
               .groupby("sample_index")["rmse_nm"].mean().sort_values())
    med_pos = (len(means) - 1) // 2  # nearest-rank median
    return {
        "lowest":  {"sample_index": int(means.index[0]),
                    "mean_rmse_nm": float(means.iloc[0])},
        "median":  {"sample_index": int(means.index[med_pos]),
                    "mean_rmse_nm": float(means.iloc[med_pos])},
        "largest": {"sample_index": int(means.index[-1]),
                    "mean_rmse_nm": float(means.iloc[-1])},
    }


def build_inference_context(run_dir: str | Path, cfg: dict,
                            device: Optional[str] = None) -> dict:
    """Load model + test dataset + mask, and a (sample_index, level) -> flat map."""
    import torch
    from .datamodule import BenchDataModule
    from .evaluate import _load_model, _load_mask

    run_dir = Path(run_dir)
    ckpt = run_dir / "checkpoints" / "best.ckpt"
    if not ckpt.is_file():
        raise FileNotFoundError(f"missing checkpoint: {ckpt}")
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model = _load_model(str(ckpt), cfg).to(dev).eval()

    dm = BenchDataModule(cfg)
    dm.setup("test")
    test_ds = dm.test_dataset
    h, w = int(test_ds.cam.shape[1]), int(test_ds.cam.shape[2])
    mask = _load_mask(cfg, (h, w))
    pad = getattr(test_ds, "pad", (0, 0, 0, 0))

    # map (global_sample_index, rounded_level) -> flat dataset index. Indexing
    # test_ds[flat] reproduces the exact noise draw used to build the sweep csv
    # (the per-item rng is seeded by the flat index).
    flat_of = {}
    for flat, (level_i, sample_i) in enumerate(test_ds.idxs):
        level = float(test_ds.levels[level_i])
        gidx = int(test_ds.indices[sample_i])
        flat_of[(gidx, round(level, 4))] = flat

    return {"model": model, "test_ds": test_ds, "mask": mask, "pad": pad,
            "divisor": float(cfg.get("val_metric_divisor", 1.0)),
            "flat_of": flat_of, "device": dev}


def _crop(arr: np.ndarray, pad) -> np.ndarray:
    pb_h, pa_h, pb_w, pa_w = pad
    if (pb_h, pa_h, pb_w, pa_w) == (0, 0, 0, 0):
        return arr
    return arr[pb_h:arr.shape[0] - pa_h, pb_w:arr.shape[1] - pa_w]


def infer_one(ctx: dict, sample_index: int, stellar_mag: float) -> dict:
    """Run the model for one (sample, magnitude); also fetch the clean input.

    Returns cropped (original HxW) arrays: input_noisy, input_raw (model-input
    space), target_nm, pred_nm, the mask, and the masked rmse_nm.
    """
    import torch
    test_ds, dev, pad = ctx["test_ds"], ctx["device"], ctx["pad"]
    divisor, mask = ctx["divisor"], ctx["mask"]

    def _predict(level: float):
        flat = ctx["flat_of"][(int(sample_index), round(float(level), 4))]
        x, y, _ = test_ds[flat]
        with torch.no_grad():
            out = ctx["model"](x[None].to(dev))
            # joint Zernike model returns dict{"map",...}; reduce to the map tensor
            # (mirrors evaluate.py / trainer.py) before indexing the pixel grid.
            if isinstance(out, dict):
                out = out["map"]
            p = out[0, 0].cpu().numpy()
        return _crop(x[0].numpy(), pad), _crop(y[0].numpy(), pad), _crop(p, pad)

    x_noisy, y_t, p_h = _predict(stellar_mag)
    x_raw, _, _ = _predict(0.0)
    target_nm = y_t * divisor * NM_PER_METER
    pred_nm = p_h * divisor * NM_PER_METER
    if mask is not None:
        sel = np.where(mask)
        rmse_nm = float(np.sqrt(np.mean((target_nm[sel] - pred_nm[sel]) ** 2)))
    else:
        rmse_nm = float(np.sqrt(np.mean((target_nm - pred_nm) ** 2)))
    return {"input_noisy": x_noisy, "input_raw": x_raw, "target_nm": target_nm,
            "pred_nm": pred_nm, "mask": mask, "rmse_nm": rmse_nm}


def plot_error_case(ctx: dict, sample_index: int, stellar_mag: float,
                    out_path: str | Path, sample_mean_rmse: float) -> Path:
    """5-panel: Input Raw / Input S.M. / Target[nm] / Pred[nm] / RMSE[nm]."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    r = infer_one(ctx, sample_index, stellar_mag)
    target_nm, pred_nm = r["target_nm"], r["pred_nm"]
    if r["mask"] is not None:
        # Pixel models are supervised only INSIDE the (masked) pupil, so their
        # prediction outside it is unconstrained -- values of ~-500 nm appear and,
        # if plotted, dominate the colour scale and wash out the in-pupil map,
        # making Pred look unrelated to Target/RMSE. Zero the out-of-pupil
        # prediction for display so all three WFE panels share the 0-background
        # the target already has, and the metric (in-pupil only) is reflected.
        mb = r["mask"].astype(bool)
        pred_nm = np.where(mb, pred_nm, 0.0)
    err = np.sqrt((target_nm - pred_nm) ** 2)
    if r["mask"] is not None:
        err = err * r["mask"]
    # shared symmetric colour scale so Target vs Pred WFE patterns are comparable
    wfe_lim = float(max(np.abs(target_nm).max(), np.abs(pred_nm).max(), 1e-9))

    plt.rcParams["font.size"] = 15
    fig, axes = plt.subplots(1, 5, figsize=(27, 5))
    vmin, vmax = float(r["input_raw"].min()), float(r["input_raw"].max())
    sns.heatmap(r["input_raw"], ax=axes[0], cmap="gray")
    axes[0].set_title("Input Raw")
    sns.heatmap(r["input_noisy"], ax=axes[1], cmap="gray", vmin=vmin, vmax=vmax)
    axes[1].set_title(f"Input (S.M. : {round(float(stellar_mag), 1)})")
    # WFE maps use a warm/cool diverging map (positive=red, negative=blue)
    # centred at 0; the 0-background outside the pupil renders as the neutral mid.
    sns.heatmap(target_nm, ax=axes[2], cmap="coolwarm", center=0,
                vmin=-wfe_lim, vmax=wfe_lim)
    axes[2].set_title("Target [nm]")
    sns.heatmap(pred_nm, ax=axes[3], cmap="coolwarm", center=0,
                vmin=-wfe_lim, vmax=wfe_lim)
    axes[3].set_title("Pred [nm]")
    sns.heatmap(err, ax=axes[4], cmap="gray")
    axes[4].set_title(f"RMSE [nm] = {r['rmse_nm']:.2f}")
    for ax in axes:
        ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle(f"Sample {int(sample_index)} / "
                 f"Sample Avg. RMSE = {sample_mean_rmse:.2f}nm")
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def make_plots_for_run(run_dir: str | Path, cfg: dict,
                       out_dir: str | Path | None = None,
                       device: Optional[str] = None,
                       mags=DEFAULT_MAGS) -> list:
    """Produce all figures for one run.

    Figures are written to ``out_dir`` (e.g. ``results/plot/<exp_id>/`` so they
    can be synced/downloaded separately from the run artifacts). If ``out_dir``
    is None, defaults to ``run_dir/plots/`` for backward compatibility.
    """
    run_dir = Path(run_dir)
    out_dir = Path(out_dir) if out_dir is not None else run_dir / "plots"
    df = load_per_sample_df(run_dir)
    written = []

    written.append(plot_rmse_vs_magnitude(
        df, out_dir / "rmse_vs_magnitude.png", title=run_dir.name))

    cases = select_cases(df)
    ctx = build_inference_context(run_dir, cfg, device=device)
    for tag, info in cases.items():
        sidx, mean_rmse = info["sample_index"], info["mean_rmse_nm"]
        for m in mags:
            out = out_dir / f"errorcase_{tag}_sm{int(m)}.png"
            try:
                written.append(plot_error_case(ctx, sidx, float(m), out, mean_rmse))
            except KeyError:
                print(f"[plots] skip {tag} sample={sidx} sm={m}: "
                      f"(sample, level) not in dataset")
    return written
