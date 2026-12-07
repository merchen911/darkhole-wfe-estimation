"""Training runner -- replicates the reference ``train.py`` Trainer/callback
setup without importing it (train.py mutates env + argv at import time).

``run_training(cfg, run_dir)`` builds the registry-driven LightningModule and
the composable DataModule, fits with the same callbacks/logger/checkpointing as
the reference, finalizes a ``best.ckpt`` alias + manifest, and returns a metrics
summary dict. One GPU is assumed to be pre-pinned via ``CUDA_VISIBLE_DEVICES``
(the orchestrator does this per run), so ``devices=1`` and no DDP.
"""

from __future__ import annotations

import csv
import json
import math
import shutil
from pathlib import Path
from typing import Any, Dict, Optional

import yaml

MONITOR_METRIC = "val_loss"


def _read_best_metrics(metrics_csv: Path) -> Dict[str, Optional[float]]:
    """Parse Lightning's metrics.csv for the best (min val_loss) epoch."""
    best = {"best_val_loss": None, "best_val_rmse_nm": None, "epochs_run": None}
    if not metrics_csv.is_file():
        return best
    best_loss = math.inf
    best_rmse = None
    max_epoch = -1
    with open(metrics_csv, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            def _f(key):
                v = row.get(key, "")
                try:
                    return float(v) if v not in ("", None) else None
                except ValueError:
                    return None
            ep = _f("epoch")
            if ep is not None:
                max_epoch = max(max_epoch, int(ep))
            vl = _f("val_loss")
            if vl is not None and vl < best_loss:
                best_loss = vl
                rmse = _f("val_rmse")
                if rmse is not None:
                    best_rmse = rmse
    if best_loss != math.inf:
        best["best_val_loss"] = best_loss
        best["best_val_rmse_nm"] = best_rmse
    if max_epoch >= 0:
        best["epochs_run"] = max_epoch + 1
    return best


def run_training(
    cfg: Dict[str, Any],
    run_dir: str | Path,
    *,
    fast_dev_run: bool = False,
    save_samples: bool = True,
) -> Dict[str, Any]:
    # Import torch-dependent modules lazily so CUDA_VISIBLE_DEVICES (set by the
    # caller) is already in effect before CUDA initializes.
    import pytorch_lightning as pl
    from pytorch_lightning.callbacks import (
        EarlyStopping,
        LearningRateMonitor,
        ModelCheckpoint,
    )
    from pytorch_lightning.loggers import CSVLogger

    from .datamodule import BenchDataModule
    from .registry import LITMODULE_REGISTRY, load_plugins

    load_plugins()
    run_dir = Path(run_dir)
    ckpt_dir = run_dir / "checkpoints"
    metrics_dir = run_dir / "metrics"
    sample_dir = run_dir / "samples"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)

    pl.seed_everything(int(cfg.get("seed", 42)), workers=True)

    # snapshot the exact resolved config used
    with open(run_dir / "resolved_config.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False, allow_unicode=True)

    datamodule = BenchDataModule(cfg)
    model = LITMODULE_REGISTRY.create(cfg.get("litmodule", "default"), cfg)

    save_top_k = int(cfg.get("checkpoint_save_top_k", 3))
    save_last = bool(cfg.get("checkpoint_save_last", False))
    checkpoint_cb = ModelCheckpoint(
        dirpath=str(ckpt_dir),
        filename="epoch{epoch:03d}-val_loss{val_loss:.5f}",
        monitor=MONITOR_METRIC,
        mode="min",
        save_top_k=save_top_k,
        save_last=save_last,
        save_on_train_epoch_end=False,
        auto_insert_metric_name=False,
    )
    early_stop_cb = EarlyStopping(
        monitor=MONITOR_METRIC,
        mode="min",
        patience=int(cfg.get("early_stop_patience", 10)),
        verbose=False,
    )
    callbacks = [checkpoint_cb, early_stop_cb, LearningRateMonitor(logging_interval="epoch")]

    csv_logger = CSVLogger(
        save_dir=str(metrics_dir), name="run", version="", flush_logs_every_n_steps=20
    )

    trainer_kwargs: Dict[str, Any] = {
        "default_root_dir": str(run_dir),
        "max_epochs": int(cfg.get("max_epochs", 50)),
        "accelerator": "auto",
        "devices": 1,
        "strategy": "auto",
        "precision": cfg.get("precision", "16-mixed"),
        "callbacks": callbacks,
        "logger": csv_logger,
        "log_every_n_steps": 10,
        "enable_progress_bar": bool(cfg.get("progress_bar", False)),
        "enable_model_summary": True,
    }
    # Optional gradient clipping. Stabilizes fp16 (16-mixed) training -- MAnet /
    # Unet++ (62M) can diverge to NaN at lr=1e-3 under fp16. Clipping is a no-op
    # on steps whose gradient norm is already below the threshold, so it does not
    # alter otherwise-stable runs.
    gcv = cfg.get("gradient_clip_val")
    if gcv not in (None, "") and float(gcv) > 0:
        trainer_kwargs["gradient_clip_val"] = float(gcv)

    if fast_dev_run:
        trainer_kwargs["fast_dev_run"] = True
        trainer_kwargs.pop("precision", None)

    trainer = pl.Trainer(**trainer_kwargs)
    trainer.fit(model, datamodule=datamodule)

    # ----- finalize checkpoints (best.ckpt alias + manifest) -----
    best_ckpt: Optional[Path] = None
    if not fast_dev_run:
        candidate = checkpoint_cb.best_model_path or ""
        if candidate and Path(candidate).is_file():
            best_ckpt = Path(candidate)
        else:
            ckpts = sorted(ckpt_dir.glob("*.ckpt"), key=lambda p: p.stat().st_mtime, reverse=True)
            best_ckpt = ckpts[0] if ckpts else None
        if best_ckpt is not None:
            shutil.copy2(best_ckpt, ckpt_dir / "best.ckpt")
        manifest = {
            "monitor": MONITOR_METRIC,
            "best_model_path": checkpoint_cb.best_model_path or None,
            "best_model_score": (
                float(checkpoint_cb.best_model_score)
                if checkpoint_cb.best_model_score is not None
                else None
            ),
            "best_k_models": {
                k: float(v) for k, v in checkpoint_cb.best_k_models.items()
            },
            "alias_best": str(ckpt_dir / "best.ckpt") if best_ckpt is not None else None,
        }
        with open(ckpt_dir / "checkpoint_manifest.json", "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2, ensure_ascii=False)

    metrics_csv = Path(csv_logger.log_dir) / "metrics.csv"
    best_metrics = _read_best_metrics(metrics_csv)

    # optional validation sample images
    if save_samples and not fast_dev_run and best_ckpt is not None:
        try:
            _save_val_samples(model, datamodule, sample_dir)
        except Exception as exc:  # non-fatal
            print(f"[trainer] sample save skipped: {exc}")

    status = "done" if (best_ckpt is not None or fast_dev_run) else "failed"
    result = {
        "status": status,
        "best_ckpt": str((ckpt_dir / "best.ckpt")) if best_ckpt is not None else None,
        "best_ckpt_source": str(best_ckpt) if best_ckpt is not None else None,
        "metrics_csv": str(metrics_csv),
        **best_metrics,
    }
    return result


def _save_val_samples(model, datamodule, sample_dir: Path, n_samples: int = 4) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import torch

    sample_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device).eval()
    if datamodule.val_dataset is None:
        datamodule.setup("fit")
    loader = datamodule.val_dataloader()
    x, y = next(iter(loader))
    n = min(n_samples, x.shape[0])
    x, y = x[:n].to(device), y[:n].to(device)
    with torch.no_grad():
        pred = model(x)
    # The joint Zernike model (litmodule=zernike) returns a dict with the pixel
    # map under "map" plus a coeff head; pixel/coeff models return the map tensor
    # directly. Reduce both to the map tensor for plotting (mirrors evaluate.py).
    if isinstance(pred, dict):
        pred = pred["map"]
    x_np, y_np, p_np = x.cpu().numpy(), y.cpu().numpy(), pred.cpu().numpy()
    for i in range(n):
        fig, axes = plt.subplots(1, 3, figsize=(12, 4))
        axes[0].imshow(x_np[i, 0], cmap="gray"); axes[0].set_title("input (noisy)")
        axes[1].imshow(y_np[i, 0], cmap="gray"); axes[1].set_title("target")
        axes[2].imshow(p_np[i, 0], cmap="gray"); axes[2].set_title("prediction")
        for ax in axes:
            ax.axis("off")
        fig.tight_layout()
        fig.savefig(sample_dir / f"val_sample_{i}.png", dpi=110)
        plt.close(fig)
