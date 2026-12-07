#!/usr/bin/env python
"""Brief fine-tuning of the noise-range network at one flux (RESULTS §8av, experiment 4).

Question: does a per-flux network need training from scratch (3–5 h per flux), or does a short
fine-tune of the existing noise-range network e021 (trained on m ~ U(3, 10)) recover most of the
flux-matched gain? Starting from e021-f<fold>'s best checkpoint, train at ONE magnitude (same
fold, data, loss, input transform and precision as e021; only min_sm = max_sm = m, lr and the
epoch budget change) for a fixed number of epochs with no early stopping, logging the
validation loss every epoch. The validation loss is the masked MSE over the eroded pupil on the
fold's validation frames at that magnitude, so sqrt(val_loss) × 200 nm is the eroded-pupil RMSE
(e044: 2.475e-5 -> 0.995 nm, against 0.989 nm from the harness sweep).

This script does NOT touch experiments.csv or the ledger; outputs go to
results/finetune/<tag>/ (resolved_config.yaml, metrics/run/metrics.csv, checkpoints/last.ckpt,
summary.json).

Usage:  python -B analysis/run_finetune_flux.py --mag 3 --epochs 10 --lr 1e-4 [--fold 0] [--src e021]
        python -B analysis/run_finetune_flux.py --mag 3 --epochs 200 --lr 1e-4 --early-stop 10
        python -B analysis/run_finetune_flux.py --mag 3 --epochs 200 --lr 3e-4 --early-stop 10 --plateau-patience 3
        (RESULTS §8az, item 1: the scratch budget -- early stopping on val_loss with the recipe's patience,
        best checkpoint kept -- so the comparison with a from-scratch run is budget-matched)
"""
from __future__ import annotations
import sys as _sys
from pathlib import Path as _Path
_ROOT = _Path(__file__).resolve().parents[1]          # the repository root (README.md, "Layout")
_sys.path[:0] = [str(_ROOT / _d) for _d in ('linear', 'analysis', 'figures')] + [str(_ROOT)]   # code folders importable by name

import argparse
import csv
import glob
import json
import time
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parents[1]
R = HERE / "results"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mag", type=float, required=True)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--src", default="e021")
    ap.add_argument("--early-stop", type=int, default=0, help="patience on val_loss; 0 = fixed epoch budget")
    ap.add_argument("--plateau-patience", type=int, default=0,
                    help="ReduceLROnPlateau patience for this fine-tune only; 0 = the recipe's (5, ulbench/litmodule.py)")
    a = ap.parse_args()

    src = sorted(glob.glob(str(R / "runs" / f"{a.src}-f{a.fold:02d}-*")))
    if not src:
        raise SystemExit(f"no run for {a.src} fold {a.fold}")
    src = Path(src[-1])
    cfg = yaml.safe_load((src / "resolved_config.yaml").read_text())
    cfg.update(min_sm=float(a.mag), max_sm=float(a.mag), lr=float(a.lr), max_epochs=int(a.epochs))
    tag = f"{a.src}-f{a.fold:02d}_ft_m{a.mag:g}_ep{a.epochs}_lr{a.lr:g}"
    if a.early_stop:
        tag += f"_es{a.early_stop}"
    if a.plateau_patience:
        tag += f"_pp{a.plateau_patience}"
    out = R / "finetune" / tag
    (out / "checkpoints").mkdir(parents=True, exist_ok=True)
    cfg["output_dir"] = str(out)

    import pytorch_lightning as pl
    import torch
    from pytorch_lightning.callbacks import LearningRateMonitor, ModelCheckpoint
    from pytorch_lightning.loggers import CSVLogger
    from ulbench.datamodule import BenchDataModule
    from ulbench.registry import LITMODULE_REGISTRY, load_plugins

    load_plugins()
    pl.seed_everything(int(cfg.get("seed", 42)), workers=True)
    with open(out / "resolved_config.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False, allow_unicode=True)

    dm = BenchDataModule(cfg)
    model = LITMODULE_REGISTRY.create(cfg.get("litmodule", "default"), cfg)
    sd = torch.load(src / "checkpoints" / "best.ckpt", map_location="cpu", weights_only=False)["state_dict"]
    missing, unexpected = model.load_state_dict(sd, strict=True), None
    print(f"[finetune] loaded {src.name}/best.ckpt (strict) -> {tag}")
    if a.plateau_patience:
        # Same optimiser and scheduler as the recipe (AdamW + ReduceLROnPlateau on val_loss, factor 0.5),
        # only the plateau patience changes; overridden on this instance so the shared module is untouched.
        from torch.optim.lr_scheduler import ReduceLROnPlateau

        def _configure_optimizers(self=model):
            opt = torch.optim.AdamW(self.parameters(), lr=float(cfg["lr"]),
                                    weight_decay=float(cfg.get("weight_decay", 1e-4)))
            sch = ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=int(a.plateau_patience))
            return {"optimizer": opt, "lr_scheduler": {"scheduler": sch, "monitor": "val_loss",
                                                       "interval": "epoch", "frequency": 1}}
        model.configure_optimizers = _configure_optimizers

    ckpt = ModelCheckpoint(dirpath=str(out / "checkpoints"), filename="last", save_top_k=0,
                           save_last=True)
    extra = []
    if a.early_stop:
        from pytorch_lightning.callbacks import EarlyStopping
        extra = [EarlyStopping(monitor="val_loss", mode="min", patience=int(a.early_stop)),
                 ModelCheckpoint(dirpath=str(out / "checkpoints"), filename="best", monitor="val_loss",
                                 mode="min", save_top_k=1, save_on_train_epoch_end=False)]
    logger = CSVLogger(save_dir=str(out / "metrics"), name="run", version="")
    trainer = pl.Trainer(default_root_dir=str(out), max_epochs=int(a.epochs), accelerator="auto",
                         devices=1, precision=cfg.get("precision", "16-mixed"),
                         gradient_clip_val=float(cfg.get("gradient_clip_val", 1.0) or 0) or None,
                         callbacks=[ckpt, LearningRateMonitor(logging_interval="epoch")] + extra,
                         logger=logger, log_every_n_steps=10, enable_progress_bar=False,
                         num_sanity_val_steps=0)
    t0 = time.time()
    # epoch-0 validation: the unmodified e021 at this flux, on the same frames
    v0 = trainer.validate(model, datamodule=dm, verbose=False)[0].get("val_loss")
    trainer.fit(model, datamodule=dm)
    wall = time.time() - t0

    rows = list(csv.DictReader(open(Path(logger.log_dir) / "metrics.csv")))
    curve = [(int(float(r["epoch"])), float(r["val_loss"])) for r in rows if r.get("val_loss")]
    if v0 is not None and curve:
        curve = curve[1:]   # the first val_loss row is the pre-fit validation (already in val_rmse_nm_before)
    div_nm = float(cfg.get("val_metric_divisor", 2e-7)) * 1e9
    summary = {
        "tag": tag, "src": str(src), "mag": a.mag, "epochs": a.epochs, "lr": a.lr, "fold": a.fold,
        "wall_clock_sec": wall,
        "val_rmse_nm_before": (float(v0) ** 0.5 * div_nm) if v0 is not None else None,
        "val_rmse_nm_by_epoch": {str(e + 1): v ** 0.5 * div_nm for e, v in curve},
        "last_ckpt": str(out / "checkpoints" / "last.ckpt"),
        "early_stop_patience": a.early_stop,
        "plateau_patience": a.plateau_patience or 5,
        "epochs_run": len(curve),
    }
    if curve:
        be, bv = min(curve, key=lambda t: t[1])
        summary.update(best_epoch=be + 1, best_val_rmse_nm=bv ** 0.5 * div_nm)
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"[finetune] {tag}: before {summary['val_rmse_nm_before']:.3f} nm -> "
          + ", ".join(f"ep{k} {v:.3f}" for k, v in summary["val_rmse_nm_by_epoch"].items())
          + f"  ({wall/60:.1f} min)")


if __name__ == "__main__":
    main()
