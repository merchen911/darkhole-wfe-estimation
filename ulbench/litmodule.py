"""Registry-driven LightningModule (``litmodule=bench``).

Mirrors the reference ``LitCamMirUNet`` (same loss handling, AdamW +
ReduceLROnPlateau, ``val_loss`` / ``val_rmse`` logging, ``predict_step``) but
builds the model from ``MODEL_REGISTRY`` and the loss from ``LOSS_REGISTRY`` so
that custom architectures and custom losses can be swapped in without touching
the reference code.

The default benchmark path uses the reference ``LitCamMirUNet`` verbatim (see
``plugins/defaults.py``); this module is only instantiated when a CSV row sets
``litmodule=bench``. Checkpoints saved here store ``hyper_parameters['cfg']`` the
same way, so ``BenchLitModule.load_from_checkpoint`` round-trips.
"""

from __future__ import annotations

from typing import Any, Dict

import pytorch_lightning as pl
import torch
from torch.optim.lr_scheduler import ReduceLROnPlateau

from .registry import LOSS_REGISTRY, MODEL_REGISTRY, load_plugins


class BenchLitModule(pl.LightningModule):
    def __init__(self, cfg: Dict[str, Any]) -> None:
        super().__init__()
        self.save_hyperparameters({"cfg": cfg})
        self.cfg = cfg
        load_plugins()
        self.model = MODEL_REGISTRY.create(cfg.get("model", "unet_smp"), cfg)
        self.criterion = LOSS_REGISTRY.create(cfg.get("loss", "mse"), cfg)
        if bool(cfg.get("loss_mask", False)):
            self.register_buffer("loss_mask_buf", self._build_loss_mask(cfg), persistent=False)
        else:
            self.loss_mask_buf = None

    @staticmethod
    def _build_loss_mask(cfg: Dict[str, Any]) -> torch.Tensor:
        import numpy as np
        from pathlib import Path
        from scipy.ndimage import binary_erosion
        mask = np.load(Path(cfg["data_dir"]) / cfg["mask_file"]).astype(bool)
        k = int(cfg.get("loss_mask_erode_px", 1) or 0)
        if k > 0:
            mask = binary_erosion(mask, iterations=k)
        mult = int(cfg.get("pad_to_multiple", 1) or 1)
        h, w = mask.shape
        H = ((h + mult - 1) // mult) * mult if mult > 1 else h
        W = ((w + mult - 1) // mult) * mult if mult > 1 else w
        pb_h, pb_w = (H - h) // 2, (W - w) // 2
        padded = np.zeros((H, W), bool)
        padded[pb_h:pb_h + h, pb_w:pb_w + w] = mask
        return torch.as_tensor(padded, dtype=torch.bool)

    def _masked_criterion(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if self.loss_mask_buf is None:
            return self.criterion(pred, target)
        m = self.loss_mask_buf.to(pred.device)
        return self.criterion(pred[:, :, m], target[:, :, m])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)

    def _shared_step(self, batch, stage: str) -> torch.Tensor:
        x, y = batch
        pred = self(x)
        loss = self._masked_criterion(pred, y)

        if stage == "train":
            self.log("train_loss", loss, on_step=True, on_epoch=True, prog_bar=True, logger=True)
        else:
            metric_divisor = float(self.cfg.get("val_metric_divisor", 1.0))
            # Cast to fp32 BEFORE the divisor multiply: under precision=16-mixed an
            # fp16 pred * 2e-7 = 2e-8 underflows below fp16's smallest subnormal
            # (~6e-8) -> 0, so val_rmse would measure the fp16 quantization floor
            # (~13.7nm) instead of the real error. See ulbench/patched_litmodule.py.
            if metric_divisor != 1.0:
                pred_m = pred.detach().float() * metric_divisor
                y_m = y.detach().float() * metric_divisor
            else:
                pred_m, y_m = pred.detach().float(), y.detach().float()
            self.log("val_loss", loss, on_step=False, on_epoch=True, prog_bar=True,
                     sync_dist=True, logger=True)
            with torch.no_grad():
                val_rmse = (((pred_m - y_m) ** 2).mean() ** 0.5) * 1e9  # -> nm
            self.log("val_rmse", val_rmse, on_step=False, on_epoch=True, prog_bar=True,
                     sync_dist=True, logger=True)
        return loss

    def training_step(self, batch, batch_idx):
        return self._shared_step(batch, "train")

    def validation_step(self, batch, batch_idx):
        return self._shared_step(batch, "val")

    def predict_step(self, batch, batch_idx):
        x, y, idx = batch
        return {"idx": idx, "pred": self.model(x), "input": x, "target": y}

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(
            self.parameters(),
            lr=float(self.cfg.get("lr", 1e-3)),
            weight_decay=float(self.cfg.get("weight_decay", 1e-4)),
        )
        scheduler = ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=5)
        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "monitor": "val_loss",
                "interval": "epoch",
                "frequency": 1,
            },
        }
