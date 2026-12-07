"""Lightning module for paired cam->mir regression."""

from __future__ import annotations

from typing import Any, Dict

import pytorch_lightning as pl
import torch
import torch.nn as nn
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torchmetrics.regression import MeanAbsoluteError, MeanSquaredError

from model import build_unet


class LitCamMirUNet(pl.LightningModule):
    def __init__(self, cfg: Dict[str, Any]) -> None:
        super().__init__()
        self.save_hyperparameters({"cfg": cfg})
        self.cfg = cfg
        self.model = build_unet(cfg)

        loss_name = str(cfg.get("loss", "l1")).lower()
        if loss_name == "mse":
            self.criterion: nn.Module = nn.MSELoss()
        else:
            self.criterion = nn.L1Loss()

        self.val_rmse = MeanSquaredError()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)

    def _shared_step(
        self, batch: tuple[torch.Tensor, torch.Tensor], stage: str
    ) -> torch.Tensor:
        x, y = batch
        pred = self(x)
        loss = self.criterion(pred, y)

        if stage == "train":
            self.log(
                "train_loss",
                loss,
                on_step=True,
                on_epoch=True,
                prog_bar=True,
                logger=True,
            )
        else:
            # loss는 위에서 prep_mir 스케일 그대로 계산됨 (학습과 동일)
            # MAE/RMSE만 표시·해석용 스케일로 따로 계산 (원본 pred/y는 변경하지 않음)
            metric_divisor = float(self.cfg.get("val_metric_divisor", 1.0))
            if metric_divisor != 1.0:
                pred_metric = pred.detach().clone() * metric_divisor
                y_metric = y.detach().clone() * metric_divisor
            else:
                pred_metric, y_metric = pred, y
            
            # self.val_rmse.update(pred_metric, y_metric)
            self.log(
                "val_loss",
                loss,
                on_step=False,
                on_epoch=True,
                prog_bar=True,
                sync_dist=True,
                logger=True,
            )
            # Calculate val_rmse scalar and also log scientific representation as a float, not string
            with torch.no_grad():
                val_rmse = (((pred_metric - y_metric) ** 2).mean() ** .5) * 1e9 ### convert to meter from nanometer
            self.log(
                "val_rmse",
                val_rmse,
                on_step=False,
                on_epoch=True,
                prog_bar=True,
                sync_dist=True,
                logger=True,
            )

        return loss

    def training_step(
        self, batch: tuple[torch.Tensor, torch.Tensor], batch_idx: int
    ) -> torch.Tensor:
        return self._shared_step(batch, "train")

    def validation_step(
        self, batch: tuple[torch.Tensor, torch.Tensor], batch_idx: int
    ) -> torch.Tensor:
        return self._shared_step(batch, "val")

    def predict_step(self, batch: tuple[torch.Tensor, torch.Tensor, torch.Tensor], batch_idx: int) -> dict[str, torch.Tensor]:
        x, y, idx = batch
        pred = self.model(x)
        return {
            "idx": idx,
            "pred": pred,
            "input": x,
            "target": y,
        }


    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(
            self.parameters(),
            lr=float(self.cfg.get("lr", 1e-3)),
            weight_decay=float(self.cfg.get("weight_decay", 1e-4)),
        )
        scheduler = ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=0.5,
            patience=5,
        )
        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "monitor": "val_loss",
                "interval": "epoch",
                "frequency": 1,
            },
        }
