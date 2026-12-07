"""Robust regression losses (consumed by ``litmodule=bench``)."""
from __future__ import annotations

import torch
import torch.nn as nn

from ..registry import LOSS_REGISTRY


class CharbonnierLoss(nn.Module):
    def __init__(self, eps: float = 1e-3) -> None:
        super().__init__()
        self.eps2 = float(eps) ** 2

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return torch.sqrt((pred - target) ** 2 + self.eps2).mean()


@LOSS_REGISTRY.register("charbonnier")
def _charbonnier(cfg: dict) -> nn.Module:
    return CharbonnierLoss(float(cfg.get("charbonnier_eps", 1e-3)))


@LOSS_REGISTRY.register("huber", aliases=["smoothl1"])
def _huber(cfg: dict) -> nn.Module:
    return nn.HuberLoss(delta=float(cfg.get("huber_delta", 1.0)))
