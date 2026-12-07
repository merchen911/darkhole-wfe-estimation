"""Zernike-coefficient models (coeff-only + joint).

The WFE targets are exactly 33 Zernike modes (Noll j=4..36). These
models predict the coefficients (coeff-only) or coefficients + a pixel map
(joint) and expand the coefficients to a full-pupil map through the fixed
``ulbench.zernike`` basis, so the output is a pixel map and the existing
sweep/plot pipeline is reused. Selected via ``encoder_type=zernike_coeff`` /
``zernike_joint`` (routed by ``ulbench/config.py``).
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from ..registry import MODEL_REGISTRY
from ..zernike import build_basis


def _pupil_hw(cfg: dict) -> tuple[int, int]:
    mult = int(cfg.get("pad_to_multiple", 1) or 1)
    h, w = 180, 180
    H = ((h + mult - 1) // mult) * mult if mult > 1 else h
    W = ((w + mult - 1) // mult) * mult if mult > 1 else w
    return H, W


class _ZernikeExpand(nn.Module):
    """Fixed differentiable coeff -> padded full-pupil map."""
    def __init__(self, cfg: dict) -> None:
        super().__init__()
        from pathlib import Path
        mask = np.load(Path(cfg["data_dir"]) / cfg["mask_file"]).astype(bool)
        zb = build_basis(mask, int(cfg.get("zernike_jmin", 4)),
                         int(cfg.get("zernike_jmax", 36)),
                         int(cfg.get("zernike_erode_px", 1)))
        B, idx = zb.torch_buffers()
        self.K = zb.K
        self.h, self.w = zb.hw
        self.H, self.W = _pupil_hw(cfg)
        self.pb_h, self.pb_w = (self.H - self.h) // 2, (self.W - self.w) // 2
        self.register_buffer("B", B, persistent=False)          # [n_pupil, K]
        self.register_buffer("idx", idx, persistent=False)      # [n_pupil]

    def forward(self, coeffs: torch.Tensor) -> torch.Tensor:
        n = coeffs.shape[0]
        pupil = coeffs @ self.B.T                                # [n, n_pupil]
        flat = coeffs.new_zeros(n, self.h * self.w)
        flat[:, self.idx] = pupil
        img = flat.view(n, 1, self.h, self.w)
        out = coeffs.new_zeros(n, 1, self.H, self.W)
        out[:, :, self.pb_h:self.pb_h + self.h, self.pb_w:self.pb_w + self.w] = img
        return out


def _make_encoder(cfg: dict):
    import segmentation_models_pytorch as smp
    weights = cfg.get("encoder_weights", "none")
    if str(weights).lower() in ("none", "", "random"):
        weights = None
    enc = smp.encoders.get_encoder(
        str(cfg.get("encoder_name", "tu-tf_efficientnetv2_s")),
        in_channels=int(cfg.get("in_channels", 1)),
        depth=5, weights=weights,
    )
    return enc, enc.out_channels[-1]


class ZernikeCoeffModel(nn.Module):
    def __init__(self, cfg: dict) -> None:
        super().__init__()
        self.encoder, feat = _make_encoder(cfg)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.expand = _ZernikeExpand(cfg)
        self.head = nn.Linear(feat, self.expand.K)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.encoder(x)[-1]
        coeffs = self.head(self.pool(feats).flatten(1))
        return self.expand(coeffs)


@MODEL_REGISTRY.register("zernike_coeff")
def _build_zernike_coeff(cfg: dict) -> nn.Module:
    return ZernikeCoeffModel(cfg)


class ZernikeJointModel(nn.Module):
    """U-Net (pixel map) + encoder-bottleneck coefficient head."""
    def __init__(self, cfg: dict) -> None:
        super().__init__()
        import segmentation_models_pytorch as smp
        weights = cfg.get("encoder_weights", "none")
        if str(weights).lower() in ("none", "", "random"):
            weights = None
        arch = {"unet": smp.Unet, "unet++": smp.UnetPlusPlus}[
            str(cfg.get("encoder_type", "unet++")).lower()
            if str(cfg.get("encoder_type", "")).lower() in ("unet", "unet++")
            else "unet++"]
        self.unet = arch(
            encoder_name=str(cfg.get("encoder_name", "tu-tf_efficientnetv2_s")),
            encoder_weights=weights,
            in_channels=int(cfg.get("in_channels", 1)),
            classes=int(cfg.get("classes", 1)),
        )
        feat = self.unet.encoder.out_channels[-1]
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.expand = _ZernikeExpand(cfg)
        self.head = nn.Linear(feat, self.expand.K)

    def forward(self, x: torch.Tensor) -> dict:
        feats = self.unet.encoder(x)                 # list of 6 feature maps
        pixel_map = self.unet.segmentation_head(self.unet.decoder(feats))
        coeffs = self.head(self.pool(feats[-1]).flatten(1))
        return {"map": pixel_map, "coeffs": coeffs}


@MODEL_REGISTRY.register("zernike_joint")
def _build_zernike_joint(cfg: dict) -> nn.Module:
    return ZernikeJointModel(cfg)
