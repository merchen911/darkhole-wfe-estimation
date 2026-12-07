"""UNet builder via segmentation-models-pytorch."""

from __future__ import annotations

from typing import Any, Dict

import segmentation_models_pytorch as smp
import torch.nn as nn


def _resolve_encoder_weights(value: Any) -> str | None:
    """None / null / none -> random init (no ImageNet pretrained weights)."""
    if value is None:
        return None
    if isinstance(value, str):
        s = value.strip().lower()
        if s in ("", "none", "null", "nil"):
            return None
        return value
    return value


def build_unet(cfg: Dict[str, Any]) -> nn.Module:
    encoder_weights = _resolve_encoder_weights(cfg.get("encoder_weights"))
    encoder_name = cfg.get('encoder_name', 'resnet34')
    encoder_type = cfg.get('encoder_type', 'unet')
    encoder_att = cfg.get('encoder_att', None)

    if encoder_type == 'unet':
        return smp.Unet(
            encoder_name=encoder_name,
            encoder_weights=encoder_weights,
            in_channels=1,
            classes=1,
            activation=None,
            decoder_attention_type=encoder_att,
        )
    elif encoder_type == 'unet++':
        return smp.UnetPlusPlus(
            encoder_name=encoder_name,
            encoder_weights=encoder_weights,
            in_channels=1,
            classes=1,
            activation=None,
            decoder_attention_type=encoder_att,
        )
    elif encoder_type == 'manet':
        return smp.MAnet(
            encoder_name=encoder_name,
            encoder_weights=encoder_weights,
            in_channels=1,
            classes=1,
            activation=None,
            # decoder_attention_type=encoder_att,
        )