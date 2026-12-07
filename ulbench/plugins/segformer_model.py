"""Native SegFormer architecture (``smp.Segformer``).

This is the *real* SegFormer: a MiT (Mix Vision Transformer) encoder feeding the
all-MLP SegFormer decode head. It is distinct from ``encoder_type=unet`` +
``encoder_name=mit_b0`` (used by e005), which bolts a MiT encoder onto a plain
U-Net decoder. smp's ``Unet``/``UnetPlusPlus`` decoders reject ``mit_*`` encoders
(``ValueError: ... is not support encoder_name=mit_b0``), so SegFormer is exposed
here as its own model in ``MODEL_REGISTRY`` and selected via
``encoder_type=segformer`` (``ulbench/config.py`` routes that to
``model=segformer`` + ``litmodule=bench``).
"""

from __future__ import annotations

import torch.nn as nn

from ..registry import MODEL_REGISTRY


@MODEL_REGISTRY.register("segformer")
def _build_segformer(cfg: dict) -> nn.Module:
    import segmentation_models_pytorch as smp

    weights = cfg.get("encoder_weights", "imagenet")
    if str(weights).lower() in ("none", "", "random"):
        weights = None
    return smp.Segformer(
        encoder_name=str(cfg.get("encoder_name", "mit_b0")),
        encoder_weights=weights,
        in_channels=int(cfg.get("in_channels", 1)),
        classes=int(cfg.get("classes", 1)),
    )
