"""DPT (Dense Prediction Transformer) architecture (``smp.DPT``).

DPT is a 2021 dense-prediction decoder that reassembles multi-scale encoder
tokens into a full-resolution map. Like SegFormer it is a standalone smp
architecture (not a U-Net-style skip decoder), so it cannot go through
``ref.build_unet`` (unet/unet++/manet only). It is exposed here as its own model
in ``MODEL_REGISTRY`` and selected via ``encoder_type=dpt`` (``ulbench/config.py``
routes that to ``model=dpt`` + ``litmodule=bench``).

Note: ``smp.DPT`` accepts *timm* encoders only (``tu-`` prefix), e.g.
``tu-tf_efficientnetv2_s`` -- the same pretrained backbone as the e021 baseline,
so the decoder can be compared against unet++ with the encoder held fixed.
"""

from __future__ import annotations

import torch.nn as nn

from ..registry import MODEL_REGISTRY


@MODEL_REGISTRY.register("dpt")
def _build_dpt(cfg: dict) -> nn.Module:
    import segmentation_models_pytorch as smp

    weights = cfg.get("encoder_weights", "imagenet")
    if str(weights).lower() in ("none", "", "random"):
        weights = None
    return smp.DPT(
        encoder_name=str(cfg.get("encoder_name", "tu-tf_efficientnetv2_s")),
        encoder_weights=weights,
        in_channels=int(cfg.get("in_channels", 1)),
        classes=int(cfg.get("classes", 1)),
        # CNN encoders (e.g. effnetv2_s) have no prefix/cls tokens; the default
        # readout='cat' warns and expects ViT-style tokens. 'ignore' is the
        # recommended readout for token-less encoders.
        decoder_readout="ignore",
    )
