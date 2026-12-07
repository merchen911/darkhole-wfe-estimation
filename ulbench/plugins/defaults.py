"""Default registry entries -- delegate to the read-only reference pipeline.

These reproduce the *current* behavior of ``reference/``
bit-for-bit (the input/target preprocessing, the photon-noise scheme, the model
builder, the loss, and the LightningModule) by calling the reference code via
:mod:`ulbench.refbridge`. They are the baseline against which custom plugins are
swapped, and the reason ``verify_parity.py`` can assert equivalence.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import torch.nn as nn

from ..noise_base import NoiseModel
from ..refbridge import ref
from ..registry import (
    INPUT_TF_REGISTRY,
    LITMODULE_REGISTRY,
    LOSS_REGISTRY,
    MODEL_REGISTRY,
    NOISE_REGISTRY,
    TARGET_TF_REGISTRY,
)


# ---------------------------------------------------------------------------
# Model -- delegate to reference build_unet (smp Unet / Unet++ / MAnet)
# ---------------------------------------------------------------------------
def _normalize_encoder_keys(cfg: dict) -> dict:
    """Work around the reference key bug: config.yaml writes ``encoder_types``
    (plural) but ``build_unet`` reads ``encoder_type`` (singular)."""
    out = dict(cfg)
    if "encoder_type" not in out and "encoder_types" in out:
        out["encoder_type"] = out["encoder_types"]
    return out


@MODEL_REGISTRY.register("unet_smp", aliases=["default", "smp"])
def _build_unet(cfg: dict) -> nn.Module:
    return ref.build_unet(_normalize_encoder_keys(cfg))


# ---------------------------------------------------------------------------
# Noise -- photon (shot) noise from stellar magnitude, via reference statics
# ---------------------------------------------------------------------------
class PhotonNoise(NoiseModel):
    """Photon/shot noise identical to ``CamMirDatasetWithNoise.add_noise``.

    Reuses the reference static methods so the math is the single source of
    truth: ``fn_photons_per_frame`` -> ``scale_psf_to_photons`` ->
    ``addPhotonNoise`` (Poisson for low counts, Gaussian approx above thresh).
    """

    name = "photon"

    def __init__(self, cfg: dict) -> None:
        self.min_sm = float(cfg.get("min_sm", 3.0))
        self.max_sm = float(cfg.get("max_sm", 5.0))
        self.sm_step = float(cfg.get("sm_step", 0.1))
        self.zero_mag_flux = float(cfg.get("zero_mag_flux", ref.DEFAULT_ZERO_MAG_FLUX))
        self.exposure_time = float(cfg.get("exposure_time", ref.DEFAULT_EXPOSURE_TIME))
        self.thresh = float(cfg.get("photon_thresh", 1e6))
        self._DS = ref.CamMirDatasetWithNoise

    def sample_level(self, rng: np.random.Generator) -> float:
        # Reference uses the global numpy RNG (np.random.uniform); we use the
        # passed generator so seeded runs are reproducible. When the dataset
        # passes rng=None it falls back to the global RNG to match reference.
        if rng is None:
            return float(np.random.uniform(self.min_sm, self.max_sm))
        return float(rng.uniform(self.min_sm, self.max_sm))

    def sweep_levels(self) -> np.ndarray:
        # IDENTICAL grid to the reference test mode:
        # [0] (clean) + arange(min, max, step) + [max]
        return np.concatenate(
            [[0.0], np.arange(self.min_sm, self.max_sm, self.sm_step), [self.max_sm]]
        )

    def apply(self, x: np.ndarray, level: float, rng: Optional[np.random.Generator]) -> np.ndarray:
        if level is None or float(level) <= 0.0:
            return np.asarray(x)
        photons = self._DS.fn_photons_per_frame(
            float(level), self.zero_mag_flux, self.exposure_time
        )
        scaled = self._DS.scale_psf_to_photons(x, photons)
        return self._DS.addPhotonNoise(scaled, thresh=self.thresh, rng=rng)


@NOISE_REGISTRY.register("photon", aliases=["default"])
def _photon(cfg: dict) -> PhotonNoise:
    return PhotonNoise(cfg)


class NoNoise(NoiseModel):
    """Pass-through: no corruption (equivalent to the clean CamMirDataset path)."""

    name = "none"

    def sample_level(self, rng):  # noqa: D401
        return 0.0

    def sweep_levels(self) -> np.ndarray:
        return np.array([0.0])

    def apply(self, x, level, rng):
        return np.asarray(x)


@NOISE_REGISTRY.register("none", aliases=["clean", "identity"])
def _no_noise(cfg: dict) -> NoNoise:
    return NoNoise()


# ---------------------------------------------------------------------------
# Input / target transforms -- the reference's hardcoded preprocessing
# ---------------------------------------------------------------------------
@INPUT_TF_REGISTRY.register("log1p_div10", aliases=["default"])
def _input_log1p_div10(cfg: dict):
    def tf(x: np.ndarray) -> np.ndarray:
        return (np.log1p(x) / 10.0).astype(np.float32)

    return tf


@INPUT_TF_REGISTRY.register("identity")
def _input_identity(cfg: dict):
    return lambda x: np.asarray(x, dtype=np.float32)


@TARGET_TF_REGISTRY.register("div", aliases=["default", "div_2e-7"])
def _target_div(cfg: dict):
    # Reference hardcodes mir / 2e-7. val_metric_divisor is also 2e-7 by design,
    # so target scale and metric divisor coincide. Allow an explicit override.
    div = float(cfg.get("target_divisor", cfg.get("val_metric_divisor", 2e-7)))

    def tf(y: np.ndarray) -> np.ndarray:
        return np.asarray(y, dtype=np.float32) / div

    return tf


# ---------------------------------------------------------------------------
# Loss -- mirror LitCamMirUNet's choices (consumed only by litmodule=bench)
# ---------------------------------------------------------------------------
@LOSS_REGISTRY.register("mse")
def _mse(cfg: dict) -> nn.Module:
    return nn.MSELoss()


@LOSS_REGISTRY.register("l1", aliases=["mae"])
def _l1(cfg: dict) -> nn.Module:
    return nn.L1Loss()


# ---------------------------------------------------------------------------
# LightningModule
#   default -> reuse reference LitCamMirUNet verbatim (checkpoint-compatible
#              with predict_noise_sweep_v02; model+loss varied via cfg).
#   bench   -> registry-driven module (custom model/loss) -- defined lazily to
#              avoid importing torch-heavy code unless requested.
# ---------------------------------------------------------------------------
@LITMODULE_REGISTRY.register("default", aliases=["ref", "lit"])
def _lit_default(cfg: dict):
    # PatchedLitCamMirUNet == reference LitCamMirUNet with an fp32-safe val_rmse
    # (the reference logs val_rmse via an fp16 `pred * 2e-7` that underflows to a
    # ~13.7nm quantization floor; see ulbench/patched_litmodule.py). state_dict is
    # identical, so old checkpoints still load.
    from ..patched_litmodule import PatchedLitCamMirUNet

    return PatchedLitCamMirUNet(_normalize_encoder_keys(cfg))


@LITMODULE_REGISTRY.register("bench")
def _lit_bench(cfg: dict):
    from ..litmodule import BenchLitModule

    return BenchLitModule(cfg)


@LITMODULE_REGISTRY.register("zernike")
def _lit_zernike(cfg: dict):
    from ..zernike_litmodule import ZernikeLitModule
    return ZernikeLitModule(cfg)


@LITMODULE_REGISTRY.register("zernike_constraint")
def _lit_zernike_constraint(cfg: dict):
    from ..zernike_litmodule import ZernikeConstraintLitModule
    return ZernikeConstraintLitModule(cfg)
