"""Photon noise plus Gaussian detector read noise (``noise_model=photon_read1``), RESULTS §8az, item 4.

The benchmark's ``photon`` model has no detector. This adds the simplest one on top of it:

    frame = max(Poisson(N(m) · I / S) + 𝒩(0, σ_r²), 0) ,   σ_r = 1 e⁻ per pixel per frame,

i.e. a read-noise-limited camera whose bias-subtracted output is floored at zero. σ_r = 1 e⁻ is a stress
level: above modern photon-counting EMCCDs and qCMOS sensors (≈ 0.1–0.4 e⁻), so an advantage that
survives it survives them. The floor keeps the network's log1p input defined; both estimators receive
the same floored frames. Photon sampling is the default model's, unchanged.
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from ..registry import NOISE_REGISTRY
from .defaults import PhotonNoise

READ_NOISE_E = 1.0


def add_read_noise(frame: np.ndarray, rng: Optional[np.random.Generator], sigma: float = READ_NOISE_E) -> np.ndarray:
    """Gaussian read noise and the zero floor, on an already photon-sampled frame (any leading shape)."""
    frame = np.asarray(frame, dtype=np.float64)
    g = (rng.standard_normal(frame.shape) if rng is not None else np.random.standard_normal(frame.shape))
    return np.clip(frame + sigma * g, 0.0, None)


class PhotonReadNoise(PhotonNoise):
    name = "photon_read1"

    def apply(self, x: np.ndarray, level: float, rng: Optional[np.random.Generator]) -> np.ndarray:
        if level is None or float(level) <= 0.0:
            return np.asarray(x)
        return add_read_noise(super().apply(x, level, rng), rng)


@NOISE_REGISTRY.register("photon_read1")
def _photon_read1(cfg: dict) -> PhotonReadNoise:
    return PhotonReadNoise(cfg)
