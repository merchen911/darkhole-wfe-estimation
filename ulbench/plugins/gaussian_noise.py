"""Example ALTERNATIVE noise plugin: additive Gaussian noise.

This is a template showing how to add a brand-new noise scheme with a single
file -- no edits to the harness core or the read-only reference code. Select it
from the CSV with ``noise_model=gaussian``.

The "level" here is a Gaussian standard deviation expressed as a fraction of the
per-image intensity scale (so it is roughly comparable across images). The sweep
grid reuses the ``min_sm``/``max_sm``/``sm_step`` columns by default (override
with ``gauss_min``/``gauss_max``/``gauss_step`` if you want a separate range).

NOTE: this is illustrative, not a physically-calibrated detector model.
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from ..noise_base import NoiseModel
from ..registry import NOISE_REGISTRY


class GaussianNoise(NoiseModel):
    name = "gaussian"

    def __init__(self, cfg: dict) -> None:
        self.min_level = float(cfg.get("gauss_min", cfg.get("min_sm", 0.05)))
        self.max_level = float(cfg.get("gauss_max", cfg.get("max_sm", 0.5)))
        self.step = float(cfg.get("gauss_step", cfg.get("sm_step", 0.05)))

    def sample_level(self, rng: np.random.Generator) -> float:
        if rng is None:
            return float(np.random.uniform(self.min_level, self.max_level))
        return float(rng.uniform(self.min_level, self.max_level))

    def sweep_levels(self) -> np.ndarray:
        return np.concatenate(
            [[0.0], np.arange(self.min_level, self.max_level, self.step), [self.max_level]]
        )

    def apply(self, x: np.ndarray, level: float, rng: Optional[np.random.Generator]) -> np.ndarray:
        if level is None or float(level) <= 0.0:
            return np.asarray(x)
        x = np.asarray(x, dtype=np.float64)
        scale = float(x.std()) or 1.0
        gen = rng if rng is not None else np.random.default_rng()
        noisy = x + gen.normal(0.0, float(level) * scale, size=x.shape)
        return np.clip(noisy, 0.0, None)


@NOISE_REGISTRY.register("gaussian", aliases=["gauss"])
def _gaussian(cfg: dict) -> GaussianNoise:
    return GaussianNoise(cfg)
