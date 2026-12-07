"""Base interface for swappable noise models.

A noise model turns a clean image into a corrupted one at a given *level*, and
defines the set of levels to sweep over at evaluation time. ``level == 0`` is
the convention for the clean / no-noise baseline (the first entry of the sweep
grid), matching the reference pipeline where ``add_noise`` is a no-op when the
stellar magnitude is ``<= 0``.

For the default photon-noise model the level is the stellar magnitude; for a
custom model it can mean anything (e.g. Gaussian sigma). Evaluation reports the
level generically as ``noise_level``.
"""

from __future__ import annotations

import abc
from typing import Optional

import numpy as np


class NoiseModel(abc.ABC):
    #: short identifier, surfaced in eval metadata
    name: str = "noise"

    @abc.abstractmethod
    def sample_level(self, rng: np.random.Generator) -> float:
        """Random noise level for one train/val example."""

    @abc.abstractmethod
    def sweep_levels(self) -> np.ndarray:
        """1-D array of levels to evaluate, with the clean baseline (0.0) first."""

    @abc.abstractmethod
    def apply(
        self,
        x: np.ndarray,
        level: float,
        rng: Optional[np.random.Generator],
    ) -> np.ndarray:
        """Return a noisy copy of ``x`` at ``level`` (no-op if ``is_clean``)."""

    def is_clean(self, level: float) -> bool:
        """Whether ``level`` denotes the clean (no-noise) baseline."""
        return float(level) <= 0.0
