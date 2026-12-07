"""Example ALTERNATIVE preprocessing transforms.

Drop-in input transforms showing how to swap the (otherwise hardcoded)
preprocessing without touching the reference code. Select from the CSV with
``input_transform=zscore`` (or ``asinh`` / ``sqrt``). These are registered as
input transforms but the same pattern works for ``target_transform``.

Each factory returns a pure ``np.ndarray -> np.ndarray`` callable.
"""

from __future__ import annotations

import numpy as np

from ..registry import INPUT_TF_REGISTRY


@INPUT_TF_REGISTRY.register("zscore", aliases=["standardize"])
def _zscore(cfg: dict):
    """Per-image standardization: (x - mean) / std.

    ``zscore_clip`` (default 20) bounds the output to +/- k sigma. Without it a
    tile with tiny std produces extreme z-values that overflow fp16 in deep
    decoders (MAnet/Unet++) -> NaN loss. Set 0 to disable clipping.
    """
    eps = float(cfg.get("zscore_eps", 1e-8))
    clip = float(cfg.get("zscore_clip", 20.0))

    def tf(x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64)
        z = (x - x.mean()) / (x.std() + eps)
        if clip > 0:
            z = np.clip(z, -clip, clip)
        return z.astype(np.float32)

    return tf


@INPUT_TF_REGISTRY.register("anscombe", aliases=["vst"])
def _anscombe(cfg: dict):
    """Anscombe variance-stabilizing transform: 2*sqrt(x + 3/8).

    The classical VST for Poisson (photon shot) noise -- it maps Poisson data to
    approximately unit-variance Gaussian, which is exactly the noise regime of
    these camera frames. A principled stretch for photon-noise denoising.
    """
    def tf(x: np.ndarray) -> np.ndarray:
        x = np.clip(np.asarray(x, dtype=np.float64), 0.0, None)
        return (2.0 * np.sqrt(x + 0.375)).astype(np.float32)

    return tf


@INPUT_TF_REGISTRY.register("asinh")
def _asinh(cfg: dict):
    """arcsinh stretch: asinh(x / scale). Gentler than log for low counts."""
    scale = float(cfg.get("asinh_scale", 1.0))

    def tf(x: np.ndarray) -> np.ndarray:
        return np.arcsinh(np.asarray(x, dtype=np.float64) / scale).astype(np.float32)

    return tf


@INPUT_TF_REGISTRY.register("sqrt")
def _sqrt(cfg: dict):
    """Square-root stretch (Anscombe-like): sqrt(max(x, 0))."""

    def tf(x: np.ndarray) -> np.ndarray:
        return np.sqrt(np.clip(np.asarray(x, dtype=np.float64), 0.0, None)).astype(np.float32)

    return tf
