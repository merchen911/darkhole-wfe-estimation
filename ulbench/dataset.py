"""Composable cam->mir dataset built from pluggable parts.

``ComposableCamMirDataset`` is assembled from four injected pieces:
    * a data source (``cam`` / ``mir`` arrays, optionally memory-mapped)
    * a :class:`~ulbench.noise_base.NoiseModel`
    * an input transform  (callable np->np)
    * a target transform  (callable np->np)

With the default registry entries (photon noise + log1p_div10 input + div
target) it reproduces the reference ``CamMirDatasetWithNoise`` behavior; swap any
piece to change the experiment. ``verify_parity.py`` checks the equivalence.

Memory: ``cam`` / ``mir`` may be ``np.memmap`` arrays and the dataset indexes
them lazily per item via an ``indices`` subset, so a train/val split does not
copy the full ~1.2 GB arrays into RAM.
"""

from __future__ import annotations

from itertools import product
from typing import Callable, Optional

import numpy as np
import torch
from torch.utils.data import Dataset

from .noise_base import NoiseModel


class ComposableCamMirDataset(Dataset):
    def __init__(
        self,
        cam: np.ndarray,
        mir: np.ndarray,
        noise: NoiseModel,
        input_tf: Callable[[np.ndarray], np.ndarray],
        target_tf: Callable[[np.ndarray], np.ndarray],
        *,
        indices: Optional[np.ndarray] = None,
        mode: str = "train",
        seed: Optional[int] = None,
        pad_to_multiple: Optional[int] = None,
        pad_mode: str = "reflect",
    ) -> None:
        assert mode in ("train", "val", "test"), f"bad mode {mode!r}"
        if cam.shape != mir.shape:
            raise ValueError(f"shape mismatch: cam {cam.shape} vs mir {mir.shape}")
        if cam.ndim != 3:
            raise ValueError(f"expected (N,H,W), got {cam.shape}")

        self.cam = cam
        self.mir = mir
        self.noise = noise
        self.input_tf = input_tf
        self.target_tf = target_tf
        self.mode = mode
        self._seed = seed

        # Optional spatial padding so architectures that require H,W divisible by
        # a factor (smp MAnet / Unet++ need /32) accept the native 180x180 data.
        # Both input and target are padded symmetrically (default reflect, which
        # preserves the central pixels exactly and avoids hard zero edges); the
        # central orig-size region is recovered for metrics in evaluate.py.
        H, W = int(cam.shape[1]), int(cam.shape[2])
        self.orig_hw = (H, W)
        self.pad_mode = pad_mode
        if pad_to_multiple and int(pad_to_multiple) > 1:
            m = int(pad_to_multiple)
            tH = ((H + m - 1) // m) * m
            tW = ((W + m - 1) // m) * m
            pbh, pbw = (tH - H) // 2, (tW - W) // 2
            pah, paw = tH - H - pbh, tW - W - pbw
            self.pad = (pbh, pah, pbw, paw)            # (top, bottom, left, right)
            self._pad_width = ((pbh, pah), (pbw, paw))  # for np.pad
            self.padded_hw = (tH, tW)
        else:
            self.pad = (0, 0, 0, 0)
            self._pad_width = None
            self.padded_hw = (H, W)

        self.indices = (
            np.arange(len(cam)) if indices is None else np.asarray(indices)
        )
        self.n_samples = len(self.indices)

        if mode == "test":
            # Sweep grid (clean baseline 0.0 first), identical structure to the
            # reference test mode. `stellar_mags` kept as an alias for code that
            # expects the reference attribute name.
            self.levels = np.asarray(noise.sweep_levels(), dtype=np.float64)
            self.stellar_mags = self.levels
            self.idxs = list(product(range(len(self.levels)), range(self.n_samples)))
        else:
            self.levels = None
            self.stellar_mags = None
            self.idxs = list(range(self.n_samples))

    def __len__(self) -> int:
        return len(self.idxs)

    def _rng(self, pos: int) -> Optional[np.random.Generator]:
        """Per-item generator when seeded; None reproduces the reference's
        non-deterministic behavior (global RNG + fresh default_rng)."""
        if self._seed is None:
            return None
        return np.random.default_rng(int(self._seed) * 1_000_003 + int(pos))

    def __getitem__(self, idx: int):
        rng = self._rng(idx)
        if self.mode == "test":
            level_i, sample_i = self.idxs[idx]
            level = float(self.levels[level_i])
        else:
            sample_i = self.idxs[idx]
            level = self.noise.sample_level(rng)

        i = int(self.indices[sample_i])

        x = self.noise.apply(np.asarray(self.cam[i]), level, rng)
        x = self.input_tf(x)
        y = self.target_tf(np.asarray(self.mir[i]))

        if self._pad_width is not None:
            x = np.pad(x, self._pad_width, mode=self.pad_mode)
            y = np.pad(y, self._pad_width, mode=self.pad_mode)

        x = torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32)).unsqueeze(0)
        y = torch.from_numpy(np.ascontiguousarray(y, dtype=np.float32)).unsqueeze(0)

        if self.mode == "test":
            return x, y, idx
        return x, y
