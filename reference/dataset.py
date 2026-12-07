"""Paired prep_cam -> prep_mir dataset."""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

from itertools import product



DEFAULT_ZERO_MAG_FLUX = 3.9e10
DEFAULT_EXPOSURE_TIME = 1e-3





class CamMirDataset(Dataset):
    """Paired regression: prep_cam (input) -> prep_mir (target)."""

    def __init__(
        self,
        data_dir: str | Path,
        cam_file: str = "prep_cam.npy",
        mir_file: str = "prep_mir.npy",
        indices: np.ndarray | list[int] | None = None,
    ) -> None:
        data_dir = Path(data_dir)
        self.cam = np.load(data_dir / cam_file, mmap_mode="r")
        self.mir = np.load(data_dir / mir_file, mmap_mode="r")

        if self.cam.shape != self.mir.shape:
            raise ValueError(
                f"Shape mismatch: cam {self.cam.shape} vs mir {self.mir.shape}"
            )
        if len(self.cam.shape) != 3:
            raise ValueError(f"Expected (N, H, W), got {self.cam.shape}")

        self.indices = (
            np.arange(len(self.cam)) if indices is None else np.asarray(indices)
        )

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        i = int(self.indices[idx])
        
        x = self.cam[i]
        x = np.log1p(x) / 10
        x = x.astype(np.float32)
        x = torch.from_numpy(x).unsqueeze(0)

        y = self.mir[i].astype(np.float32) / 2e-7
        y = torch.from_numpy(y).unsqueeze(0)
        return x, y






class CamMirDatasetWithNoise(Dataset):
    """Paired regression: prep_cam (input) -> prep_mir (target)."""

    def __init__(
        self,
        cam: np.ndarray,
        mir: np.ndarray,
        min_sm: float = 3.0,
        max_sm: float = 5.0,
        mode: str = 'train',
        d_stellar_mags: float = .1
    ) -> None:
        self.min_sm = min_sm
        self.max_sm = max_sm
        self.cam = cam
        self.mir = mir
        self.mode = mode

        assert mode in ['train', 'val', 'test'], f"Invalid mode: {mode}; choose from ['train', 'val', 'test']"
        if self.cam.shape != self.mir.shape:
            raise ValueError(
                f"Shape mismatch: cam {self.cam.shape} vs mir {self.mir.shape}"
            )
        if len(self.cam.shape) != 3:
            raise ValueError(f"Expected (N, H, W), got {self.cam.shape}")


        if self.mode == 'test':
            self.stellar_mags = np.concatenate([[0], np.arange(self.min_sm, self.max_sm, d_stellar_mags), [self.max_sm]])
            self.idxs = list(product(range(len(self.stellar_mags)), range(len(self.cam))))

        else:
            self.idxs = list(range(len(self.cam)))


    def add_noise(
        self,
        x: np.ndarray,
        stellar_magnitude: float,
        rng: Optional[np.random.Generator] = None,
    ) -> np.ndarray:
        if stellar_magnitude > 0:
            photons_per_frame = self.fn_photons_per_frame(stellar_magnitude)
            x = self.scale_psf_to_photons(x, photons_per_frame)
            x = self.addPhotonNoise(x, rng=rng)
        return x


    @staticmethod
    def fn_photons_per_frame(
        stellar_magnitude: float = 3.0,
        zero_magnitude_flux: float = DEFAULT_ZERO_MAG_FLUX,
        exposure_time: float = DEFAULT_EXPOSURE_TIME
    ) -> float:
        return zero_magnitude_flux * 10**(-0.4 * stellar_magnitude) * exposure_time


    @staticmethod
    def scale_psf_to_photons(psf: np.ndarray, total_photons: float) -> np.ndarray:
        psf = np.asarray(psf, dtype=np.float64)
        total = float(psf.sum())
        if total <= 0:
            raise ValueError("PSF sum must be positive")
        return psf / total * total_photons


    @staticmethod
    def addPhotonNoise(
        psf: np.ndarray,
        thresh: float = 1e6,
        rng: Optional[np.random.Generator] = None,
    ) -> np.ndarray:
        if rng is None:
            rng = np.random.default_rng()
        large = psf > thresh
        small = ~large
        n = np.zeros_like(psf)
        n[large] = np.round(
            psf[large]
            + rng.normal(size=int(np.sum(large))) * np.sqrt(psf[large])
        )
        n[small] = rng.poisson(psf[small], size=int(np.sum(small)))
        return np.clip(n, 0, None)


    def __len__(self) -> int:
        return len(self.idxs)


    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.mode != 'test':
            rnd_stellar_magnitude = np.random.uniform(self.min_sm, self.max_sm)
            i = self.idxs[idx]
            x = self.add_noise(self.cam[i], rnd_stellar_magnitude, rng=None)
        else:
            mag_i, i = self.idxs[idx]
            x = self.add_noise(self.cam[i], self.stellar_mags[mag_i], rng=None)
        
        x = np.log1p(x) / 10
        x = x.astype(np.float32)
        x = torch.from_numpy(x).unsqueeze(0)

        y = self.mir[i].astype(np.float32) / 2e-7
        y = torch.from_numpy(y).unsqueeze(0)
        if self.mode == 'test':
            return x, y, idx
        return x, y







def stellar_magnitude_grid(
    min_sm: float,
    max_sm: float,
    step: float = 0.1,
) -> np.ndarray:
    """Inclusive min..max grid with fixed step (e.g. 3.0, 3.1, ..., 10.0)."""
    if step <= 0:
        raise ValueError("step must be positive")
    n = int(round((max_sm - min_sm) / step)) + 1
    grid = min_sm + step * np.arange(n, dtype=np.float64)
    if grid[-1] > max_sm + 1e-6:
        grid = grid[:-1]
    return grid


def train_val_indices(
    n_samples: int,
    train_ratio: float = 0.9,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """Random train/val split indices."""
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n_samples)
    n_train = int(n_samples * train_ratio)
    return perm[:n_train], perm[n_train:]
