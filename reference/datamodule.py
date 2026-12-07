"""PyTorch Lightning DataModule for cam->mir regression."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import pytorch_lightning as pl
from torch.utils.data import DataLoader

from dataset import CamMirDataset, CamMirDatasetWithNoise, train_val_indices


class CamMirDataModule(pl.LightningDataModule):
    def __init__(self, cfg: Dict[str, Any]) -> None:
        super().__init__()
        self.cfg = cfg
        self.train_dataset: Optional[CamMirDataset] = None
        self.val_dataset: Optional[CamMirDataset] = None

    def setup(self, stage: Optional[str] = None) -> None:
        data_dir = Path(self.cfg["data_dir"])
        cam_path = data_dir / self.cfg.get("cam_file", "prep_cam.npy")
        n_samples = np.load(cam_path, mmap_mode="r").shape[0]

        train_idx, val_idx = train_val_indices(
            n_samples,
            train_ratio=float(self.cfg.get("train_ratio", 0.9)),
            seed=int(self.cfg.get("seed", 42)),
        )

        self.train_dataset = CamMirDataset(
            data_dir=data_dir,
            cam_file=self.cfg.get("cam_file", "prep_cam.npy"),
            mir_file=self.cfg.get("mir_file", "prep_mir.npy"),
            indices=train_idx,
        )
        self.val_dataset = CamMirDataset(
            data_dir=data_dir,
            cam_file=self.cfg.get("cam_file", "prep_cam.npy"),
            mir_file=self.cfg.get("mir_file", "prep_mir.npy"),
            indices=val_idx,
        )

    def _loader_kwargs(self) -> dict:
        num_workers = int(self.cfg.get("num_workers", 4))
        kwargs = {
            "batch_size": int(self.cfg.get("batch_size", 16)),
            "num_workers": num_workers,
            "pin_memory": num_workers > 0,
        }
        if num_workers > 0:
            kwargs["persistent_workers"] = True
        return kwargs

    def train_dataloader(self) -> DataLoader:
        return DataLoader(self.train_dataset, shuffle=True, **self._loader_kwargs())

    def val_dataloader(self) -> DataLoader:
        return DataLoader(self.val_dataset, shuffle=False, **self._loader_kwargs())


class CamMirDataModuleWithNoise(pl.LightningDataModule):
    """Lightning DataModule with photon noise on train/val inputs."""

    def __init__(self, cfg: Dict[str, Any]) -> None:
        super().__init__()
        self.cfg = cfg
        self.train_dataset: Optional[CamMirDatasetWithNoise] = None
        self.val_dataset: Optional[CamMirDatasetWithNoise] = None
        self.test_dataset: Optional[CamMirDatasetWithNoise] = None
        self._val_global_indices: Optional[np.ndarray] = None

    def setup(self, stage: Optional[str] = None) -> None:
        data_dir = Path(self.cfg["data_dir"])

        cam = np.load(data_dir / self.cfg.get("cam_file", "raw_cam.npy"))
        mir = np.load(data_dir / self.cfg.get("mir_file", "raw_mir.npy"))


        # cam_path = data_dir / self.cfg.get("cam_file", "prep_cam.npy")
        n_samples = cam.shape[0]

        train_idx, val_idx = train_val_indices(
            n_samples,
            train_ratio=float(self.cfg.get("train_ratio", 0.9)),
            seed=int(self.cfg.get("seed", 42)),
        )

        min_sm = float(self.cfg.get("min_sm", 3.0))
        max_sm = float(self.cfg.get("max_sm", 5.0))
        sm_step = float(self.cfg.get("sm_step", 0.1))

        

        noise_kwargs = dict(min_sm=min_sm, max_sm=max_sm, d_stellar_mags=sm_step)

        self.train_dataset = CamMirDatasetWithNoise(
            cam=cam[train_idx],
            mir=mir[train_idx],
            mode="train",
            **noise_kwargs,
        )
        self.val_dataset = CamMirDatasetWithNoise(
            cam=cam[val_idx],
            mir=mir[val_idx],
            mode="val",
            **noise_kwargs,
        )
        self.test_dataset = CamMirDatasetWithNoise(
            cam=cam[val_idx],
            mir=mir[val_idx],
            mode="test",
            **noise_kwargs,
        )
        self.predict_dataset = CamMirDatasetWithNoise(
            cam=cam[val_idx],
            mir=mir[val_idx],
            mode="test",
            **noise_kwargs,
        )
        self._val_global_indices = val_idx

    def _loader_kwargs(self) -> dict:
        num_workers = int(self.cfg.get("num_workers", 4))
        kwargs = {
            "batch_size": int(self.cfg.get("batch_size", 16)),
            "num_workers": num_workers,
            "pin_memory": num_workers > 0,
        }
        if num_workers > 0:
            kwargs["persistent_workers"] = True
        return kwargs

    def train_dataloader(self) -> DataLoader:
        return DataLoader(self.train_dataset, shuffle=True, **self._loader_kwargs())

    def val_dataloader(self) -> DataLoader:
        return DataLoader(self.val_dataset, shuffle=False, **self._loader_kwargs())

    def test_dataloader(self) -> DataLoader:
        return DataLoader(self.test_dataset, shuffle=False, **self._loader_kwargs())

    def predict_dataloader(self) -> DataLoader:
        return DataLoader(self.predict_dataset, shuffle=False, multiprocessing_context="spawn", **self._loader_kwargs())
