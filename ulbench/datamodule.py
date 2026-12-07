"""Lightning DataModule that builds the composable dataset from the registries.

Reuses the reference ``train_val_indices`` for an identical train/val split, then
constructs train / val / test ``ComposableCamMirDataset`` instances with the
noise model and transforms selected by the resolved config. The big ``.npy``
arrays are memory-mapped (``cfg['mmap']``) and indexed lazily per item.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import pytorch_lightning as pl
from torch.utils.data import DataLoader

from .dataset import ComposableCamMirDataset
from .refbridge import ref
from .registry import (
    INPUT_TF_REGISTRY,
    NOISE_REGISTRY,
    TARGET_TF_REGISTRY,
    load_plugins,
)


class BenchDataModule(pl.LightningDataModule):
    def __init__(self, cfg: Dict[str, Any]) -> None:
        super().__init__()
        load_plugins()
        self.cfg = cfg
        self.train_dataset: Optional[ComposableCamMirDataset] = None
        self.val_dataset: Optional[ComposableCamMirDataset] = None
        self.test_dataset: Optional[ComposableCamMirDataset] = None
        self.val_global_indices: Optional[np.ndarray] = None

    # -- component construction (registry-driven) --
    def _make_components(self):
        noise = NOISE_REGISTRY.create(self.cfg["noise_model"], self.cfg)
        input_tf = INPUT_TF_REGISTRY.create(self.cfg["input_transform"], self.cfg)
        target_tf = TARGET_TF_REGISTRY.create(self.cfg["target_transform"], self.cfg)
        return noise, input_tf, target_tf

    def setup(self, stage: Optional[str] = None) -> None:
        cfg = self.cfg
        data_dir = Path(cfg["data_dir"])
        mmap_mode = "r" if bool(cfg.get("mmap", True)) else None
        cam = np.load(data_dir / cfg.get("cam_file", "raw_cam.npy"), mmap_mode=mmap_mode)
        mir = np.load(data_dir / cfg.get("mir_file", "raw_mir.npy"), mmap_mode=mmap_mode)

        n_samples = int(cam.shape[0])
        n_folds = int(cfg.get("n_folds", 1) or 1)
        if n_folds > 1:
            # k-fold cross-validation split. Shuffle the sample indices ONCE with
            # the (fold-invariant) seed, partition into k near-equal folds, then
            # hold out fold ``cfg['fold']`` as val and use the rest as train.
            # Because every fold shares the same shuffle, across the k runs each
            # sample is validated in exactly one fold. ``train_ratio`` is unused
            # in this mode (the fold count fixes the val fraction at ~1/k).
            fold = int(cfg.get("fold", 0) or 0)
            if not 0 <= fold < n_folds:
                raise ValueError(f"fold {fold} out of range for n_folds={n_folds}")
            groups_file = cfg.get("fold_groups_file")
            if groups_file:
                # Group-aware split (KASI amplitude sets, RESULTS §8ao): several frames share one wavefront
                # direction, given per sample in ``fold_groups_file`` (0-based group id, e.g. the source index
                # into the original 10,000-direction cube). The SAME seeded permutation is applied to the
                # GROUPS, so a group's fold equals that direction's fold in the 10,000-sample benchmark and no
                # direction is ever on both sides of the split.
                g = np.load(data_dir / groups_file).astype(np.int64)
                if g.shape != (n_samples,) or g.min() < 0:
                    raise ValueError(f"{groups_file}: need one non-negative group id per sample, got {g.shape}")
                n_groups = int(g.max()) + 1
                perm = np.random.default_rng(int(cfg.get("seed", 42))).permutation(n_groups)
                val_groups = np.array_split(perm, n_folds)[fold]
                in_val = np.isin(g, val_groups)
                val_idx = np.flatnonzero(in_val)
                train_idx = np.flatnonzero(~in_val)
            else:
                perm = np.random.default_rng(int(cfg.get("seed", 42))).permutation(n_samples)
                parts = np.array_split(perm, n_folds)
                val_idx = parts[fold]
                train_idx = np.concatenate([parts[j] for j in range(n_folds) if j != fold])
        else:
            train_idx, val_idx = ref.train_val_indices(
                n_samples,
                train_ratio=float(cfg.get("train_ratio", 0.9)),
                seed=int(cfg.get("seed", 42)),
            )
        self.val_global_indices = np.asarray(val_idx, dtype=np.int64)

        noise, input_tf, target_tf = self._make_components()
        seed = cfg.get("seed")
        common = dict(
            noise=noise, input_tf=input_tf, target_tf=target_tf,
            pad_to_multiple=cfg.get("pad_to_multiple"),
            pad_mode=str(cfg.get("pad_mode", "reflect")),
        )

        self.train_dataset = ComposableCamMirDataset(
            cam, mir, indices=train_idx, mode="train", seed=None, **common
        )
        self.val_dataset = ComposableCamMirDataset(
            cam, mir, indices=val_idx, mode="val", seed=None, **common
        )
        # Test/eval dataset is the noise sweep over the val split. It is seeded
        # so the sweep is reproducible across re-evaluations of a checkpoint.
        # eval_max_samples optionally caps the number of val samples swept (the
        # sweep cost is n_levels * n_samples, so this bounds evaluation time).
        test_idx = val_idx
        cap = cfg.get("eval_max_samples")
        if cap is not None and int(cap) > 0:
            test_idx = val_idx[: int(cap)]
        self.test_dataset = ComposableCamMirDataset(
            cam, mir, indices=test_idx, mode="test",
            seed=(int(seed) if seed is not None else None), **common
        )

    def _loader_kwargs(self, **extra) -> dict:
        num_workers = int(self.cfg.get("num_workers", 4))
        kwargs = {
            "batch_size": int(self.cfg.get("batch_size", 16)),
            "num_workers": num_workers,
            "pin_memory": num_workers > 0,
        }
        if num_workers > 0:
            kwargs["persistent_workers"] = True
        kwargs.update(extra)
        return kwargs

    def train_dataloader(self) -> DataLoader:
        return DataLoader(self.train_dataset, shuffle=True, **self._loader_kwargs())

    def val_dataloader(self) -> DataLoader:
        return DataLoader(self.val_dataset, shuffle=False, **self._loader_kwargs())

    def test_dataloader(self) -> DataLoader:
        return DataLoader(self.test_dataset, shuffle=False, **self._loader_kwargs())
