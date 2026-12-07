"""Noise-sweep evaluation -- replicates ``predict_noise_sweep_v02.py`` logic
correctly (and without importing it; the predict scripts mutate env/argv at
import time, and v02's ``main`` is additionally broken -- it calls
``rows_from_arrays`` without the required ``mask`` arg and on un-concatenated
lists).

``run_noise_sweep(ckpt, cfg, eval_dir)`` runs the model over the clean baseline
plus the photon-noise sweep grid (the test-mode composable dataset), computes
per-image masked MSE/MAE/RMSE (+ physical-scale variants), and writes:
    * noise_sweep_per_sample.csv          (one row per sample x noise level)
    * noise_sweep_summary_by_magnitude.csv (mean per noise level)
    * noise_sweep_meta.json

Metrics are computed streaming (per item, using the flat index the dataset
returns) so we never stack the full (n_levels, n_samples, H, W) array in RAM.
"""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

PER_SAMPLE_FIELDS = [
    "sample_index", "split", "has_noise", "noise_level",
    "mse", "mae", "rmse", "mae_scaled", "rmse_scaled",
    "rmse_scaled_e1",
]
SUMMARY_FIELDS = [
    "has_noise", "noise_level", "n_samples",
    "mse_mean", "mae_mean", "rmse_mean", "mae_scaled_mean", "rmse_scaled_mean",
    "rmse_scaled_mean_e1",
]


def per_image_metrics(pred: np.ndarray, true: np.ndarray, metric_divisor: float,
                      mask: Optional[np.ndarray]) -> Dict[str, float]:
    """pred/true in model tensor scale (mir / val_metric_divisor)."""
    if mask is not None:
        pred = pred[mask]
        true = true[mask]
    else:
        pred = pred.reshape(-1)
        true = true.reshape(-1)
    diff = pred.astype(np.float64) - true.astype(np.float64)
    mse = float(np.mean(diff ** 2))
    mae = float(np.mean(np.abs(diff)))
    rmse = float(np.sqrt(mse))
    div = metric_divisor if metric_divisor != 0 else 1.0
    return {"mse": mse, "mae": mae, "rmse": rmse,
            "mae_scaled": mae * div, "rmse_scaled": rmse * div}


def _load_mask(cfg: Dict[str, Any], hw) -> Optional[np.ndarray]:
    mask_file = cfg.get("mask_file")
    if not mask_file:
        return None
    mpath = Path(cfg["data_dir"]) / mask_file
    if not mpath.is_file():
        return None
    mask = np.load(mpath)
    mask = np.asarray(mask).astype(bool)
    if mask.shape != tuple(hw):
        print(f"[evaluate] mask shape {mask.shape} != image {tuple(hw)}; ignoring mask")
        return None
    erode_px = int(cfg.get("mask_erode_px", 0) or 0)
    if erode_px > 0:
        from scipy.ndimage import binary_erosion
        mask = binary_erosion(mask, iterations=erode_px)
    return mask


def _write_per_sample(path: Path, rows: List[Dict[str, Any]]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=PER_SAMPLE_FIELDS)
        w.writeheader()
        w.writerows(rows)


def _write_summary(path: Path, rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    buckets: Dict[tuple, List[Dict[str, Any]]] = defaultdict(list)
    for r in rows:
        buckets[(int(r["has_noise"]), str(r["noise_level"]))].append(r)

    def _sort_key(kv):
        has_noise, lvl = kv[0]
        return (has_noise, float("inf") if lvl == "" else float(lvl))

    summary: List[Dict[str, Any]] = []
    for (has_noise, lvl), group in sorted(buckets.items(), key=_sort_key):
        summary.append({
            "has_noise": has_noise,
            "noise_level": lvl,
            "n_samples": len(group),
            "mse_mean": float(np.mean([g["mse"] for g in group])),
            "mae_mean": float(np.mean([g["mae"] for g in group])),
            "rmse_mean": float(np.mean([g["rmse"] for g in group])),
            "mae_scaled_mean": float(np.mean([g["mae_scaled"] for g in group])),
            "rmse_scaled_mean": float(np.mean([g["rmse_scaled"] for g in group])),
            "rmse_scaled_mean_e1": float(np.mean([g["rmse_scaled_e1"] for g in group])),
        })
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=SUMMARY_FIELDS)
        w.writeheader()
        w.writerows(summary)
    return summary


def _load_model(ckpt_path: str, cfg: Dict[str, Any]):
    from .refbridge import ref
    from .registry import load_plugins
    load_plugins()
    litmodule = str(cfg.get("litmodule", "default")).lower()
    if litmodule in ("default", "ref", "lit"):
        return ref.LitCamMirUNet.load_from_checkpoint(ckpt_path, map_location="cpu", strict=True)
    from .litmodule import BenchLitModule
    return BenchLitModule.load_from_checkpoint(ckpt_path, map_location="cpu", strict=True)


def run_noise_sweep(
    ckpt_path: str | Path,
    cfg: Dict[str, Any],
    eval_dir: str | Path,
    *,
    device: Optional[str] = None,
) -> Dict[str, Any]:
    import torch

    from .datamodule import BenchDataModule

    eval_dir = Path(eval_dir)
    eval_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = str(ckpt_path)

    model = _load_model(ckpt_path, cfg)
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model = model.to(dev).eval()

    dm = BenchDataModule(cfg)
    dm.setup("test")
    test_ds = dm.test_dataset
    loader = dm.test_dataloader()

    metric_divisor = float(cfg.get("val_metric_divisor", 1.0))
    h, w = int(test_ds.cam.shape[1]), int(test_ds.cam.shape[2])
    mask = _load_mask(cfg, (h, w))                       # full pupil (erode 0)
    mask_e1 = _load_mask({**cfg, "mask_erode_px": 1}, (h, w))

    # If the dataset padded images (so a /32-architecture could run), crop the
    # model output + target back to the original (h, w) valid region before
    # metrics, so the physical RMSE and the (h, w) mask apply to real pixels only.
    pb_h, pa_h, pb_w, pa_w = getattr(test_ds, "pad", (0, 0, 0, 0))
    do_crop = (pb_h, pa_h, pb_w, pa_w) != (0, 0, 0, 0)

    rows: List[Dict[str, Any]] = []
    with torch.no_grad():
        for batch in loader:
            x, y, idxs = batch
            out = model(x.to(dev, non_blocking=True))
            # The joint Zernike model (litmodule=zernike) returns a dict with the
            # pixel map under "map" plus the coeff head; pixel models return the
            # map tensor directly. Reduce both to the map tensor for metrics.
            if isinstance(out, dict):
                out = out["map"]
            pred = out.cpu().numpy()
            y_np = y.numpy()
            idxs = idxs.numpy()
            for b in range(len(idxs)):
                flat = int(idxs[b])
                level_i, sample_i = test_ds.idxs[flat]
                level = float(test_ds.levels[level_i])
                global_i = int(test_ds.indices[sample_i])
                p, t = pred[b, 0], y_np[b, 0]
                if do_crop:
                    p = p[pb_h:p.shape[0] - pa_h, pb_w:p.shape[1] - pa_w]
                    t = t[pb_h:t.shape[0] - pa_h, pb_w:t.shape[1] - pa_w]
                m = per_image_metrics(p, t, metric_divisor, mask)
                m1 = per_image_metrics(p, t, metric_divisor, mask_e1)
                rows.append({
                    "sample_index": global_i,
                    "split": "val",
                    "has_noise": int(level > 0),
                    "noise_level": "" if level <= 0 else f"{level:.4g}",
                    **m,
                    "rmse_scaled_e1": m1["rmse_scaled"],
                })

    per_sample_csv = eval_dir / "noise_sweep_per_sample.csv"
    summary_csv = eval_dir / "noise_sweep_summary_by_magnitude.csv"
    _write_per_sample(per_sample_csv, rows)
    summary = _write_summary(summary_csv, rows)

    n_samples = test_ds.n_samples
    n_conditions = len(test_ds.levels)
    meta = {
        "checkpoint": ckpt_path,
        "noise_model": cfg.get("noise_model"),
        "input_transform": cfg.get("input_transform"),
        "target_transform": cfg.get("target_transform"),
        "n_samples_evaluated": n_samples,
        "n_conditions": n_conditions,
        "levels": [float(v) for v in test_ds.levels],
        "min_sm": cfg.get("min_sm"),
        "max_sm": cfg.get("max_sm"),
        "sm_step": cfg.get("sm_step"),
        "val_metric_divisor": metric_divisor,
        "mask_file": cfg.get("mask_file") if mask is not None else None,
        "preprocessing": f"{cfg.get('input_transform')} input, {cfg.get('target_transform')} target",
        "files": {
            "per_sample": per_sample_csv.name,
            "summary_by_magnitude": summary_csv.name,
        },
    }
    with open(eval_dir / "noise_sweep_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)

    # ----- aggregate (clean + representative noise levels) for the leaderboard -----
    clean = next((s for s in summary if int(s["has_noise"]) == 0), None)
    noisy = sorted(
        (s for s in summary if int(s["has_noise"]) == 1),
        key=lambda s: float(s["noise_level"]),
    )
    rmse_at = {}
    if noisy:
        for tag, s in (("min", noisy[0]), ("mid", noisy[len(noisy) // 2]), ("max", noisy[-1])):
            rmse_at[tag] = {"noise_level": s["noise_level"], "rmse_scaled": s["rmse_scaled_mean"]}

    # Mean masked RMSE over ALL swept noise levels (S.M. min..max, i.e. every
    # has_noise=1 row) -- the whole-sweep-averaged pupil error on the val fold.
    sweep_rmse_scaled = (
        float(np.mean([s["rmse_scaled_mean"] for s in noisy])) if noisy else None
    )
    sweep_rmse_scaled_e1 = (
        float(np.mean([s["rmse_scaled_mean_e1"] for s in noisy])) if noisy else None
    )

    return {
        "status": "done",
        "summary_csv": str(summary_csv),
        "per_sample_csv": str(per_sample_csv),
        "n_samples_evaluated": n_samples,
        "n_conditions": n_conditions,
        "clean_rmse_scaled": (clean["rmse_scaled_mean"] if clean else None),
        "clean_rmse_scaled_e1": (clean["rmse_scaled_mean_e1"] if clean else None),
        "clean_rmse_mean": (clean["rmse_mean"] if clean else None),
        "rmse_scaled_at": rmse_at,
        "sweep_rmse_scaled": sweep_rmse_scaled,
        "sweep_rmse_scaled_e1": sweep_rmse_scaled_e1,
    }
