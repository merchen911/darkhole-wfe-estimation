"""Per-instance worker subprocess.

Launched by the orchestrator as::

    CUDA_VISIBLE_DEVICES=<gpu> python -m ulbench._worker --spec <spec.json>

so that exactly one GPU is visible before CUDA initializes, and a crash (OOM,
segfault, NaN) is isolated to this process and cannot take down the
orchestrator. Trains, evaluates the noise sweep, and writes ``summary.json``
(the success contract). Exit code 0 == done, non-zero == failed.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

# Ensure the package is importable when run via `-m` from the dir.
_HERE = Path(__file__).resolve().parent.parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from ulbench.evaluate import run_noise_sweep  # noqa: E402
from ulbench.ledger import LEADERBOARD_FIELDS  # noqa: E402
from ulbench.trainer import run_training  # noqa: E402


def _classify_exception(exc: Exception) -> str:
    msg = f"{type(exc).__name__}: {exc}".lower()
    if "out of memory" in msg or "cuda oom" in msg or "cublas" in msg and "alloc" in msg:
        return "oom"
    return "failed"


def _base_summary(spec: dict) -> dict:
    cfg = spec["cfg"]
    s = {k: "" for k in LEADERBOARD_FIELDS}
    s.update({
        "instance_id": spec["instance_id"],
        "exp_id": spec["exp_id"],
        "repeat_index": spec.get("repeat_index", ""),
        "fold": ("" if spec.get("fold_index") is None else spec.get("fold_index")),
        "n_folds": spec.get("n_folds", 1),
        "effective_seed": cfg.get("seed", ""),
        "run_dir": spec["run_dir"],
        "notes": spec.get("notes", ""),
        # config columns surfaced in the leaderboard
        "encoder_type": cfg.get("encoder_type", ""),
        "encoder_name": cfg.get("encoder_name", ""),
        "encoder_weights": cfg.get("encoder_weights", ""),
        "loss": cfg.get("loss", ""),
        "lr": cfg.get("lr", ""),
        "batch_size": cfg.get("batch_size", ""),
        "max_epochs": cfg.get("max_epochs", ""),
        "litmodule": cfg.get("litmodule", ""),
        "noise_model": cfg.get("noise_model", ""),
        "input_transform": cfg.get("input_transform", ""),
        "target_transform": cfg.get("target_transform", ""),
        "min_sm": cfg.get("min_sm", ""),
        "max_sm": cfg.get("max_sm", ""),
        "sm_step": cfg.get("sm_step", ""),
    })
    return s


def _write_summary(run_dir: Path, summary: dict) -> None:
    with open(run_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False, default=str)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--spec", required=True)
    args = parser.parse_args(argv)

    spec = json.loads(Path(args.spec).read_text(encoding="utf-8"))
    cfg = spec["cfg"]
    run_dir = Path(spec["run_dir"])
    run_dir.mkdir(parents=True, exist_ok=True)

    summary = _base_summary(spec)
    summary["started_at"] = datetime.now().isoformat(timespec="seconds")
    t0 = time.time()
    (run_dir / ".heartbeat").write_text(str(time.time()), encoding="utf-8")

    # ---------- TRAIN ----------
    try:
        tr = run_training(
            cfg, run_dir,
            fast_dev_run=bool(spec.get("fast_dev_run", False)),
            save_samples=bool(spec.get("save_samples", True)),
        )
    except Exception as exc:  # noqa: BLE001
        summary["status"] = _classify_exception(exc)
        summary["fail_reason"] = f"train: {type(exc).__name__}: {exc}"[:400]
        summary["ended_at"] = datetime.now().isoformat(timespec="seconds")
        summary["wall_clock_sec"] = round(time.time() - t0, 1)
        traceback.print_exc()
        _write_summary(run_dir, summary)
        return 2

    summary["best_ckpt"] = tr.get("best_ckpt") or ""
    summary["best_val_loss"] = tr.get("best_val_loss")
    summary["best_val_rmse_nm"] = tr.get("best_val_rmse_nm")
    summary["epochs_run"] = tr.get("epochs_run")

    if not tr.get("best_ckpt"):
        summary["status"] = "failed"
        summary["fail_reason"] = "no checkpoint produced"
        summary["ended_at"] = datetime.now().isoformat(timespec="seconds")
        summary["wall_clock_sec"] = round(time.time() - t0, 1)
        _write_summary(run_dir, summary)
        return 3

    bvl = tr.get("best_val_loss")
    if bvl is None or (isinstance(bvl, float) and not math.isfinite(bvl)):
        summary["status"] = "nan"
        summary["fail_reason"] = f"non-finite best_val_loss ({bvl})"
        summary["ended_at"] = datetime.now().isoformat(timespec="seconds")
        summary["wall_clock_sec"] = round(time.time() - t0, 1)
        _write_summary(run_dir, summary)
        return 4

    # ---------- EVALUATE (noise sweep) ----------
    try:
        ev = run_noise_sweep(tr["best_ckpt"], cfg, run_dir / "noise_sweep",
                             device=spec.get("eval_device"))
        summary["clean_rmse_scaled"] = ev.get("clean_rmse_scaled")
        rmse_at = ev.get("rmse_scaled_at") or {}
        summary["rmse_scaled_min"] = (rmse_at.get("min") or {}).get("rmse_scaled", "")
        summary["rmse_scaled_mid"] = (rmse_at.get("mid") or {}).get("rmse_scaled", "")
        summary["rmse_scaled_max"] = (rmse_at.get("max") or {}).get("rmse_scaled", "")
        summary["sweep_rmse_scaled"] = ev.get("sweep_rmse_scaled")
        summary["clean_rmse_scaled_e1"] = ev.get("clean_rmse_scaled_e1")
        summary["sweep_rmse_scaled_e1"] = ev.get("sweep_rmse_scaled_e1")
        summary["status"] = "done"
    except Exception as exc:  # noqa: BLE001
        # training succeeded; keep its metrics, flag eval failure (re-runnable later)
        summary["status"] = "eval_failed"
        summary["fail_reason"] = f"eval: {type(exc).__name__}: {exc}"[:400]
        traceback.print_exc()

    summary["ended_at"] = datetime.now().isoformat(timespec="seconds")
    summary["wall_clock_sec"] = round(time.time() - t0, 1)
    _write_summary(run_dir, summary)
    return 0 if summary["status"] == "done" else 5


if __name__ == "__main__":
    raise SystemExit(main())
