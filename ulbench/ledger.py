"""Run-ledger + leaderboard: the machine-managed state of the benchmark.

The user-edited ``experiments.csv`` is never mutated by the runner. All state
lives in ``results/`` and is the single source of truth:

  * ``ledger.csv``                  -- one row per *run-instance* (exp x repeat),
                                       with status / pid / gpu / metrics.
  * ``leaderboard.csv``             -- one row per finished instance (flat table).
  * ``leaderboard_by_condition.csv``-- per-exp mean +/- std across repeats.

All writes go through an ``fcntl`` file lock + atomic temp-rename, so a second
orchestrator (or ``--watch``) cannot corrupt the ledger.
"""

from __future__ import annotations

import contextlib
import csv
import fcntl
import hashlib
import json
import math
import os
import socket
import statistics
from pathlib import Path
from typing import Any, Dict, List, Optional

LEDGER_FIELDS = [
    "instance_id", "exp_id", "repeat_index", "fold", "n_folds", "status", "effective_seed",
    "run_dir", "config_hash", "pid", "host", "gpu", "attempt",
    "started_at", "ended_at", "wall_clock_sec",
    "best_ckpt", "best_val_loss", "best_val_rmse_nm", "fail_reason",
]

LEADERBOARD_FIELDS = [
    "instance_id", "exp_id", "repeat_index", "fold", "n_folds", "status",
    "encoder_type", "encoder_name", "encoder_weights", "loss", "lr", "batch_size",
    "max_epochs", "litmodule", "noise_model", "input_transform", "target_transform",
    "min_sm", "max_sm", "sm_step", "effective_seed",
    "best_val_loss", "best_val_rmse_nm",
    "clean_rmse_scaled", "rmse_scaled_min", "rmse_scaled_mid", "rmse_scaled_max",
    "sweep_rmse_scaled", "clean_rmse_scaled_e1", "sweep_rmse_scaled_e1",
    "epochs_run", "wall_clock_sec", "run_dir", "notes",
]

BY_CONDITION_FIELDS = [
    "exp_id", "n_folds", "n_done", "n_failed",
    "encoder_type", "encoder_name", "loss", "noise_model", "min_sm", "max_sm",
    "best_val_loss_mean", "best_val_loss_std",
    "best_val_rmse_nm_mean", "best_val_rmse_nm_std",
    "clean_rmse_scaled_mean", "clean_rmse_scaled_std",
    "rmse_scaled_max_mean", "rmse_scaled_max_std",
    "sweep_rmse_scaled_mean", "sweep_rmse_scaled_std",
    "clean_rmse_scaled_e1_mean", "clean_rmse_scaled_e1_std",
    "sweep_rmse_scaled_e1_mean", "sweep_rmse_scaled_e1_std",
    "wall_clock_sec_mean", "notes",
]

TERMINAL_OK = {"done"}
TERMINAL_FAIL = {"failed", "oom", "nan", "eval_failed"}


def instance_id(exp_id: str, idx: int, kind: str = "r") -> str:
    """Instance id = condition + a per-instance suffix.

    ``kind='r'`` for repeat instances (``e001-r00``), ``kind='f'`` for k-fold
    instances (``e001-f00``). The suffix letter keeps the two expansion schemes
    unambiguous in the ledger / leaderboard.
    """
    return f"{exp_id}-{kind}{int(idx):02d}"


def config_hash(cfg: Dict[str, Any]) -> str:
    """Stable hash of the resolved config, ignoring run-varying keys."""
    ignore = {"seed", "gpus", "exp_id", "status", "notes", "repeats", "output_dir", "fold"}
    payload = {k: v for k, v in sorted(cfg.items()) if k not in ignore}
    blob = json.dumps(payload, sort_keys=True, default=str)
    return hashlib.sha1(blob.encode("utf-8")).hexdigest()[:12]


def pid_alive(pid: Optional[int]) -> bool:
    if not pid:
        return False
    try:
        os.kill(int(pid), 0)
        return True
    except (OSError, ValueError):
        return False


@contextlib.contextmanager
def _locked(lock_path: Path):
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    f = open(lock_path, "w")
    try:
        fcntl.flock(f, fcntl.LOCK_EX)
        yield
    finally:
        fcntl.flock(f, fcntl.LOCK_UN)
        f.close()


def _read_csv(path: Path) -> List[Dict[str, str]]:
    if not path.is_file():
        return []
    with open(path, newline="", encoding="utf-8") as f:
        return [dict(r) for r in csv.DictReader(f)]


def _atomic_write_csv(path: Path, fields: List[str], rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fields})
    os.replace(tmp, path)


def _to_float(v) -> Optional[float]:
    try:
        if v in ("", None):
            return None
        return float(v)
    except (ValueError, TypeError):
        return None


class Ledger:
    def __init__(self, results_dir: str | Path) -> None:
        self.results_dir = Path(results_dir)
        self.results_dir.mkdir(parents=True, exist_ok=True)
        self.path = self.results_dir / "ledger.csv"
        self.lock_path = self.results_dir / "ledger.lock"
        self.leaderboard_path = self.results_dir / "leaderboard.csv"
        self.by_condition_path = self.results_dir / "leaderboard_by_condition.csv"

    # ---- low-level ----
    def _load(self) -> Dict[str, Dict[str, str]]:
        return {r["instance_id"]: r for r in _read_csv(self.path)}

    def _save(self, table: Dict[str, Dict[str, str]]) -> None:
        rows = sorted(table.values(), key=lambda r: r["instance_id"])
        _atomic_write_csv(self.path, LEDGER_FIELDS, rows)

    def snapshot(self) -> List[Dict[str, str]]:
        return sorted(self._load().values(), key=lambda r: r["instance_id"])

    # ---- public ops (each locks + reloads) ----
    def ensure(self, iid: str, exp_id: str, repeat: int, effective_seed: int,
               cfg_hash: str, *, fold=None, n_folds: int = 1, retry: bool = False) -> str:
        """Make sure an instance row exists; return its current status.

        Idempotent: completed instances stay 'done' (skipped on resume). Failed
        instances are requeued to 'pending' only when ``retry`` is set.
        """
        with _locked(self.lock_path):
            table = self._load()
            row = table.get(iid)
            if row is None:
                table[iid] = {
                    "instance_id": iid, "exp_id": exp_id, "repeat_index": str(repeat),
                    "fold": ("" if fold is None else str(fold)), "n_folds": str(n_folds),
                    "status": "pending", "effective_seed": str(effective_seed),
                    "run_dir": "", "config_hash": cfg_hash, "pid": "", "host": "",
                    "gpu": "", "attempt": "0", "started_at": "", "ended_at": "",
                    "wall_clock_sec": "", "best_ckpt": "", "best_val_loss": "",
                    "best_val_rmse_nm": "", "fail_reason": "",
                }
                self._save(table)
                return "pending"
            status = row.get("status", "pending")
            if status in TERMINAL_FAIL and retry:
                row["status"] = "pending"
                row["attempt"] = str(int(row.get("attempt", "0") or 0) + 1)
                row["fail_reason"] = ""
                self._save(table)
                return "pending"
            return status

    def reconcile_orphans(self) -> List[str]:
        """Mark 'running' instances whose process is gone as failed (orphaned)."""
        changed: List[str] = []
        with _locked(self.lock_path):
            table = self._load()
            host = socket.gethostname()
            for iid, row in table.items():
                if row.get("status") != "running":
                    continue
                same_host = (row.get("host", "") in ("", host))
                if same_host and not pid_alive(row.get("pid")):
                    row["status"] = "failed"
                    row["fail_reason"] = "orphaned (process gone)"
                    changed.append(iid)
            if changed:
                self._save(table)
        return changed

    def claim_next_pending(self, gpu, run_dir: str, pid: int, started_at: str,
                           order: List[str]) -> Optional[str]:
        """Atomically claim the first pending instance (in ``order``)."""
        with _locked(self.lock_path):
            table = self._load()
            for iid in order:
                row = table.get(iid)
                if row is not None and row.get("status") == "pending":
                    row["status"] = "running"
                    row["gpu"] = str(gpu)
                    row["run_dir"] = run_dir
                    row["pid"] = str(pid)
                    row["host"] = socket.gethostname()
                    row["started_at"] = started_at
                    self._save(table)
                    return iid
            return None

    def set_running_meta(self, iid: str, **kw) -> None:
        with _locked(self.lock_path):
            table = self._load()
            if iid in table:
                table[iid].update({k: str(v) for k, v in kw.items()})
                self._save(table)

    def finalize(self, iid: str, status: str, ended_at: str, wall_clock_sec: float,
                 best_ckpt: str = "", best_val_loss=None, best_val_rmse_nm=None,
                 fail_reason: str = "") -> None:
        with _locked(self.lock_path):
            table = self._load()
            row = table.get(iid)
            if row is None:
                return
            row["status"] = status
            row["ended_at"] = ended_at
            row["wall_clock_sec"] = f"{wall_clock_sec:.1f}"
            row["best_ckpt"] = best_ckpt or ""
            row["best_val_loss"] = "" if best_val_loss is None else str(best_val_loss)
            row["best_val_rmse_nm"] = "" if best_val_rmse_nm is None else str(best_val_rmse_nm)
            row["fail_reason"] = fail_reason or ""
            self._save(table)

    def get(self, iid: str) -> Optional[Dict[str, str]]:
        return self._load().get(iid)

    def counts(self) -> Dict[str, int]:
        c: Dict[str, int] = {}
        for r in self._load().values():
            c[r["status"]] = c.get(r["status"], 0) + 1
        return c

    # ---- leaderboard ----
    def append_leaderboard(self, summary: Dict[str, Any]) -> None:
        """Append one instance row from its summary.json and recompute the
        per-condition aggregate. Locked so concurrent finishers don't clobber."""
        with _locked(self.lock_path):
            rows = _read_csv(self.leaderboard_path)
            rows = [r for r in rows if r.get("instance_id") != summary.get("instance_id")]
            rows.append({k: summary.get(k, "") for k in LEADERBOARD_FIELDS})
            rows.sort(key=lambda r: (r.get("exp_id", ""), r.get("instance_id", "")))
            _atomic_write_csv(self.leaderboard_path, LEADERBOARD_FIELDS, rows)
            self._recompute_by_condition(rows)

    def _recompute_by_condition(self, lb_rows: List[Dict[str, Any]]) -> None:
        by_exp: Dict[str, List[Dict[str, Any]]] = {}
        for r in lb_rows:
            by_exp.setdefault(r.get("exp_id", ""), []).append(r)

        def agg(vals):
            vals = [v for v in vals if v is not None]
            if not vals:
                return ("", "")
            mean = statistics.fmean(vals)
            std = statistics.pstdev(vals) if len(vals) > 1 else 0.0
            return (f"{mean:.6g}", f"{std:.6g}")

        out: List[Dict[str, Any]] = []
        for exp_id, group in sorted(by_exp.items()):
            done = [g for g in group if g.get("status") == "done"]
            failed = [g for g in group if g.get("status") in TERMINAL_FAIL]
            vl = [_to_float(g.get("best_val_loss")) for g in done]
            rn = [_to_float(g.get("best_val_rmse_nm")) for g in done]
            cr = [_to_float(g.get("clean_rmse_scaled")) for g in done]
            rm = [_to_float(g.get("rmse_scaled_max")) for g in done]
            sw = [_to_float(g.get("sweep_rmse_scaled")) for g in done]
            cr1 = [_to_float(g.get("clean_rmse_scaled_e1")) for g in done]
            sw1 = [_to_float(g.get("sweep_rmse_scaled_e1")) for g in done]
            wc = [_to_float(g.get("wall_clock_sec")) for g in done]
            ref = group[0]
            vl_m, vl_s = agg(vl)
            rn_m, rn_s = agg(rn)
            cr_m, cr_s = agg(cr)
            rm_m, rm_s = agg(rm)
            sw_m, sw_s = agg(sw)
            cr1_m, cr1_s = agg(cr1)
            sw1_m, sw1_s = agg(sw1)
            wc_m, _ = agg(wc)
            out.append({
                "exp_id": exp_id, "n_folds": ref.get("n_folds", ""),
                "n_done": len(done), "n_failed": len(failed),
                "encoder_type": ref.get("encoder_type", ""),
                "encoder_name": ref.get("encoder_name", ""),
                "loss": ref.get("loss", ""), "noise_model": ref.get("noise_model", ""),
                "min_sm": ref.get("min_sm", ""), "max_sm": ref.get("max_sm", ""),
                "best_val_loss_mean": vl_m, "best_val_loss_std": vl_s,
                "best_val_rmse_nm_mean": rn_m, "best_val_rmse_nm_std": rn_s,
                "clean_rmse_scaled_mean": cr_m, "clean_rmse_scaled_std": cr_s,
                "rmse_scaled_max_mean": rm_m, "rmse_scaled_max_std": rm_s,
                "sweep_rmse_scaled_mean": sw_m, "sweep_rmse_scaled_std": sw_s,
                "clean_rmse_scaled_e1_mean": cr1_m, "clean_rmse_scaled_e1_std": cr1_s,
                "sweep_rmse_scaled_e1_mean": sw1_m, "sweep_rmse_scaled_e1_std": sw1_s,
                "wall_clock_sec_mean": wc_m, "notes": ref.get("notes", ""),
            })
        _atomic_write_csv(self.by_condition_path, BY_CONDITION_FIELDS, out)
