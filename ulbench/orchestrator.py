"""The experiment orchestrator.

Reads ``experiments.csv``, expands each condition into ``repeats`` run-instances
(different seeds), and drains the queue: for each instance it spawns an isolated
worker subprocess pinned to one GPU, then records the result in the ledger and
leaderboard. Sequential by default (``--parallel 1``); ``--parallel K`` runs up
to K instances at once, one per GPU (never two jobs on one 12 GB card).

Resume is idempotent: completed instances are skipped, orphaned 'running' rows
(dead pid) are reclaimed. The user's ``experiments.csv`` is never modified.
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from .config import load_base, parse_experiments_csv, resolve_row
from .ledger import Ledger, config_hash, instance_id

UL_DIR = Path(__file__).resolve().parent.parent


# --------------------------------------------------------------------------
def discover_gpus() -> List[int]:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"],
            text=True, stderr=subprocess.DEVNULL, timeout=10,
        )
        gpus = [int(x.strip()) for x in out.splitlines() if x.strip() != ""]
        return gpus or [0]
    except Exception:
        return [0]


def parse_gpu_list(spec: Optional[str]) -> List[int]:
    if not spec:
        return discover_gpus()
    return [int(x) for x in str(spec).replace(";", ",").split(",") if x.strip() != ""]


SMOKE_OVERRIDES = {
    "cam_file": "sample_raw_cam.npy",
    "mir_file": "sample_raw_mir.npy",
    "encoder_type": "unet",
    "encoder_name": "resnet18",
    "encoder_weights": "none",
    "litmodule": "default",
    "noise_model": "photon",
    "input_transform": "log1p_div10",
    "max_epochs": 1,
    "batch_size": 2,
    "num_workers": 0,
    "train_ratio": 0.6,
    "min_sm": 3.0,
    "max_sm": 4.0,
    "sm_step": 0.5,
    "checkpoint_save_top_k": 1,
    "precision": "32",
    "mmap": False,
    "seed": 42,
    "n_folds": 1,  # smoke = one quick hold-out instance, not a k-fold fan-out
}


class Console:
    def __init__(self, log_path: Path) -> None:
        self.log_path = log_path
        log_path.parent.mkdir(parents=True, exist_ok=True)

    def __call__(self, msg: str) -> None:
        line = f"[{datetime.now().strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(line + "\n")


class Orchestrator:
    def __init__(self, args) -> None:
        self.args = args
        self.experiments_path = Path(args.experiments)
        # smoke runs in an isolated subdir so it never pollutes the real ledger
        self.results_dir = Path(args.results) / "_smoke" if args.smoke else Path(args.results)
        self.runs_dir = self.results_dir / "runs"
        self.runs_dir.mkdir(parents=True, exist_ok=True)
        self.ledger = Ledger(self.results_dir)
        self.log = Console(self.results_dir / "orchestrator.log")
        self.base = load_base(args.base) if getattr(args, "base", None) else load_base()
        self.gpus = parse_gpu_list(args.gpus)
        self.parallel = max(1, min(int(args.parallel), len(self.gpus)))

    # ---- build the run plan from the CSV ----
    def build_plan(self) -> Dict[str, Dict[str, Any]]:
        if self.args.smoke:
            # one synthetic tiny instance on the sample data; ignores the CSV
            cfg = resolve_row(self.base, SMOKE_OVERRIDES, check_data=True)
            iid = instance_id("smoke", 0)
            return {iid: {"cfg": cfg, "exp_id": "smoke", "repeat": 0,
                          "fold": None, "n_folds": 1,
                          "effective_seed": cfg["seed"],
                          "config_hash": config_hash(cfg), "notes": "smoke test"}}
        rows = parse_experiments_csv(self.experiments_path)
        only = None
        if self.args.only:
            only = {x.strip() for x in self.args.only.split(",") if x.strip()}
        plan: Dict[str, Dict[str, Any]] = {}
        seen_exp = set()
        for ridx, row in enumerate(rows):
            exp_id = (row.get("exp_id") or "").strip() or f"e{ridx + 1:03d}"
            if exp_id in seen_exp:
                raise ValueError(f"duplicate exp_id '{exp_id}' in {self.experiments_path}")
            seen_exp.add(exp_id)
            if (row.get("status") or "").strip().lower() == "skip":
                continue
            if only is not None and exp_id not in only:
                continue
            repeats = int(float(row.get("repeats") or 1))

            # resolve once to get base_seed + cfg (data check off for dry-run speed)
            base_cfg = resolve_row(self.base, row, check_data=not self.args.dry_run)
            base_seed = int(base_cfg.get("seed", 42))
            chash = config_hash(base_cfg)
            n_folds = int(base_cfg.get("n_folds", 1) or 1)

            if n_folds > 1:
                # k-fold cross-validation: one instance per fold (folds replace
                # repeats). All folds share the same seed, so the shuffle->fold
                # partition is identical and only the held-out fold differs ->
                # every sample is validated in exactly one of the k runs.
                for f in range(n_folds):
                    iid = instance_id(exp_id, f, "f")
                    cfg = dict(base_cfg)
                    cfg["seed"] = base_seed
                    cfg["fold"] = f
                    cfg["n_folds"] = n_folds
                    plan[iid] = {
                        "cfg": cfg, "exp_id": exp_id, "repeat": 0,
                        "fold": f, "n_folds": n_folds,
                        "effective_seed": cfg["seed"], "config_hash": chash,
                        "notes": row.get("notes", ""),
                    }
            else:
                for r in range(repeats):
                    iid = instance_id(exp_id, r, "r")
                    cfg = dict(base_cfg)
                    cfg["seed"] = base_seed + r
                    cfg["n_folds"] = 1
                    cfg.pop("fold", None)
                    plan[iid] = {
                        "cfg": cfg, "exp_id": exp_id, "repeat": r,
                        "fold": None, "n_folds": 1,
                        "effective_seed": cfg["seed"], "config_hash": chash,
                        "notes": row.get("notes", ""),
                    }
        return plan

    # ---- spawn one worker ----
    def _spawn(self, iid: str, info: Dict[str, Any], gpu: int):
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        run_dir = self.runs_dir / f"{iid}-{stamp}"
        run_dir.mkdir(parents=True, exist_ok=True)
        spec = {
            "instance_id": iid,
            "exp_id": info["exp_id"],
            "repeat_index": info["repeat"],
            "fold_index": info.get("fold"),
            "n_folds": info.get("n_folds", 1),
            "run_dir": str(run_dir),
            "cfg": info["cfg"],
            "notes": info["notes"],
            "save_samples": not self.args.no_samples,
            "fast_dev_run": False,
            "eval_device": None,
        }
        spec_path = run_dir / "spec.json"
        spec_path.write_text(json.dumps(spec, indent=2, default=str), encoding="utf-8")

        import os
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = str(gpu)
        env["PYTHONPATH"] = str(UL_DIR) + os.pathsep + env.get("PYTHONPATH", "")
        log_f = open(run_dir / "worker.log", "w", encoding="utf-8")
        proc = subprocess.Popen(
            [sys.executable, "-m", "ulbench._worker", "--spec", str(spec_path)],
            cwd=str(UL_DIR), env=env, stdout=log_f, stderr=subprocess.STDOUT,
        )
        # record claim in the ledger
        order = [iid]
        self.ledger.claim_next_pending(
            gpu, str(run_dir), proc.pid, datetime.now().isoformat(timespec="seconds"), order
        )
        self.log(f"[{iid}] gpu{gpu} RUNNING  ({_cfg_brief(info['cfg'])})  pid={proc.pid}")
        return {"proc": proc, "iid": iid, "run_dir": run_dir, "log_f": log_f,
                "info": info, "t0": time.time()}

    def _reap(self, job) -> None:
        proc = job["proc"]
        run_dir = job["run_dir"]
        job["log_f"].close()
        wall = time.time() - job["t0"]
        summary_path = run_dir / "summary.json"
        if summary_path.is_file():
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
        else:
            summary = {"instance_id": job["iid"], "exp_id": job["info"]["exp_id"],
                       "status": "failed", "fail_reason": "worker crashed (no summary.json)",
                       "run_dir": str(run_dir), "wall_clock_sec": round(wall, 1)}
            summary.update(_cfg_columns(job["info"]["cfg"], job["info"]))
        status = summary.get("status", "failed")
        self.ledger.finalize(
            job["iid"], status,
            datetime.now().isoformat(timespec="seconds"),
            float(summary.get("wall_clock_sec") or wall),
            best_ckpt=summary.get("best_ckpt", "") or "",
            best_val_loss=summary.get("best_val_loss"),
            best_val_rmse_nm=summary.get("best_val_rmse_nm"),
            fail_reason=summary.get("fail_reason", "") or "",
        )
        self.ledger.append_leaderboard(summary)
        tag = "DONE" if status == "done" else status.upper()
        extra = ""
        if status == "done":
            extra = (f"val_loss={summary.get('best_val_loss')}"
                     f" rmse_nm={summary.get('best_val_rmse_nm')}")
        else:
            extra = f"reason={summary.get('fail_reason', '')}"
        self.log(f"[{job['iid']}] {tag}  ({extra})  wall={wall:.0f}s")

    # ---- main loop ----
    def run(self) -> int:
        if self.args.dry_run:
            return self._dry_run()

        plan = self.build_plan()
        order = list(plan.keys())
        if not order:
            self.log("no experiments to run (check experiments.csv / --only / status=skip)")
            return 0

        for iid, info in plan.items():
            self.ledger.ensure(iid, info["exp_id"], info["repeat"],
                               info["effective_seed"], info["config_hash"],
                               fold=info.get("fold"), n_folds=info.get("n_folds", 1),
                               retry=self.args.retry)
        orphans = self.ledger.reconcile_orphans()
        if orphans:
            self.log(f"reclaimed {len(orphans)} orphaned run(s): {orphans}")

        self.log(f"plan: {len(order)} instance(s) | gpus={self.gpus} | parallel={self.parallel}")
        self.log(f"queue: {self.ledger.counts()}")

        inflight: Dict[int, Any] = {}
        completed = 0
        try:
            while True:
                # reap finished
                for gpu in list(inflight):
                    if inflight[gpu]["proc"].poll() is not None:
                        self._reap(inflight[gpu])
                        del inflight[gpu]
                        completed += 1
                        if self.args.max_runs and completed >= self.args.max_runs:
                            self.log(f"reached --max-runs {self.args.max_runs}; stopping launches")

                stop_launching = bool(self.args.max_runs and completed >= self.args.max_runs)

                # launch on free gpus
                if not stop_launching:
                    free = [g for g in self.gpus if g not in inflight]
                    while len(inflight) < self.parallel and free:
                        gpu = free.pop(0)
                        iid = self._next_pending(order)
                        if iid is None:
                            break
                        inflight[gpu] = self._spawn(iid, plan[iid], gpu)

                if not inflight:
                    if stop_launching or self._next_pending(order) is None:
                        if self.args.watch and not stop_launching:
                            time.sleep(self.args.poll_sec)
                            new = self._reload_plan(plan, order)
                            if new == 0:
                                continue
                            else:
                                self.log(f"watch: picked up {new} new instance(s)")
                                continue
                        break
                time.sleep(1.0)
        except KeyboardInterrupt:
            self.log("interrupted; in-flight workers continue in background "
                     "(will be reclaimed as orphans on next run if killed)")
        self.log(f"session done. completed={completed} | queue={self.ledger.counts()}")
        # non-zero exit if anything failed this session
        counts = self.ledger.counts()
        failed = sum(counts.get(s, 0) for s in ("failed", "oom", "nan", "eval_failed"))
        return 1 if failed else 0

    def _next_pending(self, order: List[str]) -> Optional[str]:
        for iid in order:
            row = self.ledger.get(iid)
            if row is not None and row.get("status") == "pending":
                return iid
        return None

    def _reload_plan(self, plan: Dict[str, Any], order: List[str]) -> int:
        """Watch mode: pick up newly-added rows / increased repeats."""
        try:
            new_plan = self.build_plan()
        except Exception as exc:  # malformed edit; keep going
            self.log(f"watch: experiments.csv error ignored: {exc}")
            return 0
        added = 0
        for iid, info in new_plan.items():
            if iid not in plan:
                plan[iid] = info
                order.append(iid)
                self.ledger.ensure(iid, info["exp_id"], info["repeat"],
                                   info["effective_seed"], info["config_hash"],
                                   fold=info.get("fold"), n_folds=info.get("n_folds", 1),
                                   retry=self.args.retry)
                added += 1
        return added

    def _dry_run(self) -> int:
        plan = self.build_plan()
        if not plan:
            self.log("dry-run: no instances")
            return 0
        for iid, info in plan.items():
            cfg = info["cfg"]
            run_dir = self.runs_dir / f"{iid}-<stamp>"
            self.log(f"[dry-run] {iid}: seed={cfg['seed']} {_cfg_brief(cfg)}")
            self.log(f"          run_dir -> {run_dir}")
        self.log(f"dry-run: {len(plan)} instance(s) would run. No training performed.")
        return 0


def _cfg_brief(cfg: Dict[str, Any]) -> str:
    nf = int(cfg.get("n_folds", 1) or 1)
    kf = f" fold={cfg.get('fold')}/{nf}" if nf > 1 else ""
    return (f"{cfg.get('encoder_type')}/{cfg.get('encoder_name')} "
            f"loss={cfg.get('loss')} noise={cfg.get('noise_model')} "
            f"in_tf={cfg.get('input_transform')} sm={cfg.get('min_sm')}-{cfg.get('max_sm')} "
            f"lit={cfg.get('litmodule')} bs={cfg.get('batch_size')} ep={cfg.get('max_epochs')}{kf}")


def _cfg_columns(cfg: Dict[str, Any], info: Dict[str, Any]) -> Dict[str, Any]:
    keys = ["encoder_type", "encoder_name", "encoder_weights", "loss", "lr",
            "batch_size", "max_epochs", "litmodule", "noise_model",
            "input_transform", "target_transform", "min_sm", "max_sm", "sm_step"]
    out = {k: cfg.get(k, "") for k in keys}
    out["repeat_index"] = info.get("repeat", "")
    out["fold"] = "" if info.get("fold") is None else info.get("fold")
    out["n_folds"] = info.get("n_folds", "")
    out["effective_seed"] = cfg.get("seed", "")
    out["notes"] = info.get("notes", "")
    return out
