"""Command-line interface for the benchmark harness.

    python run_benchmark.py [--once] [--watch] [--parallel N] [--dry-run]
                            [--only ID,ID] [--gpus 0,1] [--smoke] [--max-runs N]
                            [--retry] [--no-samples]
    python run_benchmark.py status [--only ID]

``--once`` (the default) drains all pending instances then exits. ``--smoke``
runs one tiny end-to-end instance on the sample data to validate the whole
pipeline before spending real GPU hours.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import List, Optional

UL_DIR = Path(__file__).resolve().parent.parent
DEFAULT_EXPERIMENTS = UL_DIR / "experiments.csv"
DEFAULT_RESULTS = UL_DIR / "results"
DEFAULT_BASE = UL_DIR / "base.yaml"


def _add_run_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--once", action="store_true",
                   help="drain pending experiments then exit (default mode)")
    p.add_argument("--watch", action="store_true",
                   help="after draining, keep polling experiments.csv for new rows")
    p.add_argument("--poll-sec", type=float, default=10.0)
    p.add_argument("--parallel", type=int, default=1,
                   help="concurrent runs (1 = sequential; max = #gpus, one job per GPU)")
    p.add_argument("--gpus", type=str, default=None,
                   help="GPU pool, e.g. '0,1,2,3' (default: all detected)")
    p.add_argument("--dry-run", action="store_true",
                   help="print resolved configs + run dirs, train nothing")
    p.add_argument("--smoke", action="store_true",
                   help="run one tiny instance on sample data (fast end-to-end check)")
    p.add_argument("--only", type=str, default=None,
                   help="comma-separated exp_id(s) to restrict to")
    p.add_argument("--max-runs", type=int, default=None,
                   help="stop after N instances complete this session")
    p.add_argument("--retry", action="store_true",
                   help="requeue failed/oom/nan/orphaned instances")
    p.add_argument("--no-samples", action="store_true",
                   help="skip saving validation sample PNGs")
    p.add_argument("--experiments", type=str, default=str(DEFAULT_EXPERIMENTS))
    p.add_argument("--results", type=str, default=str(DEFAULT_RESULTS))
    p.add_argument("--base", type=str, default=str(DEFAULT_BASE))


def _status(args) -> int:
    from .ledger import Ledger

    ledger = Ledger(args.results)
    rows = ledger.snapshot()
    only = {x.strip() for x in args.only.split(",")} if args.only else None
    if only:
        rows = [r for r in rows if r.get("exp_id") in only or r.get("instance_id") in only]

    print(f"\n=== ledger ({ledger.path}) ===")
    if not rows:
        print("  (empty -- no runs yet)")
    else:
        print(f"{'instance':18} {'status':11} {'val_loss':>12} {'rmse_nm':>10} {'wall':>7}  reason")
        for r in rows:
            print(f"{r['instance_id']:18} {r.get('status',''):11} "
                  f"{r.get('best_val_loss','') or '':>12} "
                  f"{r.get('best_val_rmse_nm','') or '':>10} "
                  f"{r.get('wall_clock_sec','') or '':>7}  {r.get('fail_reason','')}")
    counts = ledger.counts()
    print(f"\ncounts: {counts}")

    bc = ledger.by_condition_path
    if bc.is_file():
        print(f"\n=== leaderboard by condition ({bc.name}) ===")
        with open(bc, newline="", encoding="utf-8") as f:
            for line in f:
                print("  " + line.rstrip())
    print()
    return 0


def _plots(argv: List[str]) -> int:
    """Generate RMSE-vs-magnitude + error-case figures for fold-N runs.

    Reads each selected condition's fold-N row from the ledger (must be 'done'
    with a run_dir), loads that run's resolved_config.yaml, and writes figures to
    ``run_dir/plots/``. Conditions whose fold-N is not done are skipped.
    """
    import os

    p = argparse.ArgumentParser(prog="run_benchmark.py plots")
    p.add_argument("--only", type=str, default=None,
                   help="comma-separated exp_id(s) to restrict to")
    p.add_argument("--fold", type=int, default=0,
                   help="which fold's run to plot (default 0)")
    p.add_argument("--gpus", type=str, default=None,
                   help="single GPU index to pin (e.g. '1'); CPU if omitted")
    p.add_argument("--results", type=str, default=str(DEFAULT_RESULTS))
    args = p.parse_args(argv)

    # Pin the GPU before any torch import inside ulbench.plots.
    if args.gpus is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpus).split(",")[0]

    import yaml

    from .ledger import Ledger
    from .plots import make_plots_for_run

    only = {x.strip() for x in args.only.split(",")} if args.only else None
    ledger = Ledger(args.results)
    n_ok = 0
    for r in ledger.snapshot():
        if str(r.get("fold")) != str(args.fold):
            continue
        exp_id = r.get("exp_id", "")
        if only and exp_id not in only:
            continue
        iid = r.get("instance_id", exp_id)
        if r.get("status") != "done" or not r.get("run_dir"):
            print(f"[plots] skip {iid}: status={r.get('status')!r} (need done + run_dir)")
            continue
        run_dir = Path(r["run_dir"])
        cfg_path = run_dir / "resolved_config.yaml"
        if not cfg_path.is_file():
            print(f"[plots] skip {iid}: missing {cfg_path}")
            continue
        cfg = yaml.safe_load(open(cfg_path, encoding="utf-8"))
        out_dir = Path(args.results) / "plot" / exp_id
        print(f"[plots] {iid} -> {out_dir}")
        try:
            paths = make_plots_for_run(run_dir, cfg, out_dir=out_dir)
        except FileNotFoundError as exc:
            print(f"[plots] skip {iid}: {exc}")
            continue
        print(f"[plots] {iid}: wrote {len(paths)} figures")
        n_ok += 1
    print(f"[plots] done: {n_ok} model(s)")
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    import sys
    argv = list(sys.argv[1:] if argv is None else argv)

    # `status` subcommand
    if argv and argv[0] == "status":
        sp = argparse.ArgumentParser(prog="run_benchmark.py status")
        sp.add_argument("--only", type=str, default=None)
        sp.add_argument("--results", type=str, default=str(DEFAULT_RESULTS))
        return _status(sp.parse_args(argv[1:]))

    # `plots` subcommand
    if argv and argv[0] == "plots":
        return _plots(argv[1:])

    parser = argparse.ArgumentParser(
        prog="run_benchmark.py",
        description="CSV-driven benchmark runner for the UL denoising pipeline.",
    )
    _add_run_args(parser)
    args = parser.parse_args(argv)

    from .orchestrator import Orchestrator

    return Orchestrator(args).run()
