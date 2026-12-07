#!/usr/bin/env python
"""benchmark entry point.

Adds this folder to sys.path so the ``ulbench`` package imports cleanly
regardless of the current working directory, then delegates to the CLI.

Usage examples (README.md and docs/training.md describe every command):

    python run_benchmark.py --smoke      # fast end-to-end sanity pass
    python run_benchmark.py --dry-run    # show resolved configs, no training
    python run_benchmark.py --once       # drain pending experiments (sequential)
    python run_benchmark.py --once --parallel 4   # up to 4 runs at once, one per GPU
    python run_benchmark.py status        # show ledger / leaderboard
"""

from __future__ import annotations

import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from ulbench.cli import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
