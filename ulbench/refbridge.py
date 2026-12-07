"""Safe bridge to the read-only reference project.

The reference pipeline lives in ``reference/`` at the repository root (BENCH_REF_DIR
overrides the location). Its module files (``model.py``, ``dataset.py``,
``datamodule.py``, ``lightning_module.py``) have valid Python identifiers as
names, so they can be imported once the folder is on ``sys.path`` -- the spaces
in the *directory* name are irrelevant for a ``sys.path`` entry.

IMPORTANT - we import ONLY the four side-effect-free modules above. We never
import ``train.py`` or ``predict*.py``: those run ``_early_gpu_setup()`` at
module load time, which parses ``sys.argv`` and mutates
``os.environ["CUDA_VISIBLE_DEVICES"]`` and would corrupt our process. Any
trainer / noise-sweep logic we need is *replicated* in this package instead.

Nothing in the reference tree is modified -- this module only reads from it.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from types import SimpleNamespace

# The reference modules ship in reference/ at the repository root; BENCH_REF_DIR overrides the location.
REF_DIR = Path(
    os.environ.get(
        "BENCH_REF_DIR",
        str(Path(__file__).resolve().parents[1] / "reference"),
    )
)

# Not used by the code (base.yaml data_dir sets the data location); kept for the namespace below.
DATA_DIR = Path(
    os.environ.get(
        "BENCH_DATA_DIR",
        str(Path(__file__).resolve().parents[1] / "data" / "primary"),
    )
)

_FORBIDDEN = ("train", "predict", "predict_noise_sweep")


def ensure_ref_on_path() -> None:
    """Put the reference folder first on sys.path (idempotent)."""
    if not REF_DIR.is_dir():
        raise FileNotFoundError(
            f"Reference project directory not found: {REF_DIR}\n"
            "Set BENCH_REF_DIR to the folder that holds the reference modules (reference/)."
        )
    p = str(REF_DIR)
    if p not in sys.path:
        # insert(0) so the reference's bare imports (`from model import ...`,
        # `from dataset import ...`) resolve to the reference modules, and so
        # they take priority over any same-named modules elsewhere.
        sys.path.insert(0, p)


def load_reference() -> SimpleNamespace:
    """Import the safe reference modules and return their public API.

    Returns a namespace exposing exactly the symbols this package depends on.
    """
    ensure_ref_on_path()

    # Guard against writing .pyc into the read-only reference folder's
    # __pycache__ (which would be a modification of reference territory). We
    # disable bytecode writing ONLY while importing the reference modules, then
    # restore the previous setting so our own package can still cache normally.
    _prev_dont_write = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        # These four modules contain only class/function definitions (verified):
        # importing them has no side effects.
        import model  # noqa: E402  build_unet
        import dataset  # noqa: E402  CamMirDataset(WithNoise), helpers, photon-noise statics
        import datamodule  # noqa: E402  CamMir(WithNoise) DataModules
        import lightning_module  # noqa: E402  LitCamMirUNet
    finally:
        sys.dont_write_bytecode = _prev_dont_write

    # Defensive guard: make sure we never accidentally pulled in an import-unsafe
    # reference script (they would have set CUDA_VISIBLE_DEVICES on import).
    for name in _FORBIDDEN:
        mod = sys.modules.get(name)
        if mod is not None and getattr(mod, "__file__", "") and str(REF_DIR) in str(mod.__file__):
            raise RuntimeError(
                f"Refusing to use import-unsafe reference module '{name}'. "
                "trainer/evaluate logic must be replicated, not imported."
            )

    return SimpleNamespace(
        # model
        build_unet=model.build_unet,
        # dataset classes + helpers
        CamMirDataset=dataset.CamMirDataset,
        CamMirDatasetWithNoise=dataset.CamMirDatasetWithNoise,
        train_val_indices=dataset.train_val_indices,
        stellar_magnitude_grid=dataset.stellar_magnitude_grid,
        DEFAULT_ZERO_MAG_FLUX=dataset.DEFAULT_ZERO_MAG_FLUX,
        DEFAULT_EXPOSURE_TIME=dataset.DEFAULT_EXPOSURE_TIME,
        # datamodule (kept for reference / fallback; we usually use BenchDataModule)
        CamMirDataModuleWithNoise=datamodule.CamMirDataModuleWithNoise,
        # lightning module
        LitCamMirUNet=lightning_module.LitCamMirUNet,
        # paths
        REF_DIR=REF_DIR,
        DATA_DIR=DATA_DIR,
    )


# Module-level singleton. Importing refbridge triggers the (safe) reference
# import once; downstream code uses `from ulbench.refbridge import ref`.
ref = load_reference()
