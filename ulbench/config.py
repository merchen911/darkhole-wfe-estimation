"""Config resolution: base.yaml + one CSV row -> a normalized, validated cfg.

Pipeline for each experiment row:
    1. start from base.yaml (full defaults)
    2. overlay the non-empty CSV cells (empty cell => inherit the base value)
    3. normalize (fix the encoder_types/encoder_type key bug; set component
       name defaults)
    4. validate (registry membership, ranges, data files exist) -- BEFORE any
       GPU work, so a typo in the CSV fails fast.

Empty-cell semantics: a cell that is blank, whitespace-only, or the literal
``nan`` (case-insensitive, as written by some spreadsheet exporters) means
"inherit from base.yaml". Note we deliberately do NOT treat ``none``/``null``/
``default`` as empty, because those are legitimate values for columns like
``encoder_weights`` (=> random init) and ``noise_model`` (=> the NoNoise model).
"""

from __future__ import annotations

import copy
import csv
from pathlib import Path
from typing import Any, Dict, List

import yaml

HERE = Path(__file__).resolve().parent.parent  # the repository root
DEFAULT_BASE_PATH = HERE / "base.yaml"

# Sentinels that mean "this cell is empty -> inherit base.yaml".
_EMPTY_TOKENS = {"", "nan"}

# Column typing. Anything not listed is treated as a string.
_INT_KEYS = {
    "seed",
    "batch_size",
    "num_workers",
    "max_epochs",
    "early_stop_patience",
    "checkpoint_save_top_k",
    "repeats",
    "n_folds",
    "fold",
    "pad_to_multiple",
    "mask_erode_px",
    "loss_mask_erode_px",
    "zernike_jmin",
    "zernike_jmax",
    "zernike_erode_px",
}
_FLOAT_KEYS = {
    "lr",
    "weight_decay",
    "gradient_clip_val",
    "train_ratio",
    "val_metric_divisor",
    "min_sm",
    "max_sm",
    "sm_step",
    "target_divisor",
    "zero_mag_flux",
    "exposure_time",
    "photon_thresh",
    "lambda_coeff",
    "lambda_cons",
}
_BOOL_KEYS = {"checkpoint_save_last", "output_versioned", "mmap", "loss_mask"}

# Orchestrator-level columns (not part of the training cfg, but harmless to keep).
ORCHESTRATION_KEYS = {"exp_id", "status", "repeats", "notes"}

# Component-name columns -> validated against the matching registry.
_COMPONENT_KEYS = {
    "model",
    "noise_model",
    "input_transform",
    "target_transform",
    "loss",
    "litmodule",
}

# Defaults for the component-name columns when absent from base + CSV.
_COMPONENT_DEFAULTS = {
    "model": "unet_smp",
    "noise_model": "photon",
    "input_transform": "log1p_div10",
    "target_transform": "div",
    "loss": "mse",
    "litmodule": "default",
}


class ConfigError(ValueError):
    """Raised for a malformed experiment row (typo, bad enum, missing file)."""


def load_base(path: str | Path = DEFAULT_BASE_PATH) -> Dict[str, Any]:
    path = Path(path)
    if not path.is_file():
        raise ConfigError(f"base config not found: {path}")
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def is_empty_cell(raw: Any) -> bool:
    if raw is None:
        return True
    return str(raw).strip().lower() in _EMPTY_TOKENS


def coerce(key: str, raw: Any) -> Any:
    """Coerce one CSV cell to its typed value. Returns None to mean 'inherit'."""
    if is_empty_cell(raw):
        return None
    s = str(raw).strip()
    if key in _INT_KEYS:
        return int(float(s))  # tolerate "3.0"
    if key in _FLOAT_KEYS:
        return float(s)
    if key in _BOOL_KEYS:
        return s.lower() in ("1", "true", "yes", "y", "t")
    return s


def parse_experiments_csv(path: str | Path) -> List[Dict[str, str]]:
    """Read the experiments CSV with the stdlib csv module (RFC-4180 quoting,
    so commas inside quoted ``notes`` are safe). Returns raw string rows."""
    path = Path(path)
    if not path.is_file():
        raise ConfigError(f"experiments CSV not found: {path}")
    with open(path, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        rows = [dict(r) for r in reader]
    # strip header whitespace
    cleaned = []
    for r in rows:
        cleaned.append({(k or "").strip(): v for k, v in r.items() if k is not None})
    return cleaned


def normalize(cfg: Dict[str, Any]) -> None:
    """In-place normalization (key fixes + component-name defaults)."""
    # Fix reference key bug: build_unet reads 'encoder_type' (singular).
    if "encoder_type" not in cfg and "encoder_types" in cfg:
        cfg["encoder_type"] = cfg["encoder_types"]
    # SegFormer is a standalone smp architecture (MiT encoder + MLP decode head);
    # it cannot go through ref.build_unet (unet/unet++/manet only), so route it to
    # the registry-driven bench litmodule + the segformer model builder.
    if str(cfg.get("encoder_type", "")).lower() == "segformer":
        # Force (not setdefault): base.yaml always pre-sets model/litmodule, and
        # segformer has no valid alternative -- it must use the registry builder
        # via the bench litmodule (ref.build_unet knows only unet/unet++/manet).
        cfg["model"] = "segformer"
        cfg["litmodule"] = "bench"
    # DPT is likewise a standalone smp architecture (timm encoder + reassemble
    # decode head); route it to the registry builder via the bench litmodule.
    if str(cfg.get("encoder_type", "")).lower() == "dpt":
        cfg["model"] = "dpt"
        cfg["litmodule"] = "bench"
    enc = str(cfg.get("encoder_type", "")).lower()
    if enc in ("zernike_coeff", "zernike_joint"):
        cfg["model"] = enc
        cfg["litmodule"] = "bench" if enc == "zernike_coeff" else "zernike"
    for key, default in _COMPONENT_DEFAULTS.items():
        cfg.setdefault(key, default)


def validate(cfg: Dict[str, Any], *, check_data: bool = True) -> None:
    """Fail fast on bad component names, ranges, or missing data files."""
    from .registry import REGISTRY_FOR_KEY, load_plugins

    load_plugins()
    for key in _COMPONENT_KEYS:
        reg = REGISTRY_FOR_KEY[key]
        val = cfg.get(key)
        if not reg.has(val):
            raise ConfigError(
                f"{key}={val!r} is not registered. available {reg.kind}: {reg.available()}"
            )

    enc = str(cfg.get("encoder_type", "unet")).lower()
    if enc not in ("unet", "unet++", "manet", "segformer", "dpt",
                   "zernike_coeff", "zernike_joint"):
        raise ConfigError(
            f"encoder_type={enc!r} must be one of unet / unet++ / manet / "
            f"segformer / dpt / zernike_coeff / zernike_joint"
        )

    tr = float(cfg.get("train_ratio", 0.9))
    if not 0.0 < tr < 1.0:
        raise ConfigError(f"train_ratio={tr} must be in (0, 1)")

    min_sm = float(cfg.get("min_sm", 3.0))
    max_sm = float(cfg.get("max_sm", 5.0))
    sm_step = float(cfg.get("sm_step", 0.1))
    if min_sm > max_sm:
        raise ConfigError(f"min_sm ({min_sm}) must be <= max_sm ({max_sm})")
    if sm_step <= 0:
        raise ConfigError(f"sm_step ({sm_step}) must be > 0")

    # k-fold cross-validation. n_folds == 1 => single hold-out split (train_ratio).
    # n_folds > 1 => each condition runs once per fold (folds replace repeats).
    n_folds = int(cfg.get("n_folds", 1) or 1)
    if n_folds < 1:
        raise ConfigError(f"n_folds ({n_folds}) must be >= 1 (1 = single hold-out split)")
    fold = cfg.get("fold")
    if fold not in (None, "") and not (0 <= int(fold) < n_folds):
        raise ConfigError(f"fold ({fold}) must be in [0, n_folds={n_folds})")

    # Spatial padding (for /32 architectures like MAnet / Unet++ on 180x180).
    ptm = cfg.get("pad_to_multiple")
    if ptm not in (None, "") and int(ptm) < 1:
        raise ConfigError(f"pad_to_multiple ({ptm}) must be >= 1 (or empty to disable)")
    pad_mode = str(cfg.get("pad_mode", "reflect"))
    if pad_mode not in ("reflect", "edge", "symmetric", "constant"):
        raise ConfigError(
            f"pad_mode ({pad_mode!r}) must be one of reflect / edge / symmetric / constant"
        )

    if check_data:
        data_dir = Path(cfg["data_dir"])
        for fkey, default in (("cam_file", "raw_cam.npy"), ("mir_file", "raw_mir.npy")):
            fpath = data_dir / cfg.get(fkey, default)
            if not fpath.is_file():
                raise ConfigError(f"data file missing: {fpath} (cfg {fkey})")


def resolve_row(
    base: Dict[str, Any],
    row: Dict[str, Any],
    *,
    check_data: bool = True,
) -> Dict[str, Any]:
    """Merge base + one CSV row into a fully-resolved, validated cfg dict."""
    cfg = copy.deepcopy(base)
    for key, raw in row.items():
        key = key.strip()
        val = coerce(key, raw)
        if val is not None:  # empty cell -> keep base default
            cfg[key] = val
    normalize(cfg)
    validate(cfg, check_data=check_data)
    return cfg
