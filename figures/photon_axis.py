"""Photon budget per frame, and the twin axis that makes our magnitudes portable.

Stellar magnitude is not a property of the measurement. It is the photon budget
re-expressed through a zero point and an exposure time that belong to this dataset
alone (F0 = 3.9e10 s^-1 and t_exp = 1e-3 s: reference/dataset.py DEFAULT_ZERO_MAG_FLUX and
DEFAULT_EXPOSURE_TIME, used when base.yaml sets no zero_mag_flux or exposure_time), which in turn stand in
for an aperture, throughput and bandpass that are never stated. A reader at another
facility cannot map "S.M. 5.8" onto their instrument — but they can map
1.8e5 photons per frame.

So every figure and table that uses magnitude should carry the photon count with it.
That is the quantity that transfers.

    N(S.M.) = F0 * 10^(-0.4 * S.M.) * t_exp
"""
from __future__ import annotations
import sys as _sys
from pathlib import Path as _Path
_ROOT = _Path(__file__).resolve().parents[1]          # the repository root (README.md, "Layout")
_sys.path[:0] = [str(_ROOT / _d) for _d in ('linear', 'analysis', 'figures')] + [str(_ROOT)]   # code folders importable by name

from pathlib import Path

import numpy as np
import yaml

_CFG = yaml.safe_load((Path(__file__).resolve().parents[1] / "base.yaml").read_text())
F0 = float(_CFG.get("zero_mag_flux", 3.9e10))
T_EXP = float(_CFG.get("exposure_time", 1e-3))


def photons(sm):
    """Photons per frame at stellar magnitude `sm` (scalar or array)."""
    return F0 * 10.0 ** (-0.4 * np.asarray(sm, dtype=float)) * T_EXP


def magnitude(n):
    """Inverse of `photons` — the magnitude that yields `n` photons per frame."""
    n = np.asarray(n, dtype=float)
    return -2.5 * np.log10(np.maximum(n, 1e-300) / (F0 * T_EXP))


def fmt(sm, sig=2):
    """'1.8e+05' -> '1.8x10^5' style label for prose/tables."""
    n = float(photons(sm))
    e = int(np.floor(np.log10(n)))
    return f"{n / 10 ** e:.{sig - 1}f}e{e}"


def add_photon_axis(ax, ticks=(1e7, 1e6, 1e5, 1e4, 1e3),
                    label="photons per frame  (F$_0$=3.9$\\times$10$^{10}$, "
                          "t$_{exp}$=1 ms)"):
    """Attach a top x-axis in photons/frame to a magnitude-axis plot.

    The mapping is monotonic, so a secondary axis is exact rather than an
    approximation — the two axes are the same quantity in different units.
    """
    sec = ax.secondary_xaxis("top", functions=(photons, magnitude))
    lo, hi = sorted(photons(ax.get_xlim()))
    keep = [t for t in ticks if lo <= t <= hi]
    if keep:
        sec.set_xticks(keep)
        sec.set_xticklabels([f"$10^{{{int(np.log10(t))}}}$" for t in keep])
    sec.set_xlabel(label, fontsize=8.5, labelpad=6)
    sec.tick_params(labelsize=8.5)
    return sec
