"""Noll-indexed Zernike basis on the pupil -- single source of truth.

The basis has 33 Zernike modes (Noll j=4..36). The WFE maps of both
datasets populate only j=4..33 (30 modes); j=34..36 carry < 1e-8 nm
(check_mode_ranges.py, 2026-12-07). Fitting on the 1px-eroded pupil
reconstructs the maps to ~0 nm (the outer ring is a rasterization artifact). This module builds the basis,
fits ground-truth coefficients (on the eroded pupil), and expands coefficients
back to a full-pupil map. Used by the coeff-only / joint models, the composite
loss, and any coefficient-space metric so the basis definition is identical
everywhere.

Normalization convention
------------------------
The Zernike basis uses the un-normalized convention::

    Z = R_n^m(rho) * cos(m*theta)   for m >= 0
    Z = R_n^|m|(rho) * sin(|m|*theta)  for m < 0

with NO sqrt(2)/sqrt(n+1) Noll normalization factor applied.  Because
fit_coeffs, expand, and the model expansion layer all use this identical
basis, map reconstruction and coefficient-space losses are exact and
normalization-invariant (the subspace spanned is the same regardless of
normalization).  Reported coefficient values are therefore in this internal
convention (scaled by 1/sqrt(2) relative to standard Noll for m≠0 modes),
which does not affect any RMSE metric.
"""
from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.ndimage import binary_erosion


def noll_to_nm(j: int) -> tuple[int, int]:
    n = int(np.floor((-1 + np.sqrt(1 + 8 * (j - 1))) / 2))
    p = (j - 1) - n * (n + 1) // 2
    m = 2 * ((p + 1) // 2) if n % 2 == 0 else 2 * (p // 2) + 1
    if j % 2:
        m = -m
    return n, m


def _zernike_radial(n: int, m: int, rho: np.ndarray) -> np.ndarray:
    m = abs(m)
    out = np.zeros_like(rho)
    for k in range((n - m) // 2 + 1):
        c = ((-1) ** k * math.factorial(n - k)) / (
            math.factorial(k)
            * math.factorial((n + m) // 2 - k)
            * math.factorial((n - m) // 2 - k)
        )
        out += c * rho ** (n - 2 * k)
    return out


@dataclass
class ZernikeBasis:
    B_full: np.ndarray        # [n_pupil, K] float64, Zernike on full pupil
    mask: np.ndarray          # [H, W] bool
    pupil_idx: np.ndarray     # [n_pupil] flat indices into H*W
    fit_rows: np.ndarray      # [n_pupil] bool, eroded-pupil subset
    Bpinv_fit: np.ndarray     # [K, n_fit] pinv of B_full[fit_rows]
    K: int
    hw: tuple

    def fit_coeffs(self, maps: np.ndarray) -> np.ndarray:
        maps = np.asarray(maps, dtype=np.float64)
        flat = maps.reshape(-1, self.hw[0] * self.hw[1])[:, self.pupil_idx]  # [N,n_pupil]
        y_fit = flat[:, self.fit_rows]                                       # [N,n_fit]
        coeffs = y_fit @ self.Bpinv_fit.T                                    # [N,K]
        return coeffs.reshape(*maps.shape[:-2], self.K)

    def expand(self, coeffs: np.ndarray) -> np.ndarray:
        coeffs = np.asarray(coeffs, dtype=np.float64)
        lead = coeffs.shape[:-1]
        flat = coeffs.reshape(-1, self.K) @ self.B_full.T                    # [N,n_pupil]
        out = np.zeros((flat.shape[0], self.hw[0] * self.hw[1]), np.float64)
        out[:, self.pupil_idx] = flat
        return out.reshape(*lead, self.hw[0], self.hw[1])

    def torch_buffers(self, dtype=None):
        import torch
        dt = dtype or torch.float32
        return (
            torch.as_tensor(self.B_full, dtype=dt),
            torch.as_tensor(self.pupil_idx, dtype=torch.long),
        )


@lru_cache(maxsize=8)
def _build_cached(mask_hash: str, h: int, w: int, jmin: int, jmax: int,
                  erode_px: int, mask_bytes: bytes) -> ZernikeBasis:
    mask = np.frombuffer(mask_bytes, dtype=bool).reshape(h, w)
    ys, xs = np.where(mask)
    if (h, w) == (180, 180):
        cy, cx, R = 89.5, 89.5, 90.0
    else:
        cy, cx = ys.mean(), xs.mean()
        R = max(ys.max() - cy, cy - ys.min(), xs.max() - cx, cx - xs.min()) + 0.5
    yy, xx = np.mgrid[0:h, 0:w]
    rho = np.sqrt(((yy - cy) / R) ** 2 + ((xx - cx) / R) ** 2)
    theta = np.arctan2(yy - cy, xx - cx)
    cols = []
    for j in range(jmin, jmax + 1):
        n, m = noll_to_nm(j)
        Rn = _zernike_radial(n, m, rho)
        Z = Rn * np.cos(m * theta) if m >= 0 else Rn * np.sin(-m * theta)
        cols.append(Z[mask])
    B_full = np.array(cols, dtype=np.float64).T          # [n_pupil, K]
    pupil_idx = np.where(mask.reshape(-1))[0]
    eroded = binary_erosion(mask, iterations=erode_px) if erode_px else mask
    fit_rows = eroded[mask]                               # bool over pupil pixels
    Bpinv_fit = np.linalg.pinv(B_full[fit_rows])          # [K, n_fit]
    return ZernikeBasis(B_full, mask, pupil_idx, fit_rows, Bpinv_fit,
                        B_full.shape[1], (h, w))


def build_basis(mask: np.ndarray, jmin: int = 4, jmax: int = 36,
                erode_px: int = 1) -> ZernikeBasis:
    mask = np.asarray(mask).astype(bool)
    h, w = mask.shape
    b = np.ascontiguousarray(mask).tobytes()
    mh = hashlib.sha1(b).hexdigest()
    return _build_cached(mh, h, w, jmin, jmax, erode_px, b)
