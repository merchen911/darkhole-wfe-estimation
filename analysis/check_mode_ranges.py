#!/usr/bin/env python
"""Which Zernike modes do the two datasets populate? (2026-12-07)

A co-author read the Methods ("Noll Zernike modes j = 4–36, 30 of them populated") against Supplementary Note
"Secondary dataset" ("Noll modes 4–33") and asked why the mode ranges differ. This script checks the data:
  1. primary dataset: every WFE map refit on the eroded pupil with Noll j = 4–40; per-mode RMS over frames;
  2. secondary dataset: the delivered coefficients (Noll 4–33, unit RMS) and the rendered maps refit with j = 4–36;
  3. whether frame k of the two datasets has the same wavefront direction (cosine of the coefficient vectors, the
     primary's coefficients converted from ulbench.zernike's un-normalised convention to unit-RMS Noll).
Per-mode RMS in nm of WFE = coefficient × the basis function's RMS over the eroded pupil.

Reads (read only): data/primary/{raw_mir,mask}.npy,
data_kasi/g00/{raw_mir,mask,coeffs_kasi_opd_m}.npy. Writes results/mode_range_check.md.
"""
from __future__ import annotations
import sys as _sys
from pathlib import Path as _Path
_ROOT = _Path(__file__).resolve().parents[1]          # the repository root (README.md, "Layout")
_sys.path[:0] = [str(_ROOT / _d) for _d in ('linear', 'analysis', 'figures')] + [str(_ROOT)]   # code folders importable by name

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
from ulbench.zernike import build_basis, noll_to_nm  # noqa: E402

PRIMARY = HERE / "data" / "primary"
SECONDARY = HERE / "data_kasi" / "g00"


def per_mode_rms(mask, maps, jmax):
    B = build_basis(mask, 4, jmax, 1)
    c = B.fit_coeffs(np.asarray(maps, dtype=np.float64)).reshape(len(maps), -1)
    brms = np.sqrt((B.B_full[B.fit_rows] ** 2).mean(0))
    return c, np.sqrt(((c * brms * 1e9) ** 2).mean(0))          # maps are in metres


def main():
    pm = np.load(PRIMARY / "mask.npy").astype(bool)
    pmaps = np.load(PRIMARY / "raw_mir.npy", mmap_mode="r")[:]
    pc, pr = per_mode_rms(pm, pmaps, 40)
    sm = np.load(SECONDARY / "mask.npy").astype(bool)
    smaps = np.load(SECONDARY / "raw_mir.npy", mmap_mode="r")[:]
    _, sr = per_mode_rms(sm, smaps, 36)
    a = np.load(SECONDARY / "coeffs_kasi_opd_m.npy") * 1e9        # [N, 30] nm, unit-RMS Noll 4–33
    ar = np.sqrt((a ** 2).mean(0))
    norm = np.array([np.sqrt(2 * (n + 1)) if m else np.sqrt(n + 1) for n, m in (noll_to_nm(j) for j in range(4, 34))])
    p = pc[:, :30] / norm
    cos = (p * a).sum(1) / np.linalg.norm(p, axis=1) / np.linalg.norm(a, axis=1)
    L = ["# Zernike modes populated in the two datasets", "",
         "`check_mode_ranges.py` (2026-12-07). Per-mode RMS over the 10,000 frames in nm of WFE: the "
         "refits over the pupil eroded by one pixel; the secondary dataset's delivered coefficients in their unit-RMS "
         "convention, which refers to the full pupil, so that column runs slightly higher than the refit.", "",
         f"- Primary dataset, maps refit with j = 4–40: j = 4–33 carry {pr[:30].min():.2f}–{pr[:30].max():.2f} nm each; "
         f"j = 34–40 carry {pr[30:].max():.1e} nm at most.",
         f"- Secondary dataset, delivered coefficients: Noll 4–33 only, {ar.min():.2f}–{ar.max():.2f} nm each.",
         f"- Secondary dataset, rendered maps refit with j = 4–36: j = 4–33 carry {sr[:30].min():.2f}–{sr[:30].max():.2f} nm "
         f"each; j = 34–36 carry {sr[30:].max():.1e} nm at most.",
         f"- Frame k of the two datasets, cosine of the coefficient vectors over j = 4–33: minimum {cos.min():.6f}, "
         f"median {np.median(cos):.6f}.", "",
         "Both datasets populate the same 30 modes, j = 4–33, with the same wavefront direction in every frame. F-linear "
         "and every coefficient-space projection use the 33-mode basis j = 4–36 in both datasets (`base.yaml` "
         "zernike_jmax 36, also in every secondary-dataset run config), whose modes 34–36 are empty in both; the networks "
         "predict pixels and use no basis; the Cramér–Rao bound (`run_kasi_crb.py`) is parameterised on the 30 populated "
         "modes j = 4–33.", "",
         "| Noll j | primary, refit [nm] | secondary, delivered coefficient (unit RMS, full pupil) [nm] | secondary, refit [nm] |", "|---|---|---|---|"]
    for i, j in enumerate(range(4, 41)):
        L.append(f"| {j} | {pr[i]:.3g} | {ar[i]:.3f} | {sr[i]:.3g} |" if j <= 33 else
                 f"| {j} | {pr[i]:.1e} | — | {sr[i]:.1e} |" if j <= 36 else f"| {j} | {pr[i]:.1e} | — | — |")
    out = HERE / "results" / "mode_range_check.md"
    out.write_text("\n".join(L) + "\n")
    print("\n".join(L[:10]))


if __name__ == "__main__":
    main()
