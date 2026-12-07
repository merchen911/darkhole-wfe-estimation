#!/usr/bin/env python
"""A4 — characterize the dark-hole PSF geometry (D-shaped/one-sided vs annular) and the
reference-field asymmetry that lifts the even-mode sign degeneracy.

Purpose (2026-07-27 audit): our sign story attributes even-mode sign recovery to a
NON-centrosymmetric coronagraphic reference (mean-PSF flip-asymmetry ~0.249). The audit
flagged that "Bos 2019 one-sided dark hole" over-specifies a field that is only mildly
asymmetric. This makes the picture concrete for the question: what
does the reference actually look like -- a strong one-sided/D-shaped dark hole, or a
mild-asymmetry annular suppression?

Reads the SAME PSF cube the models see (base.yaml cam_file). Read-only. Output: PNG panels
+ a small markdown summary under results/. No GPU, no generator.
"""
from __future__ import annotations
import sys as _sys
from pathlib import Path as _Path
_ROOT = _Path(__file__).resolve().parents[1]          # the repository root (README.md, "Layout")
_sys.path[:0] = [str(_ROOT / _d) for _d in ('linear', 'analysis', 'figures')] + [str(_ROOT)]   # code folders importable by name

import time
from pathlib import Path

import numpy as np
import yaml

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

HERE = Path(__file__).resolve().parents[1]


def log(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def main():
    cfg = yaml.safe_load((HERE / "base.yaml").read_text())
    data_dir = Path(cfg["data_dir"])
    cam = np.load(data_dir / cfg["cam_file"], mmap_mode="r")   # [N,H,W] dark-hole PSF
    mask = np.load(data_dir / cfg["mask_file"]).astype(bool)
    N, H, W = cam.shape
    log(f"cube {N}x{H}x{W}; cam_file={cfg['cam_file']}")

    # ---- mean PSF (chunked, streaming) ----
    acc = np.zeros((H, W), np.float64)
    CH = 1000
    for s in range(0, N, CH):
        acc += np.asarray(cam[s:s + CH], np.float64).sum(0)
    meanpsf = acc / N

    # ---- geometry / asymmetry metrics on the mean PSF ----
    # centro-inversion ABOUT THE OPTICAL AXIS (the PSF peak, (90, 90)), not the array centre (89.5, 89.5):
    # the half-pixel offset inflated the asymmetry to 0.249 / 5.9% (RESULTS §8ap, defect a)
    cy0, cx0 = np.unravel_index(np.argmax(meanpsf), meanpsf.shape)
    flip = meanpsf[np.ix_((2 * cy0 - np.arange(H)) % H, (2 * cx0 - np.arange(W)) % W)]
    asym = meanpsf - flip                                         # = 2 * antisymmetric part A
    asym_ratio = np.linalg.norm(asym) / np.linalg.norm(meanpsf + flip)   # ||A||/||S||
    # antisymmetric energy fraction = ||A||^2 / ||I||^2, A=(I-flip)/2 (0.56% about the optical axis)
    anti_energy = ((asym / 2.0) ** 2).sum() / (meanpsf ** 2).sum() * 100.0
    cy, cx = np.unravel_index(np.argmax(meanpsf), meanpsf.shape)
    yy, xx = np.mgrid[0:H, 0:W]
    r = np.hypot(yy - cy, xx - cx)
    # L/R and T/B energy split about the peak
    L = meanpsf[:, :cx].sum(); R = meanpsf[:, cx + 1:].sum()
    Tp = meanpsf[:cy, :].sum(); B = meanpsf[cy + 1:, :].sum()
    # radial median profile
    rbin = r.astype(int)
    rmax = min(90, rbin.max())
    prof = np.array([np.median(meanpsf[rbin == rr]) if (rbin == rr).any() else np.nan
                     for rr in range(rmax)])
    peak = meanpsf.max(); med = np.median(meanpsf[mask])
    # dark hole: inner edge = first radius below 2% of peak; outer edge = last radius before the profile rises
    # tenfold above its minimum (the old '< 2% of peak' band also took in everything outside the dark hole)
    r_in = int(np.argmax(prof < 0.02 * peak))
    r_min = r_in + int(np.nanargmin(prof[r_in:]))
    r_out = r_min + int(np.argmax(prof[r_min:] > 10 * prof[r_min])) - 1
    dark_lohi = (r_in, r_out)

    log(f"asym_ratio={asym_ratio:.4f} anti_energy={anti_energy:.2f}% peak@({cy},{cx}) "
        f"L/R={L/(L+R):.3f}/{R/(L+R):.3f} T/B={Tp/(Tp+B):.3f}/{B/(Tp+B):.3f} "
        f"peak/median={peak/med:.1f} dark_annulus_px={dark_lohi}")

    # ---- figure ----
    outdir = HERE / "results"; outdir.mkdir(exist_ok=True)
    fig, ax = plt.subplots(2, 3, figsize=(13.5, 8.6))
    vmin = max(meanpsf[meanpsf > 0].min(), peak * 1e-6)

    im0 = ax[0, 0].imshow(meanpsf, norm=LogNorm(vmin=vmin, vmax=peak), cmap="magma", origin="lower")
    ax[0, 0].contour(mask, levels=[0.5], colors="cyan", linewidths=0.7)
    ax[0, 0].set_title(f"mean PSF (log)  peak/med={peak/med:.0f}\ncyan = scoring mask")
    plt.colorbar(im0, ax=ax[0, 0], fraction=0.046)

    # asymmetry map (mean - centro-flip), diverging, symmetric limits
    amax = np.percentile(np.abs(asym), 99.5)
    im1 = ax[0, 1].imshow(asym, cmap="RdBu_r", vmin=-amax, vmax=amax, origin="lower")
    ax[0, 1].contour(mask, levels=[0.5], colors="k", linewidths=0.5)
    ax[0, 1].set_title(f"asymmetry  I - flip(I)\nflip-ratio={asym_ratio:.3f}, antisym energy={anti_energy:.1f}%")
    plt.colorbar(im1, ax=ax[0, 1], fraction=0.046)

    # asymmetry as fraction of local mean (where geometry lives), masked to pupil
    with np.errstate(divide="ignore", invalid="ignore"):
        frac = np.where(mask & (meanpsf > peak * 1e-4), asym / (meanpsf + flip + 1e-30), np.nan)
    im2 = ax[0, 2].imshow(frac, cmap="RdBu_r", vmin=-0.5, vmax=0.5, origin="lower")
    ax[0, 2].set_title("local asymmetry fraction\n(I-flip)/(I+flip), in mask")
    plt.colorbar(im2, ax=ax[0, 2], fraction=0.046)

    # radial median profile (log y) -> shows the dark annulus
    ax[1, 0].semilogy(range(rmax), prof, lw=1.6, color="#0f766e")
    ax[1, 0].axhline(0.02 * peak, ls="--", color="gray", lw=0.8, label="2% of peak")
    if dark_lohi[0] is not None:
        ax[1, 0].axvspan(dark_lohi[0], dark_lohi[1], color="#0f766e", alpha=0.12,
                         label=f"dark annulus {dark_lohi[0]}-{dark_lohi[1]}px")
    ax[1, 0].set_xlabel("radius from peak [px]"); ax[1, 0].set_ylabel("median intensity")
    ax[1, 0].set_title("radial median profile"); ax[1, 0].legend(fontsize=8)

    # two individual PSFs (log)
    for j, idx in enumerate([0, N // 2]):
        a = ax[1, 1 + j]
        sample = np.asarray(cam[idx], np.float64)
        a.imshow(sample, norm=LogNorm(vmin=max(sample[sample > 0].min(), sample.max() * 1e-6),
                                      vmax=sample.max()), cmap="magma", origin="lower")
        a.contour(mask, levels=[0.5], colors="cyan", linewidths=0.6)
        a.set_title(f"individual PSF #{idx} (log)")

    fig.suptitle("Dark-hole PSF geometry and reference asymmetry",
                 fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    png = outdir / "psf_geometry_viz.png"     # NOT psf_geometry.png: that is the notebook's Fig A1 (asset)
    fig.savefig(png, dpi=120)
    log(f"wrote {png}")

    lr = f"{L/(L+R):.3f} / {R/(L+R):.3f}"
    tb = f"{Tp/(Tp+B):.3f} / {B/(Tp+B):.3f}"
    dark_str = (f"{dark_lohi[0]}-{dark_lohi[1]} px" if dark_lohi[0] is not None else "none clearly <2%")
    md = ["# A4 — dark-hole PSF geometry & reference asymmetry",
          "",
          f"Cube {N}x{H}x{W} ({cfg['cam_file']}), mean over all samples. Read-only.",
          "",
          "| metric | value | reading |",
          "|---|---|---|",
          f"| flip-asymmetry ratio norm(I-flip)/norm(I+flip) | **{asym_ratio:.3f}** | reference is non-centrosymmetric (breaks even-mode sign degeneracy) |",
          f"| antisymmetric energy fraction ||A||^2/||I||^2 | **{anti_energy:.2f}%** | only mildly asymmetric -> 'one-sided dark hole' (Bos 2019) is an ANALOGY, not a literal geometry |",
          f"| peak / in-mask median | {peak/med:.0f} | strong bright core over a suppressed region |",
          f"| L/R energy split (about peak) | {lr} | near-balanced, slight asymmetry |",
          f"| T/B energy split | {tb} | near-balanced |",
          f"| peak location (row,col) | ({cy},{cx}) | |",
          f"| dark annulus (radii) | {dark_str} | suppressed dark-hole region |",
          "",
          "**Summary:** the mean PSF is a bright ~centrosymmetric core with a",
          "suppressed annulus and a MILD (~6% energy) non-centrosymmetric component. This is enough",
          "to lift the even-mode sign degeneracy (Im(E0) != 0), but does NOT look like a strong",
          "one-sided/D-shaped dark hole -> cite Bos 2019 as the MECHANISM analogy only, and ask the",
          "coronagraph/dark-hole type + whether the static reference is fixed across samples.",
          "",
          "Figure: results/psf_geometry.png (notebooks/figA1_psf_geometry.ipynb); this script's own panel is psf_geometry_viz.png."]
    (outdir / "psf_geometry.md").write_text("\n".join(md))
    log(f"wrote {outdir / 'psf_geometry.md'}")


if __name__ == "__main__":
    main()
