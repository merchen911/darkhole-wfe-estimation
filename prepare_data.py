#!/usr/bin/env python
"""Prepare the arrays the code reads from the data files of the paper.

Run from the repository root, after placing the data files as described in docs/data.md ("Obtaining the data"):

    data/primary/    darkhole_psf_raw_cube_10000.fits, random_zernike_wfe_cube_10000.fits
    data/secondary/  the secondary dataset (00_gui_baseline_20nm/ ... 05_new_20nm/, baseline.fits, pupil_basis.fits,
                     manifest.json, ...)
    data/testset/    the test set (01_psf_180/01_psf_180/, 02_psf_144_crop/02_psf_144_crop/)

    python -B prepare_data.py primary     # data/primary/{raw_cam,raw_mir,mask,sample_raw_cam,sample_raw_mir}.npy
    python -B prepare_data.py secondary   # data_kasi/{g00,g02,g03,g04,g05}/ (data_prep/build_kasi_g00.py)
    python -B prepare_data.py testset     # data_kasi/{t3_144,t3_180}/      (data_prep/build_test3.py; needs g00, g05)
    python -B prepare_data.py all
    python -B prepare_data.py check       # compare every prepared array with the arrays used for the paper

Primary dataset. The two FITS cubes (BITPIX -32, 180 x 180 x 10,000) are read as they are and saved as float32
arrays of shape (10000, 180, 180): raw_cam.npy holds the noise-free coronagraphic images, raw_mir.npy the
wavefront-error maps in metres. The pupil mask is the filled support of the mean map,
binary_fill_holes(mean(raw_mir) != 0) (25,448 pixels). sample_raw_*.npy hold the first ten frames and are used only by
`run_benchmark.py --smoke` and verify_parity.py.

Secondary dataset and test set. The targets are re-rendered on the image grid from the delivered Zernike
coefficients (see the docstrings of data_prep/build_kasi_g00.py and data_prep/build_test3.py).

`check` hashes each prepared array (dtype, shape and bytes) and compares it with data_prep/data_checksums.json, the same
hashes of the arrays used for every result in the paper.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
PRIMARY = ROOT / "data" / "primary"
SECONDARY_GROUPS = [("00_gui_baseline_20nm", "g00"), ("02_rms_10_40", "g02"), ("03_rms_validation", "g03"),
                     ("04_rms_training", "g04"), ("05_new_20nm", "g05")]


def array_hash(path: Path) -> dict:
    a = np.load(path, mmap_mode="r")
    h = hashlib.sha256()
    h.update(a.dtype.str.encode())
    h.update(str(tuple(a.shape)).encode())
    if a.ndim == 0:
        h.update(np.ascontiguousarray(a).tobytes())
    else:
        for s in range(0, a.shape[0], 256):
            h.update(np.ascontiguousarray(a[s:s + 256]).tobytes())
    return {"dtype": a.dtype.str, "shape": list(a.shape), "sha256": h.hexdigest()}


def primary() -> None:
    from astropy.io import fits
    from scipy.ndimage import binary_fill_holes

    files = {"raw_cam.npy": "darkhole_psf_raw_cube_10000.fits", "raw_mir.npy": "random_zernike_wfe_cube_10000.fits"}
    arrays = {}
    for out, src in files.items():
        p = PRIMARY / src
        if not p.is_file():
            raise SystemExit(f"missing {p}; see docs/data.md, 'Obtaining the data'")
        with fits.open(p, memmap=False) as h:
            a = np.asarray(h[0].data)
        if a.shape != (10000, 180, 180):
            raise SystemExit(f"{p}: shape {a.shape}, expected (10000, 180, 180)")
        a = a.astype("<f4")
        np.save(PRIMARY / out, a)
        arrays[out] = a
        print(f"wrote {PRIMARY / out} {a.shape} {a.dtype}")
    mask = binary_fill_holes(arrays["raw_mir.npy"].mean(0) != 0)
    np.save(PRIMARY / "mask.npy", mask)
    print(f"wrote {PRIMARY / 'mask.npy'} ({int(mask.sum())} pupil pixels)")
    for out in ("raw_cam.npy", "raw_mir.npy"):
        np.save(PRIMARY / f"sample_{out}", arrays[out][:10])
        print(f"wrote {PRIMARY / f'sample_{out}'} (first 10 frames)")


def run(args: list[str]) -> None:
    print("+", " ".join(args), flush=True)
    subprocess.run([sys.executable, "-B", *args], cwd=ROOT, check=True)


def secondary() -> None:
    for group, out in SECONDARY_GROUPS:
        run(["data_prep/build_kasi_g00.py", "--group", group, "--out", out])


def testset() -> None:
    run(["data_prep/build_test3.py"])


def check() -> None:
    expected = json.loads((ROOT / "data_prep" / "data_checksums.json").read_text())
    bad = 0
    for rel, exp in expected.items():
        p = ROOT / ("data/" + rel if rel.startswith("primary/") else rel)
        if not p.is_file():
            print(f"MISSING  {rel}")
            bad += 1
            continue
        got = array_hash(p)
        ok = got == exp
        bad += not ok
        print(f"{'ok      ' if ok else 'DIFFERS '} {rel}  {got['shape']} {got['dtype']}")
    print("all prepared arrays match the paper's" if bad == 0 else f"{bad} array(s) missing or different")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    steps = {"primary": [primary], "secondary": [secondary], "testset": [testset], "check": [check],
             "all": [primary, secondary, testset, check]}
    if len(sys.argv) != 2 or sys.argv[1] not in steps:
        raise SystemExit(__doc__)
    for f in steps[sys.argv[1]]:
        f()
