#!/usr/bin/env python
"""Read-only parity check: the composable dataset (default config) vs the
reference ``CamMirDatasetWithNoise``.

Confirms the new modular data path reproduces the reference pipeline so that
benchmark numbers are comparable to prior runs. Uses the small
``sample_raw_*.npy`` data, runs on CPU, touches nothing outside the repository.

Checks:
  1. structural parity  -- sweep grid + (level, sample) enumeration are identical
  2. clean-path exactness -- at the clean baseline, (x, y) match byte-for-byte
  3. noisy wiring         -- seeded photon output equals a direct reference-static
                             computation with the same RNG (scale->noise->transform)
  4. determinism          -- same seed -> identical noisy output
  5. distribution match   -- random noisy stats match the reference within tolerance
  6. config overlay       -- empty CSV cells inherit base.yaml
"""

from __future__ import annotations
import sys as _sys
from pathlib import Path as _Path
_ROOT = _Path(__file__).resolve().parents[1]          # the repository root (README.md, "Layout")
_sys.path[:0] = [str(_ROOT / _d) for _d in ('linear', 'analysis', 'figures')] + [str(_ROOT)]   # code folders importable by name

import sys
from pathlib import Path

import numpy as np
import torch

_HERE = Path(__file__).resolve().parents[1]
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from ulbench.config import load_base, resolve_row  # noqa: E402
from ulbench.dataset import ComposableCamMirDataset  # noqa: E402
from ulbench.refbridge import ref  # noqa: E402
from ulbench.registry import (  # noqa: E402
    INPUT_TF_REGISTRY,
    NOISE_REGISTRY,
    TARGET_TF_REGISTRY,
    load_plugins,
)

load_plugins()

MIN_SM, MAX_SM, SM_STEP, SEED = 3.0, 4.0, 0.5, 42


def _build_cfg() -> dict:
    base = load_base()
    row = {
        "cam_file": "sample_raw_cam.npy",
        "mir_file": "sample_raw_mir.npy",
        "min_sm": MIN_SM,
        "max_sm": MAX_SM,
        "sm_step": SM_STEP,
        "seed": SEED,
        "mmap": "false",
    }
    return resolve_row(base, row, check_data=True)


def main() -> int:
    cfg = _build_cfg()
    data_dir = Path(cfg["data_dir"])
    cam = np.load(data_dir / cfg["cam_file"])
    mir = np.load(data_dir / cfg["mir_file"])
    n = cam.shape[0]
    print(f"[parity] sample data: cam{cam.shape} mir{mir.shape}")

    noise = NOISE_REGISTRY.create(cfg["noise_model"], cfg)
    in_tf = INPUT_TF_REGISTRY.create(cfg["input_transform"], cfg)
    tgt_tf = TARGET_TF_REGISTRY.create(cfg["target_transform"], cfg)

    ours = ComposableCamMirDataset(
        cam, mir, noise, in_tf, tgt_tf,
        indices=np.arange(n), mode="test", seed=SEED,
    )
    refds = ref.CamMirDatasetWithNoise(
        cam=cam, mir=mir, min_sm=MIN_SM, max_sm=MAX_SM, mode="test", d_stellar_mags=SM_STEP,
    )

    # 1. structural parity
    assert np.array_equal(ours.levels, refds.stellar_mags), (
        f"grid mismatch:\n ours={ours.levels}\n ref ={refds.stellar_mags}"
    )
    assert ours.idxs == refds.idxs, "flat (level, sample) enumeration differs"
    print(f"[parity] 1. structural OK  (levels={ours.levels}, {len(ours.idxs)} flat items)")

    # 2. clean-path exactness (level index 0 == clean)
    clean_flats = [f for f, (li, _si) in enumerate(ours.idxs) if li == 0]
    for f in clean_flats:
        ox, oy, _ = ours[f]
        rx, ry, _ = refds[f]
        assert torch.equal(ox, rx), f"clean input mismatch at flat {f}"
        assert torch.equal(oy, ry), f"clean target mismatch at flat {f}"
    print(f"[parity] 2. clean-path byte-exact OK  ({len(clean_flats)} clean items)")

    # 3. noisy wiring: seeded output == direct reference-static computation
    DS = ref.CamMirDatasetWithNoise
    noisy_flats = [f for f, (li, _si) in enumerate(ours.idxs) if li > 0]
    f = noisy_flats[len(noisy_flats) // 2]
    li, si = ours.idxs[f]
    level = float(ours.levels[li])
    i_global = int(ours.indices[si])
    rng = np.random.default_rng(SEED * 1_000_003 + f)  # must match dataset._rng(f)
    photons = DS.fn_photons_per_frame(level, noise.zero_mag_flux, noise.exposure_time)
    scaled = DS.scale_psf_to_photons(cam[i_global], photons)
    noisy = DS.addPhotonNoise(scaled, thresh=noise.thresh, rng=rng)
    expected_x = torch.from_numpy(
        np.ascontiguousarray((np.log1p(noisy) / 10.0).astype(np.float32))
    ).unsqueeze(0)
    ox, _, _ = ours[f]
    assert torch.equal(ox, expected_x), "noisy wiring mismatch vs reference statics"
    print(f"[parity] 3. noisy wiring OK  (flat {f}, level={level}, sample={i_global})")

    # 4. determinism: same seed -> identical noisy output
    ours2 = ComposableCamMirDataset(
        cam, mir, noise, in_tf, tgt_tf, indices=np.arange(n), mode="test", seed=SEED,
    )
    assert torch.equal(ours[f][0], ours2[f][0]), "seeded noise is not reproducible"
    print("[parity] 4. determinism OK  (same seed -> identical noise)")

    # 5. distribution match vs reference random noise at one magnitude
    refrand = ref.CamMirDatasetWithNoise(
        cam=cam, mir=mir, min_sm=MIN_SM, max_sm=MAX_SM, mode="test", d_stellar_mags=SM_STEP,
    )
    ourrand = ComposableCamMirDataset(
        cam, mir, noise, in_tf, tgt_tf, indices=np.arange(n), mode="test", seed=None,
    )
    flats_at = [fl for fl, (lvl_i, _s) in enumerate(ourrand.idxs)
                if abs(float(ourrand.levels[lvl_i]) - MAX_SM) < 1e-9]
    our_vals = np.stack([ourrand[fl][0].numpy()[0] for fl in flats_at])
    ref_vals = np.stack([refrand[fl][0].numpy()[0] for fl in flats_at])
    om, os_ = float(our_vals.mean()), float(our_vals.std())
    rm, rs = float(ref_vals.mean()), float(ref_vals.std())
    assert abs(om - rm) < 0.02 * max(abs(rm), 1e-6) + 1e-4, f"mean drift {om} vs {rm}"
    assert abs(os_ - rs) < 0.05 * max(abs(rs), 1e-6) + 1e-4, f"std drift {os_} vs {rs}"
    print(f"[parity] 5. distribution OK  (mean {om:.5f}~{rm:.5f}, std {os_:.5f}~{rs:.5f})")

    # 6. config overlay: empty cells inherit base.yaml
    base = load_base()
    cfg2 = resolve_row(base, {"encoder_type": "unet"}, check_data=False)
    assert cfg2["encoder_type"] == "unet", "override failed"
    assert cfg2["lr"] == base["lr"], "empty cell did not inherit base lr"
    assert cfg2["noise_model"] == "photon", "empty cell did not inherit default noise"
    print("[parity] 6. config overlay OK  (empty -> base default)")

    print("\n[parity] ALL CHECKS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
