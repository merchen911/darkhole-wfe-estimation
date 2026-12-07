import sys, numpy as np
sys.path.insert(0, ".")
from pathlib import Path
from ulbench.zernike import noll_to_nm, build_basis

# 1) Noll mapping (verified table)
assert [noll_to_nm(j) for j in range(1, 9)] == [
    (0, 0), (1, 1), (1, -1), (2, 0), (2, -2), (2, 2), (3, -1), (3, 1)
], "Noll mapping wrong"

DATA = Path("data/primary")
mask = np.load(DATA / "mask.npy").astype(bool)
mir = np.load(DATA / "raw_mir.npy", mmap_mode="r")
zb = build_basis(mask, jmin=4, jmax=36, erode_px=1)
assert zb.K == 33, f"expected 33 modes, got {zb.K}"
assert zb.B_full.shape[0] == int(mask.sum())

# 2) fit->expand reconstructs the eroded pupil to ~0 (data is exactly 33-mode Zernike)
idx = np.linspace(0, mir.shape[0] - 1, 50).astype(int)
Y = np.stack([np.asarray(mir[i]) for i in idx])          # [50,180,180]
coeffs = zb.fit_coeffs(Y)                                 # [50,33]
recon = zb.expand(coeffs)                                 # [50,180,180]
resid = (Y - recon)[:, mask]
# residual over the FULL pupil ~1.2nm; over the eroded fit region ~0
resid_fit = (Y.reshape(len(Y), -1)[:, zb.pupil_idx] - recon.reshape(len(recon), -1)[:, zb.pupil_idx])[:, zb.fit_rows]
rms_fit_nm = float(np.sqrt((resid_fit ** 2).mean()) * 1e9)
assert rms_fit_nm < 0.01, f"eroded-pupil residual should be ~0, got {rms_fit_nm} nm"

import torch
B_t, idx_t = zb.torch_buffers()
assert B_t.shape == (zb.B_full.shape[0], zb.K) and B_t.dtype == torch.float32
assert idx_t.shape == (zb.B_full.shape[0],) and idx_t.dtype == torch.long

print("OK", "K=", zb.K, "eroded residual nm=", rms_fit_nm)
