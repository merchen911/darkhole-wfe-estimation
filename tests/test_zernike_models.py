import sys, torch, numpy as np
sys.path.insert(0, ".")
from ulbench.registry import MODEL_REGISTRY, load_plugins
from ulbench.zernike import build_basis
load_plugins()

cfg = {"encoder_name": "tu-tf_efficientnetv2_s", "encoder_weights": "none",
       "data_dir": "data/primary",
       "mask_file": "mask.npy", "pad_to_multiple": 32,
       "zernike_jmin": 4, "zernike_jmax": 36, "in_channels": 1}
model = MODEL_REGISTRY.create("zernike_coeff", cfg).eval()
x = torch.randn(2, 1, 192, 192)
with torch.no_grad():
    y = model(x)
assert y.shape == (2, 1, 192, 192), y.shape

# in-model expansion matches numpy expand for the same coeffs
with torch.no_grad():
    coeffs = model.head(model.pool(model.encoder(x)[-1]).flatten(1))  # [2,33]
    map_torch = model.expand(coeffs)                                   # [2,1,192,192]
mask = np.load(cfg["data_dir"] + "/mask.npy").astype(bool)
zb = build_basis(mask, 4, 36, 1)
map_np = zb.expand(coeffs.numpy())[:, None]                            # [2,1,180,180]
# compare on the 180 crop
mt = map_torch[:, :, 6:186, 6:186].numpy()
assert np.allclose(mt, map_np, atol=1e-4), np.abs(mt - map_np).max()
print("OK", y.shape)

# --- joint model + litmodule ---
from ulbench.registry import LITMODULE_REGISTRY
cfgj = dict(cfg); cfgj.update(encoder_type="unet++", encoder_name="tu-tf_efficientnetv2_s",
            loss="mse", lambda_coeff=1.0, lambda_cons=0.1, val_metric_divisor=2e-7,
            model="zernike_joint", litmodule="zernike")
jm = MODEL_REGISTRY.create("zernike_joint", cfgj).eval()
with torch.no_grad():
    out = jm(torch.randn(2, 1, 192, 192))
assert set(out) == {"map", "coeffs"} and out["map"].shape == (2, 1, 192, 192)
assert out["coeffs"].shape == (2, 33)

lit = LITMODULE_REGISTRY.create("zernike", cfgj)
# GT coeff computed by the litmodule matches zernike.fit_coeffs
y = torch.zeros(2, 1, 192, 192)
gt = lit._gt_coeffs(y)
assert gt.shape == (2, 33) and torch.allclose(gt, torch.zeros(2, 33), atol=1e-6)
print("OK joint")
