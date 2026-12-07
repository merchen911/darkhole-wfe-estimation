import sys
sys.path.insert(0, ".")
from ulbench.config import load_base, resolve_row
base = load_base()
row = {"exp_id": "t", "encoder_type": "unet++", "encoder_name": "resnet34",
       "loss_mask": "true", "mask_erode_px": "1", "zernike_jmax": "36",
       "lambda_coeff": "1.0", "lambda_cons": "0.1", "litmodule": "bench"}
cfg = resolve_row(base, row, check_data=False)
assert cfg["loss_mask"] is True, ("loss_mask not coerced to bool", repr(cfg["loss_mask"]))
assert cfg["mask_erode_px"] == 1 and isinstance(cfg["mask_erode_px"], int)
assert cfg["zernike_jmax"] == 36 and isinstance(cfg["zernike_jmax"], int)
assert cfg["lambda_coeff"] == 1.0 and isinstance(cfg["lambda_coeff"], float)
print("OK")
