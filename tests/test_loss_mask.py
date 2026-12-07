import sys, torch, numpy as np
sys.path.insert(0, ".")
from ulbench.litmodule import BenchLitModule

cfg = {"model": "unet_smp", "loss": "mse", "encoder_type": "unet",
       "encoder_name": "resnet18", "encoder_weights": "none",
       "data_dir": "data/primary",
       "mask_file": "mask.npy", "pad_to_multiple": 32,
       "loss_mask": True, "loss_mask_erode_px": 1}
lit = BenchLitModule(cfg)
assert hasattr(lit, "loss_mask_buf"), "loss_mask_buf not built"
assert int(lit.loss_mask_buf.sum()) == 24940, int(lit.loss_mask_buf.sum())

# background (target 0) contributes nothing: masked mse == mse over pupil only
pred = torch.zeros(2, 1, 192, 192); target = torch.zeros(2, 1, 192, 192)
mb = lit.loss_mask_buf.bool()
pred[:, 0][:, mb] = 1.0   # error only inside pupil
loss = lit._masked_criterion(pred, target)
expected = ((pred[:, 0][:, mb]) ** 2).mean()
assert torch.allclose(loss, expected, atol=1e-6), (float(loss), float(expected))
print("OK", int(lit.loss_mask_buf.sum()))
