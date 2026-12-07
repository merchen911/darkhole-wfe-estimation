"""fp32-safe subclass of the reference ``LitCamMirUNet`` (used by ``litmodule=default``).

Why this exists
---------------
The reference ``LitCamMirUNet._shared_step`` computes the *display* metric as

    pred_metric = pred.detach().clone() * val_metric_divisor   # e.g. * 2e-7
    val_rmse    = ((pred_metric - y_metric) ** 2).mean() ** 0.5 * 1e9

Under ``precision="16-mixed"`` the smp U-Net decoder emits an **fp16** ``pred``.
``0.1 * 2e-7 = 2e-8`` is below fp16's smallest subnormal (~6e-8), so the multiply
**underflows to 0** and ``val_rmse`` measures the fp16 quantization-noise floor
(~13.7 nm) instead of the real error. (SegFormer's decode head happens to emit
fp32 via ``F.interpolate``, which is why ``litmodule=bench`` on e013 was unaffected
-- but the bug is real for any fp16-output model.)

The bug is display-only: training monitors ``val_loss`` (unaffected) and the
noise sweep in ``evaluate.py`` is fp32, so models/checkpoints/sweeps are all
correct. This subclass fixes the logged ``val_rmse`` for future runs by casting
``pred``/``y`` to fp32 **before** the divisor multiply. Everything else (forward,
loss, ``val_loss`` logging, checkpoint state_dict) is byte-identical to the
reference, so existing checkpoints remain loadable via either class.

The reference file is read-only, so the fix lives here in the harness.
"""

from __future__ import annotations

import torch

from .refbridge import ref


class PatchedLitCamMirUNet(ref.LitCamMirUNet):  # type: ignore[misc]
    """Reference module with an fp32-safe ``val_rmse`` (no fp16 underflow)."""

    def _shared_step(self, batch, stage: str):  # noqa: ANN001
        if stage == "train":
            return super()._shared_step(batch, stage)

        # Validation: recompute the display metric in fp32 to dodge the reference's
        # fp16 `pred * 2e-7` underflow. val_loss stays exactly as the reference logs
        # it (same fp16 forward), so checkpoint selection is unchanged.
        x, y = batch
        pred = self(x)
        loss = self.criterion(pred, y)

        metric_divisor = float(self.cfg.get("val_metric_divisor", 1.0))
        if metric_divisor != 1.0:
            pred_metric = pred.detach().float() * metric_divisor
            y_metric = y.detach().float() * metric_divisor
        else:
            pred_metric, y_metric = pred.detach().float(), y.detach().float()

        self.log("val_loss", loss, on_step=False, on_epoch=True, prog_bar=True,
                 sync_dist=True, logger=True)
        with torch.no_grad():
            val_rmse = (((pred_metric - y_metric) ** 2).mean() ** 0.5) * 1e9  # -> nm
        self.log("val_rmse", val_rmse, on_step=False, on_epoch=True, prog_bar=True,
                 sync_dist=True, logger=True)
        return loss
