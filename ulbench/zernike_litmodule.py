"""Zernike-aware LightningModules.

Two modules share one differentiable Zernike-fit helper (``_fit_coeffs``):

* ``ZernikeLitModule`` (``litmodule=zernike``) -- the joint model's composite
  loss: a separate coeff head + a one-directional consistency term. Kept for
  the Phase-2 joint experiments (e019).

* ``ZernikeConstraintLitModule`` (``litmodule=zernike_constraint``) -- a plain
  pixel U-Net whose PREDICTED map is projected onto the Zernike basis and
  constrained to match the target's modal content. No separate head: the
  coefficients are *derived from the prediction itself*, so the term is a pure
  modal-space constraint (``fit(pmap) ~ fit(y)``), not an auxiliary regressor.
  Inference output is the pixel map, identical to the plain bench path.
"""
from __future__ import annotations

from typing import Any, Dict

import torch

from .litmodule import BenchLitModule
from .zernike import build_basis


class ZernikeBasisLitModule(BenchLitModule):
    """BenchLitModule + the fixed Zernike basis buffers and a differentiable
    ``_fit_coeffs`` (least-squares projection of a padded map onto the eroded
    pupil basis). Base for both the joint and the modal-constraint modules."""

    def __init__(self, cfg: Dict[str, Any]) -> None:
        super().__init__(cfg)
        import numpy as np
        from pathlib import Path
        mask = np.load(Path(cfg["data_dir"]) / cfg["mask_file"]).astype(bool)
        zb = build_basis(mask, int(cfg.get("zernike_jmin", 4)),
                         int(cfg.get("zernike_jmax", 36)),
                         int(cfg.get("zernike_erode_px", 1)))
        # Bpinv over the eroded fit region -> coeffs, applied to the 180 crop.
        self.register_buffer("_bpinv", torch.as_tensor(zb.Bpinv_fit, dtype=torch.float32),
                             persistent=False)
        self.register_buffer("_pupil_idx", torch.as_tensor(zb.pupil_idx, dtype=torch.long),
                             persistent=False)
        self.register_buffer("_fit_rows", torch.as_tensor(zb.fit_rows, dtype=torch.bool),
                             persistent=False)
        self.h, self.w = zb.hw

    def _crop180(self, t: torch.Tensor) -> torch.Tensor:
        H, W = t.shape[-2:]
        pb_h, pb_w = (H - self.h) // 2, (W - self.w) // 2
        return t[..., pb_h:pb_h + self.h, pb_w:pb_w + self.w]

    def _fit_coeffs(self, t: torch.Tensor) -> torch.Tensor:
        """Differentiable least-squares Zernike coefficients of a (padded) map.
        Crops to the 180 pupil, selects the eroded fit pixels, projects via
        Bpinv. Applied to the prediction (constraint) or target (gt)."""
        tc = self._crop180(t).reshape(t.shape[0], -1)[:, self._pupil_idx]   # [B,n_pupil]
        tfit = tc[:, self._fit_rows]                                        # [B,n_fit]
        return tfit @ self._bpinv.T.to(tfit.dtype)                          # [B,K]

    # Back-compat alias used by the joint module.
    def _gt_coeffs(self, y: torch.Tensor) -> torch.Tensor:
        return self._fit_coeffs(y)


class ZernikeLitModule(ZernikeBasisLitModule):
    def __init__(self, cfg: Dict[str, Any]) -> None:
        super().__init__(cfg)
        self.lam_c = float(cfg.get("lambda_coeff", 1.0))
        self.lam_cons = float(cfg.get("lambda_cons", 0.1))

    def _shared_step(self, batch, stage: str):
        x, y = batch
        out = self(x)
        pmap, coeffs = out["map"], out["coeffs"]
        gt = self._gt_coeffs(y.detach())
        loss_pix = self._masked_criterion(pmap, y)
        loss_coeff = ((coeffs - gt) ** 2).mean()
        # pmap.detach() is intentional: the consistency term is a ONE-directional
        # regulariser that pulls the coeff head toward the pixel map, NOT a mutual
        # constraint. pmap's gradient comes from loss_pix (its primary supervision);
        # letting loss_cons also push pmap toward expand(coeffs) creates a circular
        # signal on an already-supervised map. This deviates from the design doc's
        # symmetric formulation by deliberate choice.
        loss_cons = self._masked_criterion(self.expand_map(coeffs), pmap.detach())
        loss = loss_pix + self.lam_c * loss_coeff + self.lam_cons * loss_cons
        if stage == "train":
            self.log("train_loss", loss, on_step=True, on_epoch=True, prog_bar=True, logger=True)
            return loss
        div = float(self.cfg.get("val_metric_divisor", 1.0))
        self.log("val_loss", loss, on_step=False, on_epoch=True, prog_bar=True, sync_dist=True, logger=True)
        with torch.no_grad():
            pm = pmap.detach().float() * (div if div != 1.0 else 1.0)
            ym = y.detach().float() * (div if div != 1.0 else 1.0)
            val_rmse = (((pm - ym) ** 2).mean() ** 0.5) * 1e9
            coeff_rmse = ((coeffs.detach().float() - gt.float()) ** 2).mean() ** 0.5
        self.log("val_rmse", val_rmse, on_step=False, on_epoch=True, prog_bar=True, sync_dist=True, logger=True)
        self.log("val_coeff_rmse", coeff_rmse, on_step=False, on_epoch=True, sync_dist=True, logger=True)
        return loss

    def expand_map(self, coeffs: torch.Tensor) -> torch.Tensor:
        return self.model.expand(coeffs)

    def forward(self, x):
        return self.model(x)

    def predict_step(self, batch, batch_idx):
        x, y, idx = batch
        return {"idx": idx, "pred": self.model(x)["map"], "input": x, "target": y}


class ZernikeConstraintLitModule(ZernikeBasisLitModule):
    """Plain pixel U-Net + modal-space constraint on the *prediction*.

    loss = loss_pix + lambda_coeff * || fit(pmap) - fit(y) ||^2 (mean over K).
    The coefficients are the least-squares projection of the predicted map onto
    the 33-mode basis, so the constraint forces the prediction's modal content
    to match the target's. No coeff head; forward/predict_step/eval reuse the
    plain bench path (tensor pixel map)."""

    def __init__(self, cfg: Dict[str, Any]) -> None:
        super().__init__(cfg)
        self.lam_c = float(cfg.get("lambda_coeff", 1.0))

    def _shared_step(self, batch, stage: str):
        x, y = batch
        pmap = self(x)                                  # [B,1,H,W] pixel map
        loss_pix = self._masked_criterion(pmap, y)
        coeff_pred = self._fit_coeffs(pmap)             # projection of the PREDICTION
        coeff_gt = self._fit_coeffs(y.detach())         # target modal content
        loss_coeff = ((coeff_pred - coeff_gt) ** 2).mean()
        loss = loss_pix + self.lam_c * loss_coeff
        if stage == "train":
            # Log the raw (unweighted) components so the pix/coeff scale ratio is
            # observable directly from metrics.csv (drives lambda_coeff choice).
            self.log("train_loss", loss, on_step=True, on_epoch=True, prog_bar=True, logger=True)
            self.log("train_loss_pix", loss_pix, on_step=False, on_epoch=True, logger=True)
            self.log("train_loss_coeff", loss_coeff, on_step=False, on_epoch=True, logger=True)
            return loss
        div = float(self.cfg.get("val_metric_divisor", 1.0))
        self.log("val_loss", loss, on_step=False, on_epoch=True, prog_bar=True, sync_dist=True, logger=True)
        self.log("val_loss_pix", loss_pix, on_step=False, on_epoch=True, sync_dist=True, logger=True)
        self.log("val_loss_coeff", loss_coeff, on_step=False, on_epoch=True, sync_dist=True, logger=True)
        with torch.no_grad():
            pm = pmap.detach().float() * (div if div != 1.0 else 1.0)
            ym = y.detach().float() * (div if div != 1.0 else 1.0)
            val_rmse = (((pm - ym) ** 2).mean() ** 0.5) * 1e9
        self.log("val_rmse", val_rmse, on_step=False, on_epoch=True, prog_bar=True, sync_dist=True, logger=True)
        return loss
