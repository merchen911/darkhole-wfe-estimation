"""Photon noise with a FIXED raw-intensity -> photon conversion (``noise_model=photon_fixed``).

The default ``photon`` model rescales every frame to the same total, N(m) photons, which is right only
while every frame carries the same wavefront amplitude. Once the amplitude varies (KASI groups 02-04,
RESULTS §8aj/§8ao) that normalisation is unphysical: a nearly perfect dark hole would receive as many
photons as a badly aberrated frame. Here one conversion factor is fixed for the whole optical system,

    photons = N(m) * I / photon_ref_sum ,

so a star of magnitude m delivers N(m) photons to a frame whose raw sum equals ``photon_ref_sum`` and
proportionally more or fewer to brighter or darker frames. For the KASI GUI optics the reference is the
mean raw frame sum of the 20 nm baseline (group 00), so the 20 nm results keep their photon budget on
average. Poisson sampling, the Gaussian approximation above ``photon_thresh`` and the sweep grid are
inherited unchanged from the default model.
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from ..registry import NOISE_REGISTRY
from .defaults import PhotonNoise


class FixedPhotonNoise(PhotonNoise):
    name = "photon_fixed"

    def __init__(self, cfg: dict) -> None:
        super().__init__(cfg)
        ref = cfg.get("photon_ref_sum")
        if ref in (None, ""):
            raise ValueError("noise_model=photon_fixed needs photon_ref_sum (raw frame sum that receives N(m) photons)")
        self.ref_sum = float(ref)

    def apply(self, x: np.ndarray, level: float, rng: Optional[np.random.Generator]) -> np.ndarray:
        if level is None or float(level) <= 0.0:
            return np.asarray(x)
        photons = self._DS.fn_photons_per_frame(float(level), self.zero_mag_flux, self.exposure_time)
        scaled = np.asarray(x, dtype=np.float64) * (photons / self.ref_sum)
        return self._DS.addPhotonNoise(scaled, thresh=self.thresh, rng=rng)


@NOISE_REGISTRY.register("photon_fixed")
def _photon_fixed(cfg: dict) -> FixedPhotonNoise:
    return FixedPhotonNoise(cfg)
