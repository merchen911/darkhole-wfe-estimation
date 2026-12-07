import sys, glob, csv
sys.path.insert(0, ".")
from ulbench.evaluate import _load_mask
import numpy as np

cfg = {"data_dir": "data/primary",
       "mask_file": "mask.npy"}
full = _load_mask(cfg, (180, 180))
er1 = _load_mask({**cfg, "mask_erode_px": 1}, (180, 180))
assert int(full.sum()) == 25448, full.sum()
assert int(er1.sum()) == 24940, er1.sum()

# a completed run's summary must carry the eroded column and eroded<=full
sums = sorted(glob.glob("results/runs/e008-f00-*/noise_sweep/noise_sweep_summary_by_magnitude.csv"))
if sums:
    with open(sums[0]) as f:
        rows = list(csv.DictReader(f))
    assert "rmse_scaled_mean_e1" in rows[0], "eroded summary column missing"
    noisy = [r for r in rows if r["has_noise"] == "1"]
    full_m = np.mean([float(r["rmse_scaled_mean"]) for r in noisy])
    er_m = np.mean([float(r["rmse_scaled_mean_e1"]) for r in noisy])
    assert er_m <= full_m + 1e-12, f"eroded {er_m} should be <= full {full_m}"
print("OK", "full", int(full.sum()), "erode1", int(er1.sum()))
