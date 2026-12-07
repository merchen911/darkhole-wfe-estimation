#!/usr/bin/env python
"""Second configuration, flux-matched networks on the independent set, all folds (RESULTS §8az, item 2).

Inputs (all on byte-identical test frames, one noise draw per magnitude):
  results/kasi/independent_g05/linear_fold{k}.npz      flux-matched linear, fold k (run_kasi_independent.py --phase linear)
  results/kasi/independent_g05/dl_fold{k}.npz          range-trained network e041, fold k
  results/kasi/independent_g05_fm/<exp>/dl_fold{k}.npz flux-matched network (e047 m=3, e048 m=6), fold k
                                                       (run_kasi_independent.py --phase dl --exp <exp> --folds k
                                                        --out results/kasi/independent_g05_fm/<exp>)
  results/kasi/crb_g01.json                            photon-noise Cramér–Rao bound per magnitude
Distances to the bound use sqrt(mean MSE), the convention of crb_g01 (about 1% above the mean RMSE).

Usage:  python -B analysis/combine_fm_independent.py  ->  results/kasi/flux_matched_independent_g05_5fold.{json,md}
"""
from __future__ import annotations
import sys as _sys
from pathlib import Path as _Path
_ROOT = _Path(__file__).resolve().parents[1]          # the repository root (README.md, "Layout")
_sys.path[:0] = [str(_ROOT / _d) for _d in ('linear', 'analysis', 'figures')] + [str(_ROOT)]   # code folders importable by name

import json
from pathlib import Path

import numpy as np

K = Path(__file__).resolve().parents[1] / "results" / "kasi"
NETS = {3.0: "e047", 6.0: "e048"}


def per_sample(path, m):
    z = np.load(path)
    i = list(np.round(z["levels"], 2)).index(round(m, 2))
    return np.asarray(z["test_per_sample"][i], np.float64)


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--lin-dir", default=str(K / "independent_g05"), help="linear_fold{k}.npz (recipe v2: independent_g05_v2)")
    ap.add_argument("--crb", default=str(K / "crb_g01.json"))
    ap.add_argument("--out", default=str(K / "flux_matched_independent_g05_5fold"))
    a = ap.parse_args()
    lin_dir, out_stem = Path(a.lin_dir), Path(a.out)
    crb = {round(r["m"], 2): r["crb"] for r in json.loads(Path(a.crb).read_text())["rows"]}
    out, md = {}, ["# Second configuration — flux-matched networks on the independent set (g05), all available folds", "",
                   "Masked RMSE over the eroded pupil (nm), byte-identical test frames. Ratios linear / network (> 1 = network better). "
                   "Distances to the Cramér–Rao bound use sqrt(mean MSE). `combine_fm_independent.py`, RESULTS §8az.", "",
                   "| m | folds | linear | range-trained (e041) | flux-matched | linear / flux-matched (per fold) | frames fm better | fm / CRB | linear / CRB | range / CRB |",
                   "|---|---|---|---|---|---|---|---|---|---|"]
    for m, exp in NETS.items():
        folds = [k for k in range(5) if (K / "independent_g05_fm" / exp / f"dl_fold{k}.npz").is_file()]
        rows = []
        for k in folds:
            lin = per_sample(lin_dir / f"linear_fold{k}.npz", m)
            rng = per_sample(K / "independent_g05" / f"dl_fold{k}.npz", m)
            fm = per_sample(K / "independent_g05_fm" / exp / f"dl_fold{k}.npz", m)
            rows.append(dict(fold=k, linear=lin.mean(), range=rng.mean(), fm=fm.mean(), ratio=lin.mean() / fm.mean(),
                             frac=float((lin > fm).mean()),
                             fm_crb=np.sqrt((fm ** 2).mean()) / crb[m], lin_crb=np.sqrt((lin ** 2).mean()) / crb[m],
                             range_crb=np.sqrt((rng ** 2).mean()) / crb[m]))
        g = lambda key: np.array([r[key] for r in rows])  # noqa: E731
        sd = lambda v: float(v.std(ddof=1)) if len(v) > 1 else 0.0  # noqa: E731
        s = {key: [float(g(key).mean()), sd(g(key))] for key in ("linear", "range", "fm", "ratio", "frac", "fm_crb", "lin_crb", "range_crb")}
        s.update(exp=exp, folds=folds, per_fold=[{k: (float(v) if not isinstance(v, int) else v) for k, v in r.items()} for r in rows])
        out[str(m)] = s
        pm = lambda key, p=3: f"{s[key][0]:.{p}f} ± {s[key][1]:.{p}f}"  # noqa: E731
        md.append(f"| {m:g} | {len(folds)} | {pm('linear')} | {pm('range')} | {pm('fm')} ({exp}) | {pm('ratio')} "
                  f"({', '.join(f'{r['ratio']:.2f}' for r in rows)}) | {pm('frac')} | {pm('fm_crb', 2)} | {pm('lin_crb', 2)} | {pm('range_crb', 2)} |")
    out_stem.with_suffix(".json").write_text(json.dumps(out, indent=1))
    out_stem.with_suffix(".md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
