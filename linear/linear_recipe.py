"""The linear reconstructor, recipe v2 (adopted 2026-11-19; RESULTS §8dq).

Why v2. The v1 recipe, used for every linear result up to manuscript v104, fitted the principal components on a
3,000-frame subset of the training split (the default `--pca-fit 3000` of the first baseline script, copied
since) and kept k = 500 components at every flux, with one photon-noise draw per training frame. CPU checks
on 2026-11-18 showed it under-fitted: with the PCA on every training frame and a rank chosen per flux, the error
falls by 2–13%, and four noise draws per frame take off another 2–3% (results/cpu_checks_2026-11-18.md).

Recipe v2, for one fit:
1. Draw K photon-noise realisations of every training frame (K = 4); draw 0 also serves the PCA.
2. Principal components of the features of draw 0 of all training frames (Gram trick, n ≤ 8,000), keeping
   k_max = the largest rank in K_GRID, at most n − 1 (7,999 for 8,000 frames: no truncation).
3. Scores of all K draws on those components; the targets are repeated K times.
4. Rank k (from K_GRID) and ridge penalty α (from ALPHA_GRID) are chosen together on a 10% inner holdout of
   the training wavefronts. All draws of a held-out wavefront are held out, so no wavefront is on both sides.
   The scores are standardised on the inner-training rows.
5. Refit with the chosen k and α on all rows (standardisation on all rows), as in v1.
Nothing here sees the validation frames.

Implementation (2026-11-19, same numbers as the first version to rounding): the K draws are generated in
parallel threads, and the (k, alpha) search uses one Cholesky factor per alpha for all ranks (`_select`).
At fold 0, m = 6 this reproduces k = 1500, alpha = 31.6, inner-holdout rmse 0.007719 and 2.6673 nm.
A fit with no noise (magnitude 0) uses K = 1: the caller passes K=1, since every draw would be the same frame.
Fits are cached and shared by all scripts through `linear_cache.py`.

`fit(...)` returns a Predictor with .coeffs(noisy_frames) → coefficients in tensor scale (map / divisor), the
same convention as the v1 scripts.
"""
from __future__ import annotations
import sys as _sys
from pathlib import Path as _Path
_ROOT = _Path(__file__).resolve().parents[1]          # the repository root (README.md, "Layout")
_sys.path[:0] = [str(_ROOT / _d) for _d in ('linear', 'analysis', 'figures')] + [str(_ROOT)]   # code folders importable by name

import time
from dataclasses import dataclass

import numpy as np

K_DRAWS = 4
K_GRID = (250, 500, 1000, 1500, 2000, 3000, 4000, 6000, 7999)
ALPHA_GRID = np.logspace(-5, 5, 21)
INNER_FRAC = 0.1


@dataclass
class Predictor:
    feats: object
    mean_feat: np.ndarray
    V: np.ndarray
    zmean: np.ndarray
    zstd: np.ndarray
    W: np.ndarray
    cmean: np.ndarray
    k: int
    alpha: float
    holdout_rmse: float
    grid_rmse: object = None          # inner-holdout RMSE [len(ranks searched), len(ALPHA_GRID)]
    grid_ks: object = None

    def affine(self):
        """The fitted map as coefficients = features @ M + b (float64): M [d, c], b [c]."""
        Wp = self.W / self.zstd[:, None]
        M = self.V[:, :self.k].astype(np.float64) @ Wp
        b = self.cmean - (self.zmean / self.zstd) @ self.W - self.mean_feat.astype(np.float64) @ M
        return M, b

    def coeffs(self, noisy, chunk=2000):
        out = []
        for s in range(0, len(noisy), chunk):
            z = (self.feats(noisy[s:s + chunk]) - self.mean_feat) @ self.V[:, :self.k]
            out.append(((z - self.zmean) / self.zstd) @ self.W + self.cmean)
        return np.concatenate(out, axis=0)


def _pca(F, kmax):
    """Principal directions of F [n, d] (float64) via the Gram matrix; returns mean [d], V [d, kmax]."""
    mean = F.mean(axis=0)
    X = F - mean
    G = X @ X.T
    w, U = np.linalg.eigh(G)
    order = np.argsort(w)[::-1][:kmax]
    w = np.clip(w[order], 1e-12, None)
    V = (X.T @ U[:, order]) / np.sqrt(w)[None, :]
    return mean, V


def _select(A, B, Zv, Cv, ks, alpha_grid):
    """Inner-holdout RMSE for every rank k in ks (ascending prefixes) and every alpha.

    Same numbers as solving (A[:k, :k] + alpha I) W = B[:k] for each (k, alpha), but with one Cholesky
    factor per alpha: the leading k x k block of the factor of A + alpha I is the factor of
    A[:k, :k] + alpha I, and forward substitution is prefix-consistent. With G = L^-1 Zv^T and
    y = L^-1 B, the holdout prediction of rank k is G[:k]^T y[:k], a running sum over components."""
    from scipy.linalg import cholesky, solve_triangular
    kmax = A.shape[0]
    R = np.empty((len(ks), len(alpha_grid)))
    ZvT = np.ascontiguousarray(Zv.T)
    for ia, alpha in enumerate(alpha_grid):
        Aa = A.copy(); Aa[np.diag_indices(kmax)] += alpha
        L = cholesky(Aa, lower=True, overwrite_a=True, check_finite=False)
        y = solve_triangular(L, B, lower=True, check_finite=False)
        G = solve_triangular(L, ZvT, lower=True, check_finite=False)
        del L
        P = np.zeros_like(Cv); prev = 0
        for ik, k in enumerate(ks):
            P += G[prev:k].T @ y[prev:k]; prev = k
            R[ik, ia] = np.sqrt(np.mean((P - Cv) ** 2))
    return R


def _fit_torch_lean(Fs, C_train, feats, rng, K, n, kmax, k_grid, alpha_grid, inner_frac, chunk, device, log, t0):
    """Steps 2-5 for large n (e.g. the 16,000-frame amplitude training set) on a 12 GB GPU: the same operations
    and precision as _fit_torch, but the score matrix Z [K n, kmax] stays on the CPU and every product over its
    rows (normal matrix, right-hand side, standardisation) is accumulated on the GPU in row blocks."""
    import torch
    dev = torch.device(device)
    f64 = torch.float64
    d = Fs[0].shape[1]
    cb = 2048                                       # feature-column block for the Gram matrix and V
    mean = torch.from_numpy(Fs[0].astype(np.float64).mean(0)).to(dev)
    G = torch.zeros((n, n), dtype=f64, device=dev)
    for c0 in range(0, d, cb):
        Xc = torch.from_numpy(Fs[0][:, c0:c0 + cb]).to(dev, f64) - mean[c0:c0 + cb]
        G.addmm_(Xc, Xc.T)               # in place: no n x n temporary
        del Xc
    try:
        w, U = torch.linalg.eigh(G)
        del G
        order = torch.argsort(w, descending=True)[:kmax]
        w = torch.clamp(w[order], min=1e-12)
        Uk = U[:, order].contiguous(); del U
    except torch.OutOfMemoryError:       # eigh of n = 16,000 needs ~8 GB more than G; fall back to LAPACK on the CPU
        from scipy.linalg import eigh as _eigh
        Gc = G.cpu().numpy(); del G
        torch.cuda.empty_cache()
        if log:
            log(f"    GPU eigh out of memory: eigendecomposition of the {n} x {n} Gram matrix on the CPU")
        wc, Uc = _eigh(Gc, subset_by_index=[n - kmax, n - 1], driver="evr", overwrite_a=True, check_finite=False)
        del Gc
        order = np.argsort(wc)[::-1]
        w = torch.from_numpy(np.clip(wc[order], 1e-12, None)).to(dev)
        Uk = torch.from_numpy(np.ascontiguousarray(Uc[:, order])).to(dev); del Uc
    V = torch.empty((d, kmax), dtype=torch.float32, device=dev)
    for c0 in range(0, d, cb):
        Xc = torch.from_numpy(Fs[0][:, c0:c0 + cb]).to(dev, f64) - mean[c0:c0 + cb]
        V[c0:c0 + cb] = ((Xc.T @ Uk) / torch.sqrt(w)[None, :]).to(torch.float32)
        del Xc
    del Uk, w
    torch.cuda.empty_cache()
    mean32 = mean.to(torch.float32)
    if log:
        log(f"    timing: PCA {time.time() - t0:.0f}s (GPU, lean)")
    Z = np.empty((K * n, kmax))
    for dd in range(K):
        for s in range(0, n, chunk):
            e = min(s + chunk, n)
            Z[dd * n + s:dd * n + e] = ((torch.from_numpy(Fs[dd][s:e]).to(dev) - mean32) @ V).to(f64).cpu().numpy()
        Fs[dd] = None
    C = np.tile(C_train, (K, 1))
    perm = rng.permutation(n); n_val = max(1, int(n * inner_frac))
    gv, gt = perm[:n_val], perm[n_val:]
    vi = np.concatenate([gv + dd * n for dd in range(K)]); ti = np.concatenate([gt + dd * n for dd in range(K)])
    ks = [k for k in k_grid if k <= kmax]
    km = max(ks)

    def col_stats(rows, ncols):                     # mean and population s.d. of Z[rows, :ncols], two passes
        s1 = torch.zeros(ncols, dtype=f64, device=dev); s2 = torch.zeros(ncols, dtype=f64, device=dev)
        for s in range(0, len(rows), 4096):
            s1 += torch.from_numpy(Z[rows[s:s + 4096], :ncols]).to(dev).sum(0)
        m = s1 / len(rows)
        for s in range(0, len(rows), 4096):
            s2 += ((torch.from_numpy(Z[rows[s:s + 4096], :ncols]).to(dev) - m) ** 2).sum(0)
        return m, torch.sqrt(s2 / len(rows)) + 1e-8

    def normal_eq(rows, ncols, zm, zs, Cc):         # (Zs^T Zs, Zs^T Cc) over the given rows, blockwise
        A = torch.zeros((ncols, ncols), dtype=f64, device=dev); B = torch.zeros((ncols, Cc.shape[1]), dtype=f64, device=dev)
        for s in range(0, len(rows), 4096):
            b = (torch.from_numpy(Z[rows[s:s + 4096], :ncols]).to(dev) - zm) / zs
            A += b.T @ b; B += b.T @ torch.from_numpy(Cc[s:s + 4096]).to(dev)
        return A, B

    zm, zs = col_stats(ti, km)
    cm = C[ti].mean(0); Ct = C[ti] - cm; Cv = torch.from_numpy(C[vi] - cm).to(dev)
    A, B = normal_eq(ti, km, zm, zs, Ct)
    Zv = (torch.from_numpy(Z[vi, :km]).to(dev) - zm) / zs
    if log:
        log(f"    timing: draws+PCA+projection {time.time() - t0:.0f}s (GPU, lean)")
    ZvT = Zv.T.contiguous(); del Zv
    R = np.empty((len(ks), len(alpha_grid)))
    for ia, alpha in enumerate(alpha_grid):
        Aa = A.clone(); Aa.diagonal().add_(float(alpha))
        L = torch.linalg.cholesky(Aa); del Aa
        y = torch.linalg.solve_triangular(L, B, upper=False)
        Gm = torch.linalg.solve_triangular(L, ZvT, upper=False)
        del L
        P = torch.zeros_like(Cv); prev = 0
        for ik, k in enumerate(ks):
            P += Gm[prev:k].T @ y[prev:k]; prev = k
            R[ik, ia] = float(torch.sqrt(torch.mean((P - Cv) ** 2)))
        del Gm, y
    del A, B, ZvT
    ik, ia = np.unravel_index(int(np.argmin(R)), R.shape)
    k, alpha, hr = ks[ik], float(alpha_grid[ia]), float(R[ik, ia])
    if log:
        log(f"    timing: (k, alpha) selection {time.time() - t0:.0f}s (GPU, lean)")
    allrows = np.arange(K * n)
    zmean, zstd = col_stats(allrows, k)
    cmean = C.mean(0)
    Mx, Rh = normal_eq(allrows, k, zmean, zstd, C - cmean)
    Mx.diagonal().add_(alpha)
    W = torch.linalg.solve(Mx, Rh)
    out = Predictor(feats, mean32.cpu().numpy(), V[:, :k].contiguous().cpu().numpy(), zmean.cpu().numpy(),
                    zstd.cpu().numpy(), W.cpu().numpy(), cmean, k, alpha, hr, R, ks)
    del Mx, Rh, W, V, Z
    torch.cuda.empty_cache()
    if log:
        log(f"    linear v2: k={k}, alpha={alpha:g}, inner-holdout rmse={hr:.4g} (tensor scale), K={K}, n={n} "
            f"(GPU {device}, lean)")
    return out


def _fit_torch(Fs, C_train, feats, rng, K, n, kmax, k_grid, alpha_grid, inner_frac, chunk, device, log, t0):
    """Steps 2-5 of `fit` on a GPU with torch: the same operations in the same precision as the numpy path
    (float64, except the float32 projection), so the result agrees with it to rounding."""
    import torch
    dev = torch.device(device)
    f64 = torch.float64
    # PCA of draw 0 (Gram trick), as _pca
    X = torch.from_numpy(Fs[0]).to(dev, f64)
    mean = X.mean(0)
    X -= mean
    w, U = torch.linalg.eigh(X @ X.T)
    order = torch.argsort(w, descending=True)[:kmax]
    w = torch.clamp(w[order], min=1e-12)
    V = ((X.T @ U[:, order]) / torch.sqrt(w)[None, :]).to(torch.float32)
    del X, U, w
    mean32 = mean.to(torch.float32)
    if log:
        log(f"    timing: PCA {time.time() - t0:.0f}s (GPU)")
    Z = torch.empty((K * n, V.shape[1]), dtype=f64, device=dev)
    for d in range(K):
        for s in range(0, n, chunk):
            e = min(s + chunk, n)
            Z[d * n + s:d * n + e] = ((torch.from_numpy(Fs[d][s:e]).to(dev) - mean32) @ V).to(f64)
        Fs[d] = None
    C = torch.from_numpy(np.tile(C_train, (K, 1))).to(dev, f64)
    perm = rng.permutation(n); n_val = max(1, int(n * inner_frac))
    gv, gt = perm[:n_val], perm[n_val:]
    vi = torch.from_numpy(np.concatenate([gv + d * n for d in range(K)])).to(dev)
    ti = torch.from_numpy(np.concatenate([gt + d * n for d in range(K)])).to(dev)
    Zt = Z[ti]
    zm, zs = Zt.mean(0), Zt.std(0, correction=0) + 1e-8
    Zt -= zm; Zt /= zs
    Zv = (Z[vi] - zm) / zs
    cm = C[ti].mean(0); Ct = C[ti] - cm; Cv = C[vi] - cm
    ks = [k for k in k_grid if k <= kmax]
    km = max(ks)
    A = Zt[:, :km].T @ Zt[:, :km]; B = Zt[:, :km].T @ Ct
    del Zt, Ct
    if log:
        log(f"    timing: draws+PCA+projection {time.time() - t0:.0f}s (GPU)")
    ZvT = Zv[:, :km].T.contiguous()
    R = np.empty((len(ks), len(alpha_grid)))
    for ia, alpha in enumerate(alpha_grid):
        Aa = A.clone(); Aa.diagonal().add_(float(alpha))
        L = torch.linalg.cholesky(Aa); del Aa
        y = torch.linalg.solve_triangular(L, B, upper=False)
        G = torch.linalg.solve_triangular(L, ZvT, upper=False)
        del L
        P = torch.zeros_like(Cv); prev = 0
        for ik, k in enumerate(ks):
            P += G[prev:k].T @ y[prev:k]; prev = k
            R[ik, ia] = float(torch.sqrt(torch.mean((P - Cv) ** 2)))
        del G, y
    del A, B, ZvT, Zv
    ik, ia = np.unravel_index(int(np.argmin(R)), R.shape)
    k, alpha, hr = ks[ik], float(alpha_grid[ia]), float(R[ik, ia])
    if log:
        log(f"    timing: (k, alpha) selection {time.time() - t0:.0f}s (GPU)")
    Zk = Z[:, :k]
    zmean, zstd = Zk.mean(0), Zk.std(0, correction=0) + 1e-8
    Zs = (Zk - zmean) / zstd
    del Z, Zk
    cmean = C.mean(0)
    Mx = Zs.T @ Zs; Mx.diagonal().add_(alpha)
    W = torch.linalg.solve(Mx, Zs.T @ (C - cmean))
    out = Predictor(feats, mean32.cpu().numpy(), V[:, :k].contiguous().cpu().numpy(), zmean.cpu().numpy(),
                    zstd.cpu().numpy(), W.cpu().numpy(), cmean.cpu().numpy(), k, alpha, hr, R, ks)
    del Zs, Mx, W, V, C
    torch.cuda.empty_cache()
    if log:
        log(f"    linear v2: k={k}, alpha={alpha:g}, inner-holdout rmse={hr:.4g} (tensor scale), K={K}, n={n} (GPU {device})")
    return out


def fit(train_frames, C_train, noise, feats, rng, *, K=K_DRAWS, k_grid=K_GRID, alpha_grid=ALPHA_GRID,
        inner_frac=INNER_FRAC, chunk=2000, log=None, device=None, lean=False):
    """train_frames [n,H,W] clean frames; C_train [n,c] target coefficients; noise(frames, rng) -> noisy frames
    (the caller fixes the flux, or draws a magnitude per frame); feats(noisy) -> [b, d] float32.
    device: None (numpy, CPU) or a torch device string such as "cuda:0" for steps 2-5 (the draws stay on the CPU)."""
    t0 = time.time()
    n = len(train_frames)
    kmax = min(max(k_grid), n - 1)
    draws = [np.random.default_rng([int(rng.integers(2 ** 31)), d]) for d in range(K)]

    def draw_feats(d):          # draw d of every frame, chunks in order (one generator per draw)
        return np.concatenate([feats(noise(train_frames[s:s + chunk], draws[d])) for s in range(0, n, chunk)], axis=0)

    # the K draws are generated in parallel threads (numpy releases the GIL while sampling); each draw has its
    # own generator, so the frames are the same as drawing them one after another
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(K) as ex:
        Fs = list(ex.map(draw_feats, range(K)))
    if log:
        log(f"    timing: {K} draws {time.time() - t0:.0f}s")
    if device is not None:
        f = _fit_torch_lean if (lean or n > 8000) else _fit_torch
        return f(Fs, C_train, feats, rng, K, n, kmax, k_grid, alpha_grid, inner_frac, chunk, device, log, t0)
    # draw 0 of every frame: PCA, and the first regression draw
    mean_feat, V = _pca(Fs[0].astype(np.float64), kmax)
    mean_feat = mean_feat.astype(np.float32); V = V.astype(np.float32)
    if log:
        log(f"    timing: PCA {time.time() - t0:.0f}s")
    Z = np.empty((K * n, V.shape[1]))
    for d in range(K):
        for s in range(0, n, chunk):
            e = min(s + chunk, n)
            Z[d * n + s:d * n + e] = (Fs[d][s:e] - mean_feat) @ V
        Fs[d] = None
    C = np.tile(C_train, (K, 1))
    # inner holdout by wavefront
    perm = rng.permutation(n); n_val = max(1, int(n * inner_frac))
    gv, gt = perm[:n_val], perm[n_val:]
    vi = np.concatenate([gv + d * n for d in range(K)]); ti = np.concatenate([gt + d * n for d in range(K)])
    Zt, Zv = Z[ti], Z[vi]
    zm, zs = Zt.mean(0), Zt.std(0) + 1e-8
    Zt = (Zt - zm) / zs; Zv = (Zv - zm) / zs
    cm = C[ti].mean(0); Ct = C[ti] - cm; Cv = C[vi] - cm
    A_full = Zt.T @ Zt; B_full = Zt.T @ Ct
    if log:
        log(f"    timing: draws+PCA+projection {time.time() - t0:.0f}s")
    ks = [k for k in k_grid if k <= kmax]
    R = _select(A_full[:max(ks), :max(ks)], B_full[:max(ks)], Zv[:, :max(ks)], Cv, ks, alpha_grid)
    del A_full, B_full, Zt, Zv
    ik, ia = np.unravel_index(int(np.argmin(R)), R.shape)      # first minimum in (k, alpha) order, as before
    best = (ks[ik], float(alpha_grid[ia]), float(R[ik, ia]))
    if log:
        log(f"    timing: (k, alpha) selection {time.time() - t0:.0f}s")
    k, alpha, hr = best
    Zk = Z[:, :k]
    zmean, zstd = Zk.mean(0), Zk.std(0) + 1e-8
    Zs = (Zk - zmean) / zstd
    cmean = C.mean(0)
    W = np.linalg.solve(Zs.T @ Zs + alpha * np.eye(k), Zs.T @ (C - cmean))
    if log:
        log(f"    linear v2: k={k}, alpha={alpha:g}, inner-holdout rmse={hr:.4g} (tensor scale), K={K}, n={n}")
    return Predictor(feats, mean_feat, V, zmean, zstd, W, cmean, k, alpha, hr, R, ks)
