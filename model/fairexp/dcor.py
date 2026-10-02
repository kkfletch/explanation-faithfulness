"""Distance correlation (Szekely et al. 2007), memory-safe for up to ~20k rows.

dcor(x, y) returns dCor (not squared). The selection objective uses squared values.
Rows are processed in chunks so no n x n matrix is ever held.
"""
from __future__ import annotations

import numpy as np


def _as2d(v):
    v = np.asarray(v, dtype=np.float64)
    return v[:, None] if v.ndim == 1 else v


def _dist_rows(a, rows):
    return np.sqrt(((a[rows][:, None, :] - a[None, :, :]) ** 2).sum(-1)) if a.shape[1] > 1 \
        else np.abs(a[rows, 0][:, None] - a[None, :, 0])


def dcor2(x, y, chunk=1024) -> float:
    x, y = _as2d(x), _as2d(y)
    n = len(x)
    mx, my = np.zeros(n), np.zeros(n)
    for s in range(0, n, chunk):
        r = np.arange(s, min(n, s + chunk))
        mx[r] = _dist_rows(x, r).mean(1); my[r] = _dist_rows(y, r).mean(1)
    gx, gy = mx.mean(), my.mean()
    sxy = sxx = syy = 0.0
    for s in range(0, n, chunk):
        r = np.arange(s, min(n, s + chunk))
        A = _dist_rows(x, r) - mx[r][:, None] - mx[None, :] + gx
        B = _dist_rows(y, r) - my[r][:, None] - my[None, :] + gy
        sxy += (A * B).sum(); sxx += (A * A).sum(); syy += (B * B).sum()
    vxy, vxx, vyy = sxy / n**2, sxx / n**2, syy / n**2
    return float(max(0.0, vxy) / np.sqrt(max(1e-12, vxx) * max(1e-12, vyy)))


def dcor(x, y, chunk=1024) -> float:
    return float(np.sqrt(dcor2(x, y, chunk)))
