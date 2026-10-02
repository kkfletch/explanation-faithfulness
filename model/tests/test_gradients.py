"""Finite-difference checks for every hand-written backward pass."""
import numpy as np

from fairexp.jbf import JBF, loss_and_grad
from fairexp.models import NCF, SVDpp


def _check(params, loss_fn, grads, names, rng, n=5, tol=1e-5):
    worst = 0.0
    for k in names:
        flat = params[k].reshape(-1)
        gflat = grads[k].reshape(-1)
        nz = np.flatnonzero(gflat) if np.any(gflat) else np.arange(flat.size)
        for idx in rng.choice(nz, min(n, nz.size), replace=False):
            old = flat[idx]; e = 1e-6
            flat[idx] = old + e; lp = loss_fn()
            flat[idx] = old - e; lm = loss_fn()
            flat[idx] = old
            num = (lp - lm) / (2 * e)
            diff = abs(num - gflat[idx])
            if diff > 1e-8:  # absolute floor: finite differences are accurate to ~1e-10
                worst = max(worst, diff / (abs(num) + abs(gflat[idx])))
    assert worst < tol, worst
    return worst


def test_ncf():
    rng = np.random.default_rng(0)
    m = NCF(7, 9, dim=4, seed=1)
    u = rng.integers(0, 7, 20); i = rng.integers(0, 9, 20); r = rng.uniform(1, 5, 20)
    loss = lambda: np.mean((m.forward(u, i) - r) ** 2)
    y = m.forward(u, i, cache=True); g = m.backward(2 * (y - r) / len(r))
    _check(m.p, loss, g, list(m.p), rng)


def test_svdpp():
    rng = np.random.default_rng(1)
    tu = rng.integers(0, 6, 40); ti = rng.integers(0, 8, 40)
    m = SVDpp(6, 8, tu, ti, dim=3, seed=2)
    u = rng.integers(0, 6, 15); i = rng.integers(0, 8, 15); r = rng.uniform(1, 5, 15)
    loss = lambda: np.mean((m.forward(u, i) - r) ** 2)
    y = m.forward(u, i, cache=True); g = m.backward(2 * (y - r) / len(r))
    _check(m.p, loss, g, list(m.p), rng)


def test_jbf_full_objective():
    rng = np.random.default_rng(2)
    for interactions in (True, False):
        m = JBF(n_features=6, k=3, h=5, seed=3, interactions=interactions)
        x = rng.uniform(-1, 1, (14, 6)); r = rng.uniform(1, 5, 14); rh = rng.uniform(1, 5, 14)
        smp = rng.choice(14, 10, replace=False)
        groups = {"PB": [0], "IB": [1], "DB": [2, 3, 4, 5]}
        loss = lambda: loss_and_grad(m, x, r, rh, 0.5, 1.0, 0.01, x, groups, smp, grad=False)[0]
        _, g = loss_and_grad(m, x, r, rh, 0.5, 1.0, 0.01, x, groups, smp)
        _check(m.p, loss, g, list(m.p), rng)


if __name__ == "__main__":
    test_ncf(); test_svdpp(); test_jbf_full_objective(); print("all gradient checks passed")
