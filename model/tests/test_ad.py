"""Finite-difference checks for every autodiff op, and for composite losses."""
import numpy as np
import scipy.sparse as sp

from fairexp import ad


def fd_check(build, params, tol=1e-6):
    out = build(); out.backward()
    for p in params:
        g = p.g.copy() if p.g is not None else np.zeros_like(p.v)
        flat = p.v.reshape(-1); gf = g.reshape(-1)
        for k in range(min(flat.size, 12)):
            old = flat[k]; e = 1e-6
            flat[k] = old + e; lp = build().v.sum()
            flat[k] = old - e; lm = build().v.sum()
            flat[k] = old
            num = (lp - lm) / (2 * e)
            assert abs(num - gf[k]) < tol * max(1, abs(num)), (num, gf[k])
        p.g = None


def test_elementwise_and_reductions():
    rng = np.random.default_rng(0)
    a = ad.param(rng.normal(size=(4, 3))); b = ad.param(rng.normal(size=(1, 3))); c = ad.param(rng.uniform(0.5, 2, (4, 3)))
    fd_check(lambda: (ad.exp(a * b) / c + ad.log(c) - a ** 2 + ad.tanh(a) * ad.sigmoid(b)).sum(), [a, b, c])
    fd_check(lambda: (ad.relu(a - 0.1) + ad.logsigmoid(a) + ad.sqrt(c)).mean(axis=0).sum(), [a, c])


def test_matmul_gather_spmm():
    rng = np.random.default_rng(1)
    X = ad.param(rng.normal(size=(6, 4))); W = ad.param(rng.normal(size=(4, 2)))
    S = sp.random(6, 6, density=0.5, random_state=0, format="csr")
    idx = np.array([0, 2, 2, 5])
    fd_check(lambda: (ad.spmm(S, X @ W)[idx] ** 2).sum(), [X, W])


def test_softmax_losses():
    rng = np.random.default_rng(2)
    L = ad.param(rng.normal(size=(5, 4))); y = np.array([0, 3, 1, 1, 2])
    fd_check(lambda: ad.cross_entropy(L, y), [L])
    fd_check(lambda: ad.logsumexp(L, axis=1).sum() + ad.normalize_rows(L).T.sum(), [L])


if __name__ == "__main__":
    test_elementwise_and_reductions(); test_matmul_gather_spmm(); test_softmax_losses(); print("autodiff checks passed")
