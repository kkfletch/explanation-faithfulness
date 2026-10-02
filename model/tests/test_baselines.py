"""Baseline checks: LightGCN and baseline losses against finite differences, sampler and
MFAIR behaviour on small synthetic data."""
import numpy as np

from fairexp import ad
from fairexp import baselines as B
from tests.test_ad import fd_check


def _data(nu=12, ni=15, n=80, seed=0):
    g = np.random.default_rng(seed)
    u = g.integers(0, nu, n); i = g.integers(0, ni, n); r = g.integers(1, 6, n).astype(float)
    return nu, ni, u, i, r


def test_lightgcn_and_pbiloss_gradients():
    nu, ni, u, i, r = _data()
    m = B.LightGCN(nu, ni, u, i, r.mean(), dim=4, layers=2, seed=1)
    P = {k: ad.param(v) for k, v in m.p.items()}
    su, si, sj = np.array([0, 1, 2]), np.array([3, 4, 5]), np.array([6, 7, 8])

    def build():
        base, E = B.mse_loss(m, P, u[:20], i[:20], r[:20], 1e-3)
        return base + (-ad.logsigmoid(m.score(E, P, su, si) - m.score(E, P, su, sj))).mean() * 0.1
    fd_check(build, list(P.values()))


def test_hsic_and_contrastive_gradients():
    g = np.random.default_rng(3)
    X = ad.param(g.normal(size=(9, 4))); Y = ad.const(g.normal(size=(9, 4)))
    Z = ad.param(g.normal(size=(9, 4)))
    fd_check(lambda: B.rbf_hsic(X, Y, bandwidth=3.0) * 10 + B.contrastive(X, Z), [X, Z], tol=1e-5)


def test_hsic_detects_dependence():
    g = np.random.default_rng(4)
    X = g.normal(size=(200, 3))
    dep = B.rbf_hsic(ad.const(X), ad.const(X ** 2 + 0.1 * g.normal(size=X.shape))).v
    ind = B.rbf_hsic(ad.const(X), ad.const(g.normal(size=X.shape))).v
    assert dep > 5 * ind


def test_pop_sampler():
    nu, ni, u, i, r = _data(nu=30, ni=40, n=400)
    s = B.PopSampler(nu, ni, u, i)
    su, si, sj = s.sample(np.arange(nu), np.random.default_rng(0))
    assert len(su) > 0 and s.is_pop[sj].all() and not s.is_pop[si].any()
    assert all(s.R[a, b] == 1 for a, b in zip(su, si)) and all(s.R[a, b] == 0 for a, b in zip(su, sj))


def test_mfair_moves_toward_target():
    g = np.random.default_rng(5)
    nu, ni = 20, 60
    u = np.repeat(np.arange(nu), 40); i = np.concatenate([g.choice(ni, 40, replace=False) for _ in range(nu)])
    grp = B.popularity_groups(ni, g.integers(0, 10, 500))          # items 0-9 dominate popularity
    F = np.eye(3)[grp]
    tgt = F.mean(0)
    score = -grp[i] + g.normal(0, 0.1, len(i))                      # base favours head items
    rank, swaps = B.mfair_rerank(u, i, score, [(F, tgt)])

    def tv(s):
        from fairexp.metrics import top10
        idx, uo, _ = top10(u, i, s)
        d = []
        for a in range(nu):
            items = i[idx[uo == a]]
            d.append(0.5 * np.abs(F[items].mean(0) - tgt).sum())
        return np.mean(d)
    assert swaps > 0 and tv(rank) < tv(score)


if __name__ == "__main__":
    for k, fn in list(globals().items()):
        if k.startswith("test_"):
            fn(); print("passed", k)
