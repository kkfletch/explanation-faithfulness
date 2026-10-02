"""Joint Bias Factor (Sec. 3.1-3.2) and its fairness-constrained training.

  b_j   = tanh(W_j x_j + a_j) in R^k, one per scalar bias feature           (Eq. 14)
  z     = [b_1 || ... || b_F || b_j * b_l for j < l]                          (Eq. 15)
  h     = ReLU(W_h z + a_h),  c = tanh(w_c . h + a_c) in [-1, 1]             (Eq. 16)
  r_fair = r_hat - lambda * c                                                 (Eq. 17)
  L = mean (r - r_fair)^2 + gamma * sum_g dCor^2(r_fair_S, X_S,g) + omega * mean c^2   (Eq. 18)
S is a seeded sample without replacement of up to 128 batch rows; PB and IB are scalar groups
and DB is the joint demographic group. Only the JBF is trained; the base model is frozen.
k = 16, hidden 32, batch 4096, Adam lr 0.001, at most 15 epochs, patience 4, gamma = 1, omega = 0.01.
"""
from __future__ import annotations

import itertools

import numpy as np

from .dcor import dcor2
from .optim import Adam

HP = dict(k=16, h=32, bs=4096, lr=1e-3, max_epochs=15, patience=4, gamma=1.0, omega=0.01, sample=128)


class JBF:
    def __init__(self, n_features, k=16, h=32, seed=42, interactions=True):
        g = np.random.default_rng(seed)
        self.F, self.k, self.inter = n_features, k, interactions
        self.pairs = list(itertools.combinations(range(n_features), 2)) if interactions else []
        zdim = (n_features + len(self.pairs)) * k
        # torch-like defaults: Linear(1, k) weights U(-1, 1); Linear(zdim, h) and Linear(h, 1) Kaiming-uniform
        self.p = {"W": g.uniform(-1, 1, (n_features, k)), "a": g.uniform(-1, 1, (n_features, k)),
                  "Wh": g.uniform(-1, 1, (h, zdim)) / np.sqrt(zdim), "ah": g.uniform(-1, 1, h) / np.sqrt(zdim),
                  "wc": g.uniform(-1, 1, h) / np.sqrt(h), "ac": g.uniform(-1, 1, 1) / np.sqrt(h)}

    def forward(self, x, cache=False):
        p = self.p
        b = np.tanh(x[:, :, None] * p["W"][None] + p["a"][None])
        z = np.concatenate([b.reshape(len(x), -1)] + [b[:, j] * b[:, l] for j, l in self.pairs], axis=1)
        pre = z @ p["Wh"].T + p["ah"]; hdn = np.maximum(pre, 0)
        c = np.tanh(hdn @ p["wc"] + p["ac"][0])
        if cache:
            self._c = (x, b, z, pre, hdn, c)
        return c

    def backward(self, dc):
        x, b, z, pre, hdn, c = self._c
        p, k, N, F = self.p, self.k, len(x), self.F
        g = {}
        dpc = dc * (1 - c ** 2)
        g["wc"], g["ac"] = hdn.T @ dpc, np.array([dpc.sum()])
        dpre = np.outer(dpc, p["wc"]) * (pre > 0)
        g["Wh"], g["ah"] = dpre.T @ z, dpre.sum(0)
        dz = dpre @ p["Wh"]
        db = dz[:, :F * k].reshape(N, F, k).copy()
        for n, (j, l) in enumerate(self.pairs):
            blk = dz[:, (F + n) * k:(F + n + 1) * k]
            db[:, j] += blk * b[:, l]; db[:, l] += blk * b[:, j]
        dpb = db * (1 - b ** 2)
        g["W"], g["a"] = (dpb * x[:, :, None]).sum(0), dpb.sum(0)
        return g

    def predict(self, x, bs=65536):
        return np.concatenate([self.forward(x[s:s + bs]) for s in range(0, len(x), bs)])


def _centre(d):
    return d - d.mean(0, keepdims=True) - d.mean(1, keepdims=True) + d.mean()


def dcor2_grad(y, feats):
    """dCor^2 (Eq. 19, with its numerical guards) between 1-D y and feats, and its gradient in y."""
    A = _centre(np.abs(y[:, None] - y[None, :]))
    B = _centre(np.sqrt(((feats[:, None, :] - feats[None, :, :]) ** 2).sum(-1)))
    n2 = len(y) ** 2
    vab = (A * B).sum() / n2
    va, vb = max(1e-12, (A * A).sum() / n2), max(1e-12, (B * B).sum() / n2)
    if vab <= 0:
        return 0.0, np.zeros_like(y)
    s = np.sign(y[:, None] - y[None, :])
    root = np.sqrt(va * vb)
    grad = (2 * (s * B).sum(1) / n2) / root - 0.5 * vab * (4 * (s * A).sum(1) / n2) / (va * root)
    return vab / root, grad


def loss_and_grad(m, x, r, rhat, lam, gamma, omega, xpen, groups, sample, grad=True):
    c = m.forward(x, cache=grad)
    y = rhat - lam * c
    loss = np.mean((r - y) ** 2) + omega * np.mean(c ** 2)
    dc = (2 * (r - y) * lam + 2 * omega * c) / len(x)
    if gamma and sample is not None and len(sample) > 2:
        for cols in groups.values():
            d2, gy = dcor2_grad(y[sample], xpen[sample][:, cols])
            loss += gamma * d2
            if grad:
                np.add.at(dc, sample, gamma * gy * (-lam))
    return (loss, m.backward(dc)) if grad else (loss, None)


def fit(x, r, rhat, xv, rv, rhatv, lam, groups, seed=42, interactions=True, drop_cols=(),
        hp=HP, log=print):
    """Fit a fresh correction at one lambda. drop_cols: model inputs zeroed (component ablations);
    the dependence penalty still uses the real features."""
    xin, xvin = x.copy(), xv.copy()
    xin[:, list(drop_cols)] = 0.0; xvin[:, list(drop_cols)] = 0.0
    m = JBF(x.shape[1], hp["k"], hp["h"], seed=seed, interactions=interactions)
    opt, rng = Adam(m.p, lr=hp["lr"]), np.random.default_rng(seed)
    best, best_p, bad, hist = np.inf, None, 0, []
    es_rows = np.sort(np.random.default_rng(seed).choice(len(xv), min(4000, len(xv)), replace=False))
    for ep in range(hp["max_epochs"]):
        order = rng.permutation(len(x))
        for s in range(0, len(x), hp["bs"]):
            b = order[s:s + hp["bs"]]
            smp = rng.choice(len(b), min(hp["sample"], len(b)), replace=False)
            _, g = loss_and_grad(m, xin[b], r[b], rhat[b], lam, hp["gamma"], hp["omega"], x[b], groups, smp)
            opt.step(g)
        cv = m.predict(xvin); yv = rhatv - lam * cv
        # early-stopping dependence on a fixed validation sample of at most 4,000 rows (O(n^2) cost);
        # selection and all reported dependence values use the full validation / test sets
        dep = sum(dcor2(yv[es_rows], xv[es_rows][:, cols]) for cols in groups.values())
        vloss = np.mean((rv - yv) ** 2) + hp["gamma"] * dep + hp["omega"] * np.mean(cv ** 2)
        hist.append(vloss)
        log(f"    JBF lam={lam:.1f} epoch {ep + 1}: val objective {vloss:.5f} (dep {dep:.4f}, mean|c| {np.abs(cv).mean():.3f})")
        if vloss < best - 1e-6:
            best, best_p, bad = vloss, {k: v.copy() for k, v in m.p.items()}, 0
        else:
            bad += 1
            if bad >= hp["patience"]:
                break
    for k in m.p:
        m.p[k][...] = best_p[k]
    m.drop_cols = list(drop_cols)
    return m, {"best_val_objective": best, "epochs_run": len(hist), "history": hist}


def correction(m, x):
    xin = x.copy(); xin[:, getattr(m, "drop_cols", [])] = 0.0
    return m.predict(xin)
