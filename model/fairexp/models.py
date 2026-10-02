"""Base recommenders in numpy with hand-written, gradient-checked backward passes.

NCF (Sec. 3.2.1): a generalised matrix-factorisation branch plus a 64/32 ReLU MLP branch,
concatenated into a linear readout; embedding dimension 32; trained on 1-5 ratings by MSE;
batch 2048, Adam lr 0.002, at most 40 epochs, early stopping on validation RMSE, patience 5.

SVD++ (Koren 2008): mu + b_u + b_i + q_i . (p_u + |N(u)|^-1/2 sum_{j in N(u)} y_j), with N(u)
the user's training items; minibatch Adam with L2 regularisation, early stopping on
validation RMSE. The paper gives no SVD++ hyperparameters; ours are listed in DEFAULTS.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from .optim import Adam


def _scatter(n, idx, g):
    """Sum rows of g into n buckets by idx (a fast np.add.at via a sparse one-hot product)."""
    oh = sp.csr_matrix((np.ones(len(idx)), (idx, np.arange(len(idx)))), shape=(n, len(idx)))
    return np.asarray(oh @ g)


class NCF:
    name = "NCF"

    def __init__(self, n_users, n_items, dim=32, seed=42, init_mean=3.58):
        g = np.random.default_rng(seed)
        he = lambda i, o: g.normal(0, np.sqrt(2 / i), (o, i))
        self.p = {"Pg": g.normal(0, 0.05, (n_users, dim)), "Qg": g.normal(0, 0.05, (n_items, dim)),
                  "Pm": g.normal(0, 0.05, (n_users, dim)), "Qm": g.normal(0, 0.05, (n_items, dim)),
                  "W1": he(2 * dim, 64), "b1": np.zeros(64), "W2": he(64, 32), "b2": np.zeros(32),
                  "wo": g.normal(0, 0.05, dim + 32), "bo": np.array([init_mean])}
        self.nu, self.ni = n_users, n_items

    def forward(self, u, i, cache=False):
        p = self.p
        gmf = p["Pg"][u] * p["Qg"][i]
        h0 = np.hstack([p["Pm"][u], p["Qm"][i]])
        a1 = h0 @ p["W1"].T + p["b1"]; h1 = np.maximum(a1, 0)
        a2 = h1 @ p["W2"].T + p["b2"]; h2 = np.maximum(a2, 0)
        cat = np.hstack([gmf, h2])
        y = cat @ p["wo"] + p["bo"][0]
        if cache:
            self._c = (u, i, gmf, h0, a1, h1, a2, h2, cat)
        return y

    def backward(self, dy):
        u, i, gmf, h0, a1, h1, a2, h2, cat = self._c
        p, d = self.p, gmf.shape[1]
        g = {"wo": cat.T @ dy, "bo": np.array([dy.sum()])}
        dcat = np.outer(dy, p["wo"])
        dgmf, dh2 = dcat[:, :d], dcat[:, d:]
        da2 = dh2 * (a2 > 0); g["W2"] = da2.T @ h1; g["b2"] = da2.sum(0)
        da1 = (da2 @ p["W2"]) * (a1 > 0); g["W1"] = da1.T @ h0; g["b1"] = da1.sum(0)
        dh0 = da1 @ p["W1"]
        g["Pg"] = _scatter(self.nu, u, dgmf * p["Qg"][i]); g["Qg"] = _scatter(self.ni, i, dgmf * p["Pg"][u])
        g["Pm"] = _scatter(self.nu, u, dh0[:, :d]); g["Qm"] = _scatter(self.ni, i, dh0[:, d:])
        return g

    def predict(self, u, i, bs=65536):
        return np.concatenate([self.forward(u[s:s + bs], i[s:s + bs]) for s in range(0, len(u), bs)])


class SVDpp:
    name = "SVD++"

    def __init__(self, n_users, n_items, train_u, train_i, dim=32, seed=42, init_mean=3.58):
        g = np.random.default_rng(seed)
        self.p = {"bu": np.zeros(n_users), "bi": np.zeros(n_items),
                  "P": g.normal(0, 0.05, (n_users, dim)), "Q": g.normal(0, 0.05, (n_items, dim)),
                  "Y": g.normal(0, 0.05, (n_items, dim)), "mu": np.array([init_mean])}
        N = sp.csr_matrix((np.ones(len(train_u)), (train_u, train_i)), shape=(n_users, n_items))
        N.data[:] = 1.0; N.sum_duplicates(); N.data[:] = 1.0
        cnt = np.asarray(N.sum(1)).ravel()
        self.N = sp.diags(1 / np.sqrt(np.maximum(cnt, 1))) @ N
        self.N = self.N.tocsr()
        self.nu, self.ni = n_users, n_items

    def forward(self, u, i, cache=False):
        p = self.p
        uu, inv = np.unique(u, return_inverse=True)
        Nb = self.N[uu]
        imp = (Nb @ p["Y"])[inv]
        z = p["P"][u] + imp
        y = p["mu"][0] + p["bu"][u] + p["bi"][i] + (p["Q"][i] * z).sum(1)
        if cache:
            self._c = (u, i, uu, inv, Nb, z)
        return y

    def backward(self, dy):
        u, i, uu, inv, Nb, z = self._c
        p = self.p
        g = {"mu": np.array([dy.sum()]), "bu": np.bincount(u, dy, self.nu), "bi": np.bincount(i, dy, self.ni)}
        g["Q"] = _scatter(self.ni, i, dy[:, None] * z)
        gz = dy[:, None] * p["Q"][i]
        g["P"] = _scatter(self.nu, u, gz)
        gimp = _scatter(len(uu), inv, gz)
        g["Y"] = np.asarray(Nb.T @ gimp)
        return g

    def predict(self, u, i, bs=65536):
        return np.concatenate([self.forward(u[s:s + bs], i[s:s + bs]) for s in range(0, len(u), bs)])


DEFAULTS = {
    "NCF": dict(bs=2048, lr=0.002, max_epochs=40, patience=5, l2=0.0),
    "SVD++": dict(bs=4096, lr=0.003, max_epochs=40, patience=5, l2=0.02),  # Surprise-style reg 0.02 per rating
}


def train(model, u, i, r, uv, iv, rv, bs, lr, max_epochs, patience, l2, seed=42, log=print):
    """MSE training with validation-RMSE early stopping; restores the best epoch."""
    rng = np.random.default_rng(seed)
    opt = Adam(model.p, lr=lr)
    best, best_p, bad, hist = np.inf, None, 0, []
    for ep in range(max_epochs):
        order = rng.permutation(len(u))
        for s in range(0, len(u), bs):
            b = order[s:s + bs]
            y = model.forward(u[b], i[b], cache=True)
            dy = 2 * (y - r[b]) / len(b)
            g = model.backward(dy)
            if l2:   # per-rating L2 as in SGD matrix factorisation: reg * param for each occurrence, / batch
                cu = np.bincount(u[b], minlength=model.nu) / len(b)
                ci = np.bincount(i[b], minlength=model.ni) / len(b)
                for k, cnt in (("bu", cu), ("P", cu), ("Pg", cu), ("Pm", cu),
                               ("bi", ci), ("Q", ci), ("Y", ci), ("Qg", ci), ("Qm", ci)):
                    if k in g:
                        g[k] = g[k] + 2 * l2 * model.p[k] * (cnt if model.p[k].ndim == 1 else cnt[:, None])
            opt.step(g)
        rmse = float(np.sqrt(np.mean((model.predict(uv, iv) - rv) ** 2)))
        hist.append(rmse)
        log(f"  {model.name} epoch {ep + 1}: val RMSE {rmse:.4f}")
        if rmse < best - 1e-5:
            best, best_p, bad = rmse, {k: v.copy() for k, v in model.p.items()}, 0
        else:
            bad += 1
            if bad >= patience:
                break
    for k in model.p:
        model.p[k][...] = best_p[k]
    return {"best_val_rmse": best, "epochs_run": len(hist), "best_epoch": int(np.argmin(hist)) + 1, "history": hist}
