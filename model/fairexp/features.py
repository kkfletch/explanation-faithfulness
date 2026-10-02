"""Bias features (base paper, Sec. 2.2, Eqs. 2-12), computed from training interactions only.

Two parameter sets are used by the paper:
  input features      (alpha, beta, eta) = (0.2, 0.1, 0.01)  -> fed to the JBF
  reference features  (alpha, beta, eta) = (0.3, 0.1, 0.01)  -> fixed target for dCor dependence
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import rankdata

INPUT_PARAMS = dict(alpha=0.2, beta=0.1, eta=0.01)
REFERENCE_PARAMS = dict(alpha=0.3, beta=0.1, eta=0.01)


def popularity_bias(tr: pd.DataFrame) -> pd.Series:
    phi = tr.groupby("item").size()                                   # Eq. 3
    gap_global = phi.mean()
    gap_p = tr.item.map(phi).groupby(tr.user).mean()
    return (gap_global - gap_p) / (gap_global + gap_p)                # Eq. 4


def interaction_bias(tr: pd.DataFrame, eta: float) -> pd.Series:
    w = np.exp(-eta * (tr.ts.max() - tr.ts) / 86400.0)                # Eq. 11
    a = w.groupby(tr.user).sum()
    return pd.Series(rankdata(a.values, method="average") / len(a), index=a.index)


def item_demographic_embedding(tr, users, d):
    items = np.sort(tr.item.unique())
    ii = pd.Series(np.arange(len(items)), index=items)
    vals = np.sort(users[d].astype(str).unique())
    vi = pd.Series(np.arange(len(vals)), index=vals)
    t = tr[["user", "item", "rating"]].merge(users[["user", d]], on="user")
    s = np.zeros((len(items), len(vals))); c = np.zeros_like(s)
    np.add.at(s, (ii[t.item].values, vi[t[d].astype(str)].values), t.rating.values)
    np.add.at(c, (ii[t.item].values, vi[t[d].astype(str)].values), 1)
    m = np.divide(s, c, out=np.zeros_like(s), where=c > 0)             # Eq. 5
    mu, sd = m.mean(0), m.std(0)
    e = np.where(sd > 0, (m - mu) / np.where(sd > 0, sd, 1), 0.0)     # Eq. 6
    return items, e


def demographic_bias(tr, users, d, alpha, beta) -> pd.Series:
    items, e = item_demographic_embedding(tr, users, d)
    nrm = np.linalg.norm(e, axis=1)
    en = np.divide(e, nrm[:, None], out=np.zeros_like(e), where=nrm[:, None] > 0)
    cov = tr.groupby("item").user.nunique().reindex(items).values / tr.user.nunique()   # Eq. 8
    n = len(items)
    # float64 for small catalogues (exact threshold ties), float32 beyond 20k items for memory/speed
    dt = np.float64 if n <= 20000 else np.float32
    en, cov_t = en.astype(dt), cov.astype(dt)
    chunk = max(64, int(2e7 // max(n, 1)))
    db = np.zeros(n)
    for s in range(0, n, chunk):                                      # cosine distance, Eq. 7
        e_ = min(n, s + chunk)
        dist = 1.0 - en[s:e_] @ en.T
        dist[np.arange(e_ - s), np.arange(s, e_)] = np.inf              # exclude the item itself
        nb = dist <= alpha
        ci, cj = cov_t[s:e_, None], cov_t[None, :]
        cd = np.abs(ci - cj) / np.maximum(ci, cj)                       # Eq. 9
        val = np.where(nb, np.maximum(0.0, cd - beta), 0.0).sum(1)
        cnt = nb.sum(1)
        db[s:e_] = np.divide(val, cnt, out=np.zeros(e_ - s), where=cnt > 0)   # Eq. 10; empty -> 0
    return pd.Series(db, index=items)


def feature_names(demos):
    return ["PB", "IB"] + [f"DB_{d}" for d in demos]


def compute(inter: pd.DataFrame, users: pd.DataFrame, demos, alpha, beta, eta) -> pd.DataFrame:
    tr = inter[inter.split == "train"]
    pb, ib = popularity_bias(tr), interaction_bias(tr, eta)
    cols = {"PB": inter.user.map(pb).values, "IB": inter.user.map(ib).values}
    for d in demos:
        cols[f"DB_{d}"] = inter.item.map(demographic_bias(tr, users, d, alpha, beta)).values
    return pd.DataFrame(cols)


def fit_scaler(raw: pd.DataFrame, train_mask) -> dict:
    return {c: (float(raw.loc[train_mask, c].min()), float(raw.loc[train_mask, c].max())) for c in raw}


def scale(raw: pd.DataFrame, scaler: dict) -> np.ndarray:
    """Eq. 12: clip(-1 + 2 (b - min)/(max - min), -1, 1); constant features -> 0."""
    out = []
    for c, (lo, hi) in scaler.items():
        out.append(np.zeros(len(raw)) if hi == lo else np.clip(-1 + 2 * (raw[c].values - lo) / (hi - lo), -1, 1))
    return np.stack(out, 1).astype(np.float64)
