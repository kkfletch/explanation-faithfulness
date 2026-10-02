"""Bias features for MovieLens 1M, following the base paper, Section 2.2 (Eqs. 1-12).

All statistics use training interactions only. The split is per-user temporal:
for users with >= 3 interactions the latest becomes test and the one before it
validation; ties follow source-row order (stable sort).

Outputs (in out_dir):
  interactions.csv.gz  user, item, rating, ts, split
  features_raw.csv.gz  per training/val/test row: PB, IB, DB_gender, DB_age, DB_occupation, DB_zip
  scaler.json           per-feature training min/max (Eq. 12)
  items.csv.gz         item, title, genres
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

DEMOGRAPHICS = ["gender", "age", "occupation", "zip"]
FEATURES = ["PB", "IB", "DB_gender", "DB_age", "DB_occupation", "DB_zip"]
GROUPS = {"PB": ["PB"], "IB": ["IB"], "DB": ["DB_gender", "DB_age", "DB_occupation", "DB_zip"]}

# Paper, Sec. 4.1: selected input-bias parameters
ALPHA, BETA, ETA = 0.2, 0.1, 0.01


def load_ml1m(raw_dir: Path):
    kw = dict(sep="::", engine="python", encoding="latin-1")
    r = pd.read_csv(raw_dir / "ratings.dat", names=["user", "item", "rating", "ts"], **kw)
    u = pd.read_csv(raw_dir / "users.dat", names=["user", "gender", "age", "occupation", "zip"], **kw)
    m = pd.read_csv(raw_dir / "movies.dat", names=["item", "title", "genres"], **kw)
    return r, u, m


def temporal_split(r: pd.DataFrame) -> pd.DataFrame:
    r = r.reset_index(drop=True).copy()
    r["row"] = np.arange(len(r))
    r = r.sort_values(["user", "ts", "row"], kind="mergesort")
    r["pos_from_end"] = r.groupby("user").cumcount(ascending=False)
    n = r.groupby("user")["item"].transform("size")
    r["split"] = "train"
    r.loc[(n >= 3) & (r.pos_from_end == 0), "split"] = "test"
    r.loc[(n >= 3) & (r.pos_from_end == 1), "split"] = "val"
    return r.drop(columns=["pos_from_end"]).sort_values("row").drop(columns="row").reset_index(drop=True)


def popularity_bias(tr: pd.DataFrame) -> pd.Series:
    phi = tr.groupby("item").size()                       # Eq. 3: phi(i) = training count
    gap_global = phi.mean()                               # mean over distinct training items
    gap_p = tr.assign(phi=tr.item.map(phi)).groupby("user")["phi"].mean()
    return (gap_global - gap_p) / (gap_global + gap_p)    # Eq. 4


def interaction_bias(tr: pd.DataFrame, eta: float = ETA) -> pd.Series:
    t_tr = tr.ts.max()
    w = np.exp(-eta * (t_tr - tr.ts) / 86400.0)           # Eq. 11
    a = w.groupby(tr.user).sum()
    return pd.Series(rankdata(a.values, method="average") / len(a), index=a.index)


def demographic_bias(tr: pd.DataFrame, users: pd.DataFrame, d: str,
                     alpha: float = ALPHA, beta: float = BETA) -> pd.Series:
    items = np.sort(tr.item.unique())
    item_idx = pd.Series(np.arange(len(items)), index=items)
    vals = np.sort(users[d].astype(str).unique())
    val_idx = pd.Series(np.arange(len(vals)), index=vals)
    t = tr.merge(users[["user", d]], on="user")
    ii = item_idx[t.item].values
    vv = val_idx[t[d].astype(str)].values
    s = np.zeros((len(items), len(vals)))
    c = np.zeros((len(items), len(vals)))
    np.add.at(s, (ii, vv), t.rating.values)
    np.add.at(c, (ii, vv), 1)
    m = np.divide(s, c, out=np.zeros_like(s), where=c > 0)          # Eq. 5
    mu, sd = m.mean(0), m.std(0)                                     # population std
    e = np.where(sd > 0, (m - mu) / np.where(sd > 0, sd, 1), 0.0)    # Eq. 6; constant coord -> 0
    norm = np.linalg.norm(e, axis=1)
    en = np.divide(e, norm[:, None], out=np.zeros_like(e), where=norm[:, None] > 0)
    sim = en @ en.T                                                  # zero vector -> similarity 0
    dist = 1.0 - sim                                                 # Eq. 7
    np.fill_diagonal(dist, np.inf)
    n_users = tr.user.nunique()
    cov = (tr.groupby("item").user.nunique().reindex(items).values) / n_users   # Eq. 8
    db = np.zeros(len(items))
    for k in range(len(items)):
        nb = np.flatnonzero(dist[k] <= alpha)
        if nb.size:
            cd = np.abs(cov[k] - cov[nb]) / np.maximum(cov[k], cov[nb])          # Eq. 9
            db[k] = np.maximum(0.0, cd - beta).mean()                            # Eq. 10
    return pd.Series(db, index=items)


def build(raw_dir: Path, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    r, users, movies = load_ml1m(raw_dir)
    inter = temporal_split(r)
    tr = inter[inter.split == "train"]
    pb, ib = popularity_bias(tr), interaction_bias(tr)
    dbs = {d: demographic_bias(tr, users, d) for d in DEMOGRAPHICS}

    # Evaluation includes only pairs whose user and item are in training.
    keep = inter.user.isin(pb.index) & inter.item.isin(dbs["gender"].index)
    inter = inter[keep].reset_index(drop=True)
    feats = pd.DataFrame({
        "PB": inter.user.map(pb).values,
        "IB": inter.user.map(ib).values,
        **{f"DB_{d}": inter.item.map(dbs[d]).values for d in DEMOGRAPHICS},
    })
    trm = (inter.split == "train").values
    scaler = {f: {"min": float(feats.loc[trm, f].min()), "max": float(feats.loc[trm, f].max())} for f in FEATURES}
    inter.to_csv(out_dir / "interactions.csv.gz", index=False)
    pd.concat([inter[["user", "item", "split"]], feats], axis=1).to_csv(out_dir / "features_raw.csv.gz", index=False)
    movies.to_csv(out_dir / "items.csv.gz", index=False)
    (out_dir / "scaler.json").write_text(json.dumps(scaler, indent=2))
    print(inter.split.value_counts().to_dict())
    print(feats[trm].describe().T[["mean", "std", "min", "max"]])


def scale(feats: pd.DataFrame, scaler: dict) -> np.ndarray:
    """Eq. 12: x = clip(-1 + 2 (b - min)/(max - min), -1, 1); constant features -> 0."""
    cols = []
    for f in FEATURES:
        lo, hi = scaler[f]["min"], scaler[f]["max"]
        cols.append(np.zeros(len(feats)) if hi == lo else np.clip(-1 + 2 * (feats[f].values - lo) / (hi - lo), -1, 1))
    return np.stack(cols, axis=1)


if __name__ == "__main__":
    import sys
    build(Path(sys.argv[1]), Path(sys.argv[2]))
