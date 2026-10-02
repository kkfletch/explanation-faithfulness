"""Evaluation measures as defined in the base paper, Sec. 4.2.1 and Sec. 5.

Observed histories (all training-known observed pairs, training rows included):
  RMSE, MAE; NDCG@10 ranking each user's already-rated items (gain 2^r - 1, log2 discount);
  Gini over top-10 placement counts (items never placed excluded); ILD = mean pairwise Jaccard
  distance between genre sets in a user's top 10; group score = mean over groups of the
  interaction-weighted group mean prediction, score gap = max - min group mean, both averaged
  across attributes; group score shift = mean |group mean - base group mean|, within attribute
  then across attributes; score-sum Gini (Table 10) over per-item score sums minus the minimum.
Held-out pairs: RMSE, MAE, dCor between adjusted scores and fixed-reference PB, IB, DB (DB
  joint), and demographic MAE gaps (groups with >= 20 rows; < 2 such groups -> undefined).
"""
from __future__ import annotations

import numpy as np

from .dcor import dcor


def rmse(y, p):
    return float(np.sqrt(np.mean((y - p) ** 2)))


def mae(y, p):
    return float(np.mean(np.abs(y - p)))


def top10(u, i, score, k=10):
    order = np.lexsort((-score, u))
    uo = u[order]
    start = np.r_[0, np.flatnonzero(np.diff(uo)) + 1]
    rank = np.arange(len(uo)) - np.repeat(start, np.diff(np.r_[start, len(uo)]))
    keep = rank < k
    return order[keep], uo[keep], rank[keep]


def ndcg10(u, r, score, k=10):
    idx, uo, rank = top10(u, np.zeros_like(u), score, k)
    disc = 1 / np.log2(rank + 2)
    dcg = np.bincount(uo, (2 ** r[idx] - 1) * disc)
    idx2, uo2, rank2 = top10(u, np.zeros_like(u), r + 0.0, k)     # ideal ordering by true rating
    idcg = np.bincount(uo2, (2 ** r[idx2] - 1) / np.log2(rank2 + 2), minlength=len(dcg))
    users = np.unique(u)
    return float(np.mean(dcg[users] / np.where(idcg[users] > 0, idcg[users], 1)))


def gini(values):
    v = np.sort(np.asarray(values, dtype=float))
    n = len(v)
    if n == 0 or v.sum() == 0:
        return 0.0
    return float((2 * np.arange(1, n + 1) - n - 1) @ v / (n * v.sum()))


def top10_gini(u, i, score):
    idx, _, _ = top10(u, i, score)
    counts = np.bincount(i[idx])
    return gini(counts[counts > 0])


def ild(u, i, score, genre_mat):
    if genre_mat is None:
        return float("nan")
    idx, uo, _ = top10(u, i, score)
    items = i[idx]
    start = np.r_[0, np.flatnonzero(np.diff(uo)) + 1, len(uo)]
    import scipy.sparse as sp
    G = sp.csr_matrix(genre_mat).astype(np.int32)                      # dense input also accepted
    sizes = np.asarray(G.sum(1)).ravel()
    vals = []
    for a, b in zip(start[:-1], start[1:]):
        L = items[a:b]
        if len(L) < 2:
            continue
        GL = G[L].toarray()
        inter = GL @ GL.T
        union = sizes[L][:, None] + sizes[L][None, :] - inter
        jd = 1 - np.divide(inter, union, out=np.zeros(inter.shape), where=union > 0)
        iu = np.triu_indices(len(L), 1)
        vals.append(jd[iu].mean())
    return float(np.mean(vals))


def group_means(u, score, user_groups):
    """user_groups: array (n_users,) of group labels for one attribute."""
    g = user_groups[u]
    labels, inv = np.unique(g, return_inverse=True)
    return dict(zip(labels, np.bincount(inv, score) / np.bincount(inv)))


def group_summary(u, score, attrs: dict):
    per = {}
    for a, grp in attrs.items():
        gm = group_means(u, score, grp)
        v = np.array(list(gm.values()))
        per[a] = {"score": float(v.mean()), "gap": float(v.max() - v.min()), "means": gm}
    return {"group_score": float(np.mean([p["score"] for p in per.values()])),
            "score_gap": float(np.mean([p["gap"] for p in per.values()])), "per_attribute": per}


def group_shift(summary, base_summary):
    shifts = []
    for a, p in summary["per_attribute"].items():
        b = base_summary["per_attribute"][a]["means"]
        shifts.append(np.mean([abs(p["means"][k] - b[k]) for k in p["means"]]))
    return float(np.mean(shifts))


def score_sum_gini(i, score, n_items):
    s = np.bincount(i, score, minlength=n_items)
    return gini(s - s.min())


def mae_gaps(u, y, p, attrs: dict, min_rows=20):
    out = {}
    for a, grp in attrs.items():
        g = grp[u]
        labels, inv = np.unique(g, return_inverse=True)
        cnt = np.bincount(inv)
        err = np.bincount(inv, np.abs(y - p)) / cnt
        ok = cnt >= min_rows
        out[a] = float(err[ok].max() - err[ok].min()) if ok.sum() >= 2 else None
    return out


def dependence(score, Xref, groups):
    d = {g: dcor(score, Xref[:, cols]) for g, cols in groups.items()}
    d["sum_sq"] = float(sum(v ** 2 for v in d.values()))
    return d


def observed_report(u, i, r, score, attrs, genre_mat, base_summary=None, rank_score=None):
    """rank_score: ordering used for NDCG, Gini and ILD when a re-ranker (MFAIR) changes the
    lists but not the predicted scores; RMSE, MAE and group scores always use `score`."""
    rk = score if rank_score is None else rank_score
    gs = group_summary(u, score, attrs)
    rep = {"RMSE": rmse(r, score), "MAE": mae(r, score), "NDCG@10": ndcg10(u, r, rk),
           "Gini": top10_gini(u, i, rk), "ILD": ild(u, i, rk, genre_mat),
           "group_score": gs["group_score"], "score_gap": gs["score_gap"],
           "per_attribute": {a: {"mean": v["score"], "gap": v["gap"]} for a, v in gs["per_attribute"].items()}}
    rep["group_score_shift"] = group_shift(gs, base_summary) if base_summary is not None else 0.0
    return rep, gs


def heldout_report(u, r, score, Xref, groups, attrs):
    return {"RMSE": rmse(r, score), "MAE": mae(r, score), "dCor": dependence(score, Xref, groups),
            "MAE_gap": mae_gaps(u, r, score, attrs)}
