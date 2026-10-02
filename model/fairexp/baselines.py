"""Fairness-aware baselines of the base paper's Table 3, reimplemented from their papers and adapted to
rating prediction so that RMSE and MAE are defined (all three were written for top-k ranking).

LightGCN  (He et al. 2020) rating backbone shared by PBiLoss and FairDDA:
          r_hat = mu + b_u + b_i + <e_u, e_i>, e = mean over layers 0..L of A_hat^k E0,
          A_hat the symmetric-normalised user-item graph of training pairs; L = 3, d = 64.
          Trained by MSE + beta * ||batch ego embeddings||^2 (beta = 1e-4), Adam lr 5e-3,
          batch 8192, early stopping on validation RMSE (patience 5, at most 40 epochs).

PBiLoss   (Naghiaei-style popularity-aware regularisation, arXiv 2507.19067), PopNeg-FT variant,
          which the authors report as the best trade-off: popular items are the top 20% by
          training degree; for each batch user we sample an unpopular positive i and a popular
          item j the user has not rated, and add  w * mean[-log sigmoid(r_ui - r_uj)].
          w = 0.005, the middle of the range the authors recommend (0.0005-0.05).

FairDDA   (arXiv 2508.19547) dual data augmentation on LightGCN:
          X^p  performance representations = the trained LightGCN backbone (frozen);
          X^b  biased user representations: LightGCN trained to predict the sensitive attribute
               with a one-layer classifier and cross-entropy (frozen);
          X^d  debiased representations, initialised from X^p and trained with
               L = L_main + lambda_r L_recon + lambda_c L_cl + lambda_d HSIC(X^a_U, X^b_U),
               lambda_r = 1, lambda_c = 0.1, lambda_d = 30 (the paper's selected values);
          edge pruning: p_uv = clip(exp(Dr^d_u(v) - Dr^p_u(v)), 0, 1) with Dr the score minus the
               user's mean score over rated items; edges are resampled once per epoch
               (hard Bernoulli; the paper's Gumbel relaxation is replaced by resampling);
          feature masking: X^a_U,(0) = X^d_U,(0) + X^d_U,(0) * exp(-sigmoid(MLP(x^d_u * x^b_u)));
          L_main and L_recon are rating MSE on X^d over the full graph and X^a over the pruned
          graph (BPR in the original); L_cl is the paper's contrastive form (Eq. 20) on batch
          users and items; HSIC uses an RBF kernel with the median-distance bandwidth.
          Predictions come from X^d on the full graph.

MFAIR     (Vaez Barenji and Farzi 2023) post-processing re-ranker. The full text was not
          reachable here, so it follows the base paper's description: swap items between each
          user's top-10 and the tail of the candidate list to move the list's facet distributions
          toward catalogue shares. Facets: item popularity (head 20% / mid 40% / tail 40% of
          items by training degree) on every dataset, plus genre on MovieLens. Greedy: at most 3
          swaps per list, each the (list item, tail item within ranks 11-30) pair that most
          reduces the summed total-variation distance; stop when no swap helps. Scores, and so
          RMSE, MAE and group scores, are unchanged; only the ranking changes.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from . import ad
from .optim import Adam

LGCN_HP = dict(dim=64, layers=3, lr=5e-3, bs=8192, max_epochs=40, patience=5, beta=1e-4)  # lr raised from the papers' 1e-3 for large rating batches
PBI_W = 0.005
FAIRDDA_HP = dict(lambda_r=1.0, lambda_c=0.1, lambda_d=30.0, cl_batch=512, hsic_batch=512)


# ------------------------------------------------------------------ graph
def norm_adj(nu, ni, u, i, keep=None):
    if keep is not None:
        u, i = u[keep], i[keep]
    R = sp.csr_matrix((np.ones(len(u)), (u, i)), shape=(nu, ni))
    R.data[:] = 1.0
    A = sp.bmat([[None, R], [R.T, None]], format="csr")
    d = np.asarray(A.sum(1)).ravel()
    dinv = np.where(d > 0, 1 / np.sqrt(np.maximum(d, 1e-12)), 0.0)
    return (sp.diags(dinv) @ A @ sp.diags(dinv)).tocsr()


def propagate(E0, A, layers):
    out, cur = E0, E0
    for _ in range(layers):
        cur = ad.spmm(A, cur)
        out = out + cur
    return out * (1.0 / (layers + 1))


class LightGCN:
    name = "LightGCN"

    def __init__(self, nu, ni, tu, ti, mu, dim=64, layers=3, seed=42):
        g = np.random.default_rng(seed)
        self.nu, self.ni, self.layers = nu, ni, layers
        self.A = norm_adj(nu, ni, tu, ti)
        self.p = {"E0": g.normal(0, 0.1, (nu + ni, dim)), "bu": np.zeros(nu), "bi": np.zeros(ni)}
        self.mu = mu

    def embed(self, p, A=None):
        return propagate(p["E0"], self.A if A is None else A, self.layers)

    def score(self, E, p, u, i):
        return self.mu + p["bu"][u] + p["bi"][i] + (E[u] * E[self.nu + i]).sum(axis=1)

    def predict(self, u, i, bs=200000):
        E = propagate(ad.const(self.p["E0"]), self.A, self.layers).v
        out = []
        for s in range(0, len(u), bs):
            uu, ii = u[s:s + bs], i[s:s + bs]
            out.append(self.mu + self.p["bu"][uu] + self.p["bi"][ii] + (E[uu] * E[self.nu + ii]).sum(1))
        return np.concatenate(out)


def _rmse(m, uv, iv, rv):
    return float(np.sqrt(np.mean((m.predict(uv, iv) - rv) ** 2)))


def fit(model, batch_loss, u, i, r, uv, iv, rv, hp=LGCN_HP, seed=42, log=print, extra=None, on_epoch=None):
    """Generic minibatch Adam over model.p (and optional extra params), early stopping on val RMSE."""
    params = dict(model.p, **(extra or {}))
    opt, rng = Adam(params, lr=hp["lr"]), np.random.default_rng(seed)
    best, best_p, bad, hist = np.inf, None, 0, []
    for ep in range(hp["max_epochs"]):
        if on_epoch:
            on_epoch(ep)
        order = rng.permutation(len(u))
        for s in range(0, len(u), hp["bs"]):
            b = order[s:s + hp["bs"]]
            P = {k: ad.param(v) for k, v in params.items()}
            loss = batch_loss(P, u[b], i[b], r[b], rng)
            loss.backward()
            opt.step({k: (P[k].g if P[k].g is not None else np.zeros_like(v)) for k, v in params.items()})
        rm = _rmse(model, uv, iv, rv)
        hist.append(rm)
        log(f"  {model.name} epoch {ep + 1}: val RMSE {rm:.4f}")
        if rm < best - 1e-5:
            best, best_p, bad = rm, {k: v.copy() for k, v in params.items()}, 0
        else:
            bad += 1
            if bad >= hp["patience"]:
                break
    for k in params:
        params[k][...] = best_p[k]
    return {"best_val_rmse": best, "epochs_run": len(hist), "history": hist}


def mse_loss(model, P, u, i, r, beta, A=None):
    E = model.embed(P, A)
    pred = model.score(E, P, u, i)
    reg = ((P["E0"][u] ** 2).sum() + (P["E0"][model.nu + i] ** 2).sum()) * (beta / len(u))
    return ((pred - r) ** 2).mean() + reg, E


def train_lightgcn(nu, ni, u, i, r, uv, iv, rv, seed=42, hp=LGCN_HP, log=print):
    m = LightGCN(nu, ni, u, i, r.mean(), hp["dim"], hp["layers"], seed)
    info = fit(m, lambda P, bu, bi, br, rng: mse_loss(m, P, bu, bi, br, hp["beta"])[0], u, i, r, uv, iv, rv, hp, seed, log)
    return m, info


# ------------------------------------------------------------------ PBiLoss (PopNeg-FT)
class PopSampler:
    def __init__(self, nu, ni, u, i, head_share=0.2, seed=42):
        deg = np.bincount(i, minlength=ni)
        k = max(1, int(round(head_share * ni)))
        self.popular = np.argsort(-deg, kind="stable")[:k]
        self.is_pop = np.zeros(ni, bool); self.is_pop[self.popular] = True
        R = sp.csr_matrix((np.ones(len(u)), (u, i)), shape=(nu, ni)); R.data[:] = 1
        self.R = R
        self.unpop_pos = [R.indices[R.indptr[a]:R.indptr[a + 1]][~self.is_pop[R.indices[R.indptr[a]:R.indptr[a + 1]]]]
                          for a in range(nu)]

    def sample(self, users, rng):
        us, pos, neg = [], [], []
        for a in np.unique(users):
            cand = self.unpop_pos[a]
            if len(cand) == 0:
                continue
            for _ in range(20):                               # popular item the user has not rated
                j = self.popular[rng.integers(len(self.popular))]
                if self.R[a, j] == 0:
                    us.append(a); pos.append(cand[rng.integers(len(cand))]); neg.append(j)
                    break
        return np.array(us, int), np.array(pos, int), np.array(neg, int)


def train_pbiloss(nu, ni, u, i, r, uv, iv, rv, w=PBI_W, seed=42, hp=LGCN_HP, log=print):
    m = LightGCN(nu, ni, u, i, r.mean(), hp["dim"], hp["layers"], seed)
    m.name = "PBiLoss"
    smp = PopSampler(nu, ni, u, i, seed=seed)

    def loss(P, bu, bi, br, rng):
        base, E = mse_loss(m, P, bu, bi, br, hp["beta"])
        su, si, sj = smp.sample(bu, rng)
        if len(su) == 0:
            return base
        diff = m.score(E, P, su, si) - m.score(E, P, su, sj)
        return base + (-ad.logsigmoid(diff)).mean() * w
    info = fit(m, loss, u, i, r, uv, iv, rv, hp, seed, log)
    info["w"] = w
    return m, info


# ------------------------------------------------------------------ FairDDA
def rbf_hsic(X, Y, bandwidth=None):
    """HSIC(X, Y) = tr(K H L H) / (m - 1)^2 with RBF kernels; bandwidth 2 sigma^2 = median squared
    distance (treated as a constant, as is usual), or a fixed value if given."""
    m = X.v.shape[0]
    H = ad.const(np.eye(m) - 1.0 / m)

    def kern(Z):
        sq = (Z * Z).sum(axis=1, keepdims=True)
        D = sq + sq.T - (Z @ Z.T) * 2.0
        med = bandwidth if bandwidth is not None else np.median(D.v[np.triu_indices(m, 1)])
        return ad.exp(D * (-1.0 / (2 * max(med, 1e-8))))
    K, L = kern(X), kern(Y)
    return ((K @ H) * (H @ L).T).sum() * (1.0 / (m - 1) ** 2)


def contrastive(Xd, Xa):
    """FairDDA Eq. 20: -log exp(s(d_u, a_u)) / ((1/M) sum_u' [exp(s(d_u, a_u')) + exp(s(d_u', d_u))])."""
    d, a = ad.normalize_rows(Xd), ad.normalize_rows(Xa)
    Sda, Sdd = d @ a.T, d @ d.T
    M = Xd.v.shape[0]
    pos = (d * a).sum(axis=1)
    denom = ad.log((ad.exp(Sda) + ad.exp(Sdd)).sum(axis=1) * (1.0 / M))
    return (denom - pos).mean()


def train_bias_repr(nu, ni, u, i, attr_codes, seed=42, dim=64, layers=3, epochs=100, lr=0.01, log=print):
    """X^b: LightGCN user representations trained to predict the sensitive attribute."""
    g = np.random.default_rng(seed)
    A = norm_adj(nu, ni, u, i)
    k = int(attr_codes.max()) + 1
    params = {"E0": g.normal(0, 0.1, (nu + ni, dim)), "W": g.normal(0, 0.1, (dim, k)), "b": np.zeros(k)}
    opt = Adam(params, lr=lr)
    for ep in range(epochs):
        P = {n: ad.param(v) for n, v in params.items()}
        E = propagate(P["E0"], A, layers)
        loss = ad.cross_entropy(E[np.arange(nu)] @ P["W"] + P["b"], attr_codes)
        loss.backward(); opt.step({n: P[n].g for n in params})
    E = propagate(ad.const(params["E0"]), A, layers).v
    acc = float(((E[:nu] @ params["W"] + params["b"]).argmax(1) == attr_codes).mean())
    log(f"  FairDDA bias representation: train attribute accuracy {acc:.3f} (majority {np.bincount(attr_codes).max() / nu:.3f})")
    return E[:nu], acc


def train_fairdda(backbone: LightGCN, Xb_users, u, i, r, uv, iv, rv, seed=42, hp=LGCN_HP, fhp=FAIRDDA_HP, log=print):
    nu, ni = backbone.nu, backbone.ni
    m = LightGCN(nu, ni, u, i, backbone.mu, hp["dim"], hp["layers"], seed)
    m.name = "FairDDA"
    for k in m.p:
        m.p[k][...] = backbone.p[k]                                    # X^d starts from X^p
    Ep = propagate(ad.const(backbone.p["E0"]), backbone.A, hp["layers"]).v   # frozen X^p
    g = np.random.default_rng(seed)
    dim = hp["dim"]
    mask = {"W1": g.normal(0, np.sqrt(2 / dim), (dim, dim)), "c1": np.zeros(dim),
            "W2": g.normal(0, np.sqrt(1 / dim), (dim, dim)), "c2": np.zeros(dim)}
    uniq_u, uniq_i = np.unique(u), np.unique(i)
    state = {"A_aug": backbone.A, "kept": 1.0}
    Xb = ad.const(Xb_users)
    SEL_U = sp.vstack([sp.identity(nu), sp.csr_matrix((ni, nu))]).tocsr()
    SEL_I = sp.vstack([sp.csr_matrix((nu, ni)), sp.identity(ni)]).tocsr()

    def rel(scores):                                   # score minus the user's mean over rated items
        mean_u = np.bincount(u, scores, nu) / np.maximum(1, np.bincount(u, minlength=nu))
        return scores - mean_u[u]

    def resample(ep):
        Ed = propagate(ad.const(m.p["E0"]), m.A, hp["layers"]).v
        sig = lambda x: 1 / (1 + np.exp(-x))
        yp = sig((Ep[u] * Ep[nu + i]).sum(1)); yd = sig((Ed[u] * Ed[nu + i]).sum(1))
        p = np.clip(np.exp(rel(yd) - rel(yp)), 0, 1)
        keep = np.random.default_rng(seed + ep).random(len(u)) < p
        state["A_aug"], state["kept"] = norm_adj(nu, ni, u, i, keep), float(keep.mean())

    def loss(P, bu, bi, br, rng):
        main, Ed = mse_loss(m, P, bu, bi, br, hp["beta"])
        Ed0U = P["E0"][np.arange(nu)]
        F = ad.exp(-ad.sigmoid(ad.relu((Ed[np.arange(nu)] * Xb) @ P["W1"] + P["c1"]) @ P["W2"] + P["c2"]))
        Xa0U = Ed0U + Ed0U * F                                   # feature masking (Eq. 13)
        # stack augmented users over unchanged items as one node matrix
        Xa0 = ad.spmm(SEL_U, Xa0U) + ad.spmm(SEL_I, P["E0"][nu + np.arange(ni)])
        Ea = propagate(Xa0, state["A_aug"], hp["layers"])
        recon = ((m.score(Ea, P, bu, bi) - br) ** 2).mean()
        cu = rng.choice(np.unique(bu), min(fhp["cl_batch"], len(np.unique(bu))), replace=False)
        ci = rng.choice(np.unique(bi), min(fhp["cl_batch"], len(np.unique(bi))), replace=False)
        cl = contrastive(Ed[cu], Ea[cu]) + contrastive(Ed[nu + ci], Ea[nu + ci])
        hu = cu[:fhp["hsic_batch"]]
        dl = rbf_hsic(Ea[hu], Xb[hu])
        return main + recon * fhp["lambda_r"] + cl * fhp["lambda_c"] + dl * fhp["lambda_d"]

    info = fit(m, loss, u, i, r, uv, iv, rv, hp, seed, log, extra=mask, on_epoch=resample)
    info["last_kept_edge_share"] = state["kept"]
    return m, info


# ------------------------------------------------------------------ MFAIR
def popularity_groups(ni, train_i, shares=(0.2, 0.4, 0.4)):
    deg = np.bincount(train_i, minlength=ni)
    order = np.argsort(-deg, kind="stable")
    grp = np.zeros(ni, int)
    cuts = np.cumsum(np.round(np.array(shares) * ni).astype(int))
    start = 0
    for g_, c in enumerate(cuts):
        grp[order[start:c]] = g_; start = c
    grp[order[start:]] = len(shares) - 1
    return grp


def mfair_rerank(u, i, score, facets, k=10, tail_depth=20, max_swaps=3):
    """facets: list of (item_feature_matrix (ni x g, rows sum to 1 or 0), target distribution (g,)).
    Returns a ranking score per row: re-ranked top-k lists get the top positions."""
    order = np.lexsort((-score, u))
    uo = u[order]
    starts = np.r_[0, np.flatnonzero(np.diff(uo)) + 1, len(uo)]
    rank_score = np.full(len(u), -np.inf)
    n_swaps = 0

    def dist(items):
        return sum(0.5 * np.abs(F[items].sum(0) / max(1e-12, F[items].sum()) - tgt).sum() for F, tgt in facets)
    for a, b in zip(starts[:-1], starts[1:]):
        rows = order[a:b]
        L, Tl = list(rows[:k]), list(rows[k:k + tail_depth])
        cur = dist(i[L])
        for _ in range(max_swaps if len(L) == k else 0):
            best = (0.0, None, None)
            for pos in range(len(L)):
                for t in Tl:
                    cand = L[:pos] + [t] + L[pos + 1:]
                    gain = cur - dist(i[cand])
                    if gain > best[0] + 1e-12:
                        best = (gain, pos, t)
            if best[1] is None:
                break
            out = L[best[1]]
            L[best[1]] = best[2]; Tl.remove(best[2]); Tl.append(out)
            cur -= best[0]; n_swaps += 1
        L = sorted(L, key=lambda row: -score[row])                     # keep base-score order within the list
        for pos, row in enumerate(L):
            rank_score[row] = 1e6 - pos
        rest = [row for row in rows if rank_score[row] == -np.inf]
        rank_score[rest] = score[rest]
    return rank_score, n_swaps
