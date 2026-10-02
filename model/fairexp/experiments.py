"""Experiment driver (Sec. 4-5). Every trained model is checkpointed, so stages resume.

Stages
  base      NCF for seeds 42, 7, 2025; SVD++ for seed 42 (Table 3 uses one training seed)
  sweep     fresh JBF per seed and lambda in 0.1..1.0 on the frozen NCF of that seed; validation
            RMSE, MAE gaps and reference dependence (Fig. 4)
  select    minimise sum of squared reference dCor subject to <= 2% relative validation RMSE
            increase and <= 0.01 increase in every supported demographic MAE gap
  final     locked seed-42 checkpoints at the selected lambda: Tables 3, 4, 5, test RMSE by seed
  ablate    -Interactions, -PB, -IB, -DB, lambda = 0 at the selected lambda, seed 42 (Table 8, Fig. 5)
  lambda    seed-42 observed-history lambda sensitivity (Fig. 6)
  robust    clipped Gaussian noise and bias-vector shuffling on the fixed correction (Table 10)
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import baselines as B
from . import jbf as J
from . import metrics as M
from .models import DEFAULTS, NCF, SVDpp, train
from .prepare import load_prepared

SEEDS = [42, 7, 2025]
LAMBDAS = [round(0.1 * k, 1) for k in range(11)]


class Run:
    def __init__(self, work: Path, out: Path):
        self.work, self.out = work, out
        self.ck = work / "ckpt"; self.ck.mkdir(parents=True, exist_ok=True)
        out.mkdir(parents=True, exist_ok=True)
        z = self.z = load_prepared(work)
        self.u, self.i, self.r = z["u"], z["i"], z["r"]
        self.tr, self.va, self.te = (z["split"] == k for k in (0, 1, 2))
        self.X, self.Xref = z["X"], z["Xref"]
        demos = z["meta"]["demographics"]
        nd = len(demos)
        self.groups = {"PB": [0], "IB": [1], "DB": list(range(2, 2 + nd))}
        users = z["users"].set_index("user").reindex([str(x) for x in z["uids"]])
        self.attrs = {d: users[d].astype(str).values for d in demos}
        self.genres = self._genre_matrix()
        self.logf = open(out / "log.txt", "a")

    def _genre_matrix(self):
        """Sparse item x genre (or tag / category) indicator matrix; None if no genres."""
        import scipy.sparse as sp
        items = self.z["items"].set_index("item").reindex(self.z["iids"])
        g = items["genres"].fillna("").astype(str).str.split("|")
        vocab = {x: k for k, x in enumerate(sorted({x for gs in g for x in gs if x.strip()}))}
        if not vocab:
            return None
        rows, cols = [], []
        for k, gs in enumerate(g):
            for x in set(gs):
                if x in vocab:
                    rows.append(k); cols.append(vocab[x])
        return sp.csr_matrix((np.ones(len(rows), bool), (rows, cols)), shape=(len(items), len(vocab)))

    def log(self, msg):
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True); self.logf.write(line + "\n"); self.logf.flush()

    # ------------------------------------------------------------------ base models
    def base_pred(self, name, seed):
        f = self.ck / f"base_{name}_{seed}.npz"
        cls = NCF if name == "NCF" else SVDpp
        nu, ni = len(self.z["uids"]), len(self.z["iids"])
        mu = self.r[self.tr].mean()
        m = NCF(nu, ni, seed=seed, init_mean=mu) if cls is NCF else \
            SVDpp(nu, ni, self.u[self.tr], self.i[self.tr], seed=seed, init_mean=mu)
        if f.exists():
            saved = np.load(f)
            for k in m.p:
                m.p[k][...] = saved[k]
        else:
            self.log(f"training {name} seed {seed}")
            info = train(m, self.u[self.tr], self.i[self.tr], self.r[self.tr], self.u[self.va], self.i[self.va],
                         self.r[self.va], seed=seed, log=self.log, **DEFAULTS[name])
            np.savez(f, **m.p)
            (self.ck / f"base_{name}_{seed}.json").write_text(json.dumps(info))
        pf = self.ck / f"pred_{name}_{seed}.npy"
        if not pf.exists():
            np.save(pf, m.predict(self.u, self.i))
        return np.load(pf)

    # ------------------------------------------------------------------ corrections
    def correction(self, base, seed, lam, variant="full"):
        """c(x) on every row for a fresh JBF fitted on the frozen base at this lambda."""
        if lam == 0:
            return np.zeros(len(self.r))
        f = self.ck / f"jbf_{base}_{seed}_{lam:.1f}_{variant}.npz"
        cf = f.with_suffix(".c.npy")
        if cf.exists():
            return np.load(cf)
        rhat = self.base_pred(base, seed)
        drop = {"full": [], "no_inter": [], "no_PB": self.groups["PB"], "no_IB": self.groups["IB"],
                "no_DB": self.groups["DB"]}[variant]
        self.log(f"fitting JBF {base} seed {seed} lambda {lam:.1f} variant {variant}")
        tr, va = self.tr, self.va
        m, info = J.fit(self.X[tr], self.r[tr], rhat[tr], self.X[va], self.r[va], rhat[va], lam, self.groups,
                        seed=seed, interactions=(variant != "no_inter"), drop_cols=drop, log=self.log)
        np.savez(f, **m.p, drop_cols=np.array(m.drop_cols, dtype=int))
        f.with_suffix(".json").write_text(json.dumps(info))
        c = J.correction(m, self.X)
        np.save(cf, c)
        return c

    def load_jbf(self, base, seed, lam, variant="full"):
        f = self.ck / f"jbf_{base}_{seed}_{lam:.1f}_{variant}.npz"
        saved = np.load(f)
        m = J.JBF(self.X.shape[1], J.HP["k"], J.HP["h"], seed=seed, interactions=(variant != "no_inter"))
        for k in m.p:
            m.p[k][...] = saved[k]
        m.drop_cols = list(saved["drop_cols"])
        return m

    def adjusted(self, base, seed, lam, variant="full"):
        return self.base_pred(base, seed) - lam * self.correction(base, seed, lam, variant)

    # ------------------------------------------------------------------ baselines
    def fair_attribute(self):
        """Sensitive attribute for FairDDA's bias representation: gender on MovieLens, age band
        on Rent the Runway, the 20 most common locations (+ other) on Douban."""
        users = self.z["users"].set_index("user").reindex([str(x) for x in self.z["uids"]])
        if "gender" in users:
            a = users.gender.astype(str)
        elif "age" in users:
            a = pd.cut(pd.to_numeric(users.age, errors="coerce").fillna(0), [-1, 24, 34, 44, 1000]).astype(str)
        else:
            loc = users.location.astype(str)
            a = loc.where(loc.isin(loc.value_counts().index[:20]), "other")
        return pd.factorize(a)[0]

    def _lightgcn(self, seed):
        nu, ni = len(self.z["uids"]), len(self.z["iids"])
        self.baseline_pred("LightGCN", seed)
        m = B.LightGCN(nu, ni, self.u[self.tr], self.i[self.tr], self.r[self.tr].mean(),
                       B.LGCN_HP["dim"], B.LGCN_HP["layers"], seed)
        saved = np.load(self.ck / f"base_LightGCN_{seed}.npz")
        for k in m.p:
            m.p[k][...] = saved[k]
        return m

    def baseline_pred(self, name, seed=42):
        pf = self.ck / f"pred_{name}_{seed}.npy"
        if pf.exists():
            return np.load(pf)
        nu, ni = len(self.z["uids"]), len(self.z["iids"])
        tr, va = self.tr, self.va
        data = (self.u[tr], self.i[tr], self.r[tr], self.u[va], self.i[va], self.r[va])
        self.log(f"training baseline {name} seed {seed}")
        if name == "LightGCN":
            m, info = B.train_lightgcn(nu, ni, *data, seed=seed, log=self.log)
        elif name.startswith("PBiLoss"):
            w = float(name.split("_w")[1]) if "_w" in name else B.PBI_W
            m, info = B.train_pbiloss(nu, ni, *data, w=w, seed=seed, log=self.log)
        elif name == "FairDDA":
            bb = self._lightgcn(seed)
            Xb, acc = B.train_bias_repr(nu, ni, self.u[tr], self.i[tr], self.fair_attribute(), seed=seed, log=self.log)
            m, info = B.train_fairdda(bb, Xb, *data, seed=seed, log=self.log)
            info["bias_attribute_train_accuracy"] = acc
        else:
            raise ValueError(name)
        np.savez(self.ck / f"base_{name}_{seed}.npz", **m.p)
        (self.ck / f"base_{name}_{seed}.json").write_text(json.dumps(info))
        np.save(pf, m.predict(self.u, self.i))
        return np.load(pf)

    def mfair_rank(self, seed=42):
        f = self.ck / f"rank_MFAIR_{seed}.npy"
        if f.exists():
            return np.load(f)
        ni = len(self.z["iids"])
        grp = B.popularity_groups(ni, self.i[self.tr])
        Fp = np.eye(3)[grp]
        facets = [(Fp, Fp.mean(0))]
        if self.z["meta"]["name"] == "ml1m" and self.genres is not None:     # genre facet on MovieLens only
            G = np.asarray(self.genres.toarray(), float)
            facets.append((G, G.sum(0) / G.sum()))
        self.log(f"MFAIR re-ranking on NCF seed {seed} ({len(facets)} facet(s))")
        rank, n = B.mfair_rerank(self.u, self.i, self.base_pred("NCF", seed), facets)
        self.log(f"MFAIR made {n} swaps")
        np.save(f, rank)
        return rank

    PBI_GRID = (0.0005, 0.005, 0.05, 0.5)

    def stage_pbisweep(self, seed=42):
        """PBiLoss weight: the largest w in the grid whose validation RMSE stays within 2% of the
        LightGCN backbone (the same accuracy budget the base paper's selection rule allows)."""
        va = self.va
        base = M.rmse(self.r[va], self.baseline_pred("LightGCN", seed)[va])
        rows = []
        for w in self.PBI_GRID:
            name = "PBiLoss" if w == B.PBI_W else f"PBiLoss_w{w}"
            rm = M.rmse(self.r[va], self.baseline_pred(name, seed)[va])
            rows.append({"w": w, "name": name, "val_RMSE": rm, "rel": rm / base - 1})
        ok = [x for x in rows if x["rel"] <= 0.02]
        sel = max(ok, key=lambda x: x["w"]) if ok else rows[0]
        res = {"backbone_val_RMSE": base, "grid": rows, "selected": sel}
        (self.out / "pbiloss_selection.json").write_text(json.dumps(res, indent=2))
        self.log(f"PBiLoss selected w = {sel['w']} (val RMSE {sel['val_RMSE']:.4f}, {sel['rel'] * 100:+.2f}%)")
        return sel["name"]

    def pbiloss_name(self):
        f = self.out / "pbiloss_selection.json"
        return json.loads(f.read_text())["selected"]["name"] if f.exists() else "PBiLoss"

    def stage_baselines(self):
        for name in ("LightGCN", "PBiLoss", "FairDDA"):
            self.baseline_pred(name, 42)
        self.mfair_rank(42)

    def stage_table3(self, lam):
        """Multi-model comparison on observed histories and held-out pairs (seed 42)."""
        u, i, r, te = self.u, self.i, self.r, self.te
        rows = {"SVD++": (self.base_pred("SVD++", 42), None), "NCF": (self.base_pred("NCF", 42), None),
                "LightGCN (backbone)": (self.baseline_pred("LightGCN"), None),
                "PBiLoss": (self.baseline_pred(self.pbiloss_name()), None), "FairDDA": (self.baseline_pred("FairDDA"), None),
                "MFAIR": (self.base_pred("NCF", 42), self.mfair_rank(42)),
                "SVD++ + correction": (self.adjusted("SVD++", 42, lam), None), "NCF + correction": (self.adjusted("NCF", 42, lam), None)}
        res = {"lambda": lam, "observed": {}, "heldout": {}}
        for name, (sc, rk) in rows.items():
            rep, _ = M.observed_report(u, i, r, sc, self.attrs, self.genres, rank_score=rk)
            res["observed"][name] = rep
            res["heldout"][name] = M.heldout_report(u[te], r[te], sc[te], self.Xref[te], self.groups, self.attrs)
            self.log(f"table3 {name}: RMSE {rep['RMSE']:.4f} NDCG {rep['NDCG@10']:.4f} Gini {rep['Gini']:.4f} "
                     f"ILD {rep['ILD']:.4f} gap {rep['score_gap']:.4f}")
        (self.out / f"table3_lambda{lam:.1f}.json").write_text(json.dumps(res, indent=2))
        return res

    # ------------------------------------------------------------------ stages
    def stage_base(self):
        for s in SEEDS:
            self.base_pred("NCF", s)
        self.base_pred("SVD++", 42)

    def val_metrics(self, score):
        va = self.va
        return {"RMSE": M.rmse(self.r[va], score[va]),
                "MAE_gap": M.mae_gaps(self.u[va], self.r[va], score[va], self.attrs),
                "dep": M.dependence(score[va], self.Xref[va], self.groups)}

    def stage_sweep(self):
        rows = []
        for s in SEEDS:
            for lam in LAMBDAS:
                vm = self.val_metrics(self.adjusted("NCF", s, lam))
                rows.append({"seed": s, "lambda": lam, **vm})
                self.log(f"sweep seed {s} lambda {lam:.1f}: val RMSE {vm['RMSE']:.4f} dep {vm['dep']['sum_sq']:.4f}")
        (self.out / "sweep.json").write_text(json.dumps(rows, indent=2))
        return rows

    def stage_select(self, rows=None):
        rows = rows or json.loads((self.out / "sweep.json").read_text())

        def feasible(sub):
            base = next(r for r in sub if r["lambda"] == 0)
            out = []
            for r in sub:
                rel = r["RMSE"] / base["RMSE"] - 1
                gap_ok = all(r["MAE_gap"][a] - base["MAE_gap"][a] <= 0.01
                             for a in r["MAE_gap"] if r["MAE_gap"][a] is not None and base["MAE_gap"][a] is not None)
                out.append({"lambda": r["lambda"], "rel_rmse": rel, "gaps_ok": gap_ok,
                            "feasible": rel <= 0.02 and gap_ok, "dep": r["dep"]["sum_sq"]})
            return out

        per_seed = {s: feasible([r for r in rows if r["seed"] == s]) for s in SEEDS}
        mean_rows = []
        for lam in LAMBDAS:
            sub = [r for r in rows if r["lambda"] == lam]
            attrs = sub[0]["MAE_gap"].keys()
            mean_rows.append({"lambda": lam, "RMSE": float(np.mean([r["RMSE"] for r in sub])),
                              "MAE_gap": {a: (None if any(r["MAE_gap"][a] is None for r in sub)
                                              else float(np.mean([r["MAE_gap"][a] for r in sub]))) for a in attrs},
                              "dep": {"sum_sq": float(np.mean([r["dep"]["sum_sq"] for r in sub]))}})
        mean_feas = feasible(mean_rows)
        cand = [r for r in mean_feas if r["feasible"] and r["lambda"] > 0]
        sel = min(cand, key=lambda r: r["dep"])["lambda"] if cand else 0.0
        seed_sel = {s: (min([r for r in v if r["feasible"] and r["lambda"] > 0], key=lambda r: r["dep"])["lambda"]
                        if any(r["feasible"] and r["lambda"] > 0 for r in v) else 0.0) for s, v in per_seed.items()}
        res = {"selected_lambda_seed_mean": sel, "selected_lambda_per_seed": seed_sel,
               "seed_mean_table": mean_feas, "per_seed_tables": per_seed}
        (self.out / "selection.json").write_text(json.dumps(res, indent=2))
        self.log(f"selected lambda (seed-mean rule): {sel}; per seed: {seed_sel}")
        return sel

    def stage_final(self, lam):
        allr = np.ones(len(self.r), bool)
        u, i, r = self.u, self.i, self.r
        res = {"lambda": lam, "observed": {}, "heldout": {}}
        base_sum = {}
        for name, base, lm in (("SVD++", "SVD++", 0.0), ("NCF", "NCF", 0.0),
                               ("SVD++ + correction", "SVD++", lam), ("NCF + correction", "NCF", lam)):
            sc = self.adjusted(base, 42, lm)
            rep, gs = M.observed_report(u[allr], i[allr], r[allr], sc[allr], self.attrs, self.genres,
                                        base_sum.get(base))
            if lm == 0:
                base_sum[base] = gs
            res["observed"][name] = rep
            te = self.te
            res["heldout"][name] = M.heldout_report(u[te], r[te], sc[te], self.Xref[te], self.groups, self.attrs)
            self.log(f"final {name}: observed RMSE {rep['RMSE']:.4f} NDCG {rep['NDCG@10']:.4f} Gini {rep['Gini']:.4f}; "
                     f"test RMSE {res['heldout'][name]['RMSE']:.4f}")
        seeds = {}
        for s in SEEDS:
            b, a = self.adjusted("NCF", s, 0.0), self.adjusted("NCF", s, lam)
            te = self.te
            hb = M.heldout_report(u[te], r[te], b[te], self.Xref[te], self.groups, self.attrs)
            ha = M.heldout_report(u[te], r[te], a[te], self.Xref[te], self.groups, self.attrs)
            seeds[s] = {"base_RMSE": hb["RMSE"], "fair_RMSE": ha["RMSE"], "rel_increase": ha["RMSE"] / hb["RMSE"] - 1,
                        "gap_increase": {k: (None if ha["MAE_gap"][k] is None else ha["MAE_gap"][k] - hb["MAE_gap"][k])
                                         for k in ha["MAE_gap"]}}
        res["test_by_seed"] = seeds
        (self.out / f"final_lambda{lam:.1f}.json").write_text(json.dumps(res, indent=2))
        return res

    def stage_ablate(self, lam):
        u, i, r = self.u, self.i, self.r
        base = self.adjusted("NCF", 42, 0.0)
        _, bsum = M.observed_report(u, i, r, base, self.attrs, self.genres)
        res = {}
        for label, variant, lm in (("full_model", "full", lam), ("-Interactions", "no_inter", lam), ("-PB", "no_PB", lam),
                                   ("-IB", "no_IB", lam), ("-DB", "no_DB", lam), ("lambda=0", "full", 0.0)):
            sc = self.adjusted("NCF", 42, lm, variant)
            rep, _ = M.observed_report(u, i, r, sc, self.attrs, self.genres, bsum)
            te = self.te
            res[label] = {"observed": rep, "heldout": M.heldout_report(u[te], r[te], sc[te], self.Xref[te],
                                                                          self.groups, self.attrs)}
            self.log(f"ablation {label}: RMSE {rep['RMSE']:.4f} NDCG {rep['NDCG@10']:.4f} Gini {rep['Gini']:.4f} "
                     f"shift {rep['group_score_shift']:.4f} ILD {rep['ILD']:.4f}")
        (self.out / f"ablations_lambda{lam:.1f}.json").write_text(json.dumps(res, indent=2))
        return res

    def stage_lambda(self):
        u, i, r = self.u, self.i, self.r
        _, bsum = M.observed_report(u, i, r, self.adjusted("NCF", 42, 0.0), self.attrs, self.genres)
        res = {}
        for lam in LAMBDAS:
            rep, _ = M.observed_report(u, i, r, self.adjusted("NCF", 42, lam), self.attrs, self.genres, bsum)
            res[f"{lam:.1f}"] = rep
        (self.out / "lambda_sensitivity.json").write_text(json.dumps(res, indent=2))
        return res

    def stage_robust(self, lam):
        if lam == 0:
            self.log("robustness skipped: the selected lambda is 0, so there is no correction to perturb")
            return {}
        u, i, r = self.u, self.i, self.r
        rhat = self.base_pred("NCF", 42)
        m = self.load_jbf("NCF", 42, lam)
        rng = np.random.default_rng(42)
        settings = {"full_model": self.X}
        for s in (0.2, 0.5, 1.0):
            settings[f"Gaussian noise (sigma = {s})"] = np.clip(self.X + rng.normal(0, s, self.X.shape), -1, 1)
        settings["Bias-vector shuffling"] = self.X[rng.permutation(len(self.X))]
        res = {}
        for label, Xp in settings.items():
            sc = rhat - lam * J.correction(m, Xp)
            gs = M.group_summary(u, sc, {"gender": self.attrs["gender"]} if "gender" in self.attrs else self.attrs)
            res[label] = {"score_sum_gini": M.score_sum_gini(i, sc, len(self.z["iids"])),
                          "gender_score_gap": gs["score_gap"], "ILD": M.ild(u, i, sc, self.genres)}
            self.log(f"robust {label}: {res[label]}")
        (self.out / f"robustness_lambda{lam:.1f}.json").write_text(json.dumps(res, indent=2))
        return res


def main():
    work, out, stages = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3].split(",")
    run = Run(work, out)
    lam = None
    for st in stages:
        if st == "base":
            run.stage_base()
        elif st == "sweep":
            run.stage_sweep()
        elif st == "select":
            lam = run.stage_select()
        elif st.startswith("final"):
            run.stage_final(lam if lam is not None else float(st.split("@")[1]) if "@" in st else 0.5)
        elif st.startswith(("ablate", "robust")):
            lm = float(st.split("@")[1]) if "@" in st else (lam if lam is not None else 0.5)
            (run.stage_ablate if st.startswith("ablate") else run.stage_robust)(lm)
        elif st == "lambda":
            run.stage_lambda()
        elif st == "baselines":
            run.stage_baselines()
        elif st == "pbisweep":
            run.stage_pbisweep()
        elif st.startswith("table3"):
            run.stage_table3(float(st.split("@")[1]) if "@" in st else (lam if lam is not None else 0.5))


if __name__ == "__main__":
    main()
