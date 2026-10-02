"""Meta-evaluation of the metric families on the ECIR testbed (reads testbed_run.py output).

  python -m fairexp.explain.testbed_analyze --results results\\testbed --testbed ..\\testbed\\out

Writes to <results>/analysis/:
  detection.csv / .md   detection AUROC per metric x corruption: how well the metric separates
                        faithful texts (C0 and its paraphrase C0p) from each corruption C1-C6;
                        0.5 = blind, 1.0 = perfect. Pooled over datasets with 95% bootstrap CIs
                        (resampling pairs), plus a point estimate per dataset.
  false_alarm           AUROC of C0 vs C0p: a faithfulness metric should score a faithful
                        paraphrase like the original (0.5); higher = it penalises rewording.
  means.csv             mean score per metric x condition (for the relative-drop comparison)
  extractors.md         each extractor against the known claims (precision, recall, exact claim
                        set, by condition), its faithful/unfaithful verdict against the oracle, and
                        agreement between the two extractors (Cohen's kappa), on testbed texts and,
                        if present, on the LLM texts
  detection_heatmap.png pooled AUROC matrix
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

METRICS = [  # (column, label); higher = judged more faithful for every one of them
    ("oracle_f1", "Statement-F1, known claims (upper bound)"),
    ("sf1_a", "Statement-F1, extractor A"),
    ("sf1_b", "Statement-F1, extractor B"),
    ("sf1_lenient_a", "Statement-F1 lenient, extractor A"),
    ("judge_with_evidence", "LLM judge with evidence"),
    ("judge_no_evidence", "LLM judge without evidence"),
    ("fasc", "FASC-style units (Factor-F1 x Direction-Acc)"),
    ("rubric_pass", "FIRE-style rubric (pass)"),
    ("nli", "NLI entailment (mean over sentences)"),
    ("nli_min", "NLI entailment (least-entailed sentence)"),
    ("nli_nocontra", "NLI 1 - max contradiction"),
    ("bertscore", "BERTScore F1"),
    ("rouge_l", "ROUGE-L"),
    ("baa", "BAA (keyword coverage)"),
]
CORRUPTIONS = ["C1", "C2", "C3", "C4", "C5", "C6"]
CNAME = {"C1": "sign flip", "C2": "magnitude", "C3": "factor swap", "C4": "fabricated factor",
         "C5": "omission", "C6": "net change"}


def weighted_auc(v, is_pos, w):
    """P(score of a faithful text > score of a corrupted one), ties count 1/2, with row weights."""
    u, inv = np.unique(v, return_inverse=True)
    pw = np.bincount(inv, weights=w * is_pos, minlength=len(u))
    nw = np.bincount(inv, weights=w * (~is_pos), minlength=len(u))
    below = np.cumsum(pw) - pw
    wp, wn = pw.sum(), nw.sum()
    if wp == 0 or wn == 0:
        return np.nan
    above = wp - below - pw                        # faithful weight strictly above each value
    return float((nw * (above + 0.5 * pw)).sum() / (wp * wn))


def detection(df, col, cond, n_boot=0, seed=7):
    d = df[df.condition.isin(["C0", "C0p", cond])][["unit", "condition", col]].dropna()
    if d.empty or d[col].nunique() == 0:
        return np.nan, np.nan, np.nan
    v = d[col].to_numpy(float)
    pos = d.condition.isin(["C0", "C0p"]).to_numpy()
    auc = weighted_auc(v, pos, np.ones(len(v)))
    if not n_boot:
        return auc, np.nan, np.nan
    units, uinv = np.unique(d.unit.to_numpy(), return_inverse=True)
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        cnt = np.bincount(rng.integers(0, len(units), len(units)), minlength=len(units))
        boots.append(weighted_auc(v, pos, cnt[uinv].astype(float)))
    lo, hi = np.nanpercentile(boots, [2.5, 97.5])
    return auc, lo, hi


def kappa(a, b):
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    po = (a == b).mean()
    pe = a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean())
    return float((po - pe) / (1 - pe)) if pe < 1 else float("nan")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", required=True, help="the --out folder of testbed_run.py")
    ap.add_argument("--testbed", default=None, help="testbed out folder (needed to score the LLM texts)")
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--keep-rank-ties", action="store_true",
                    help="keep texts whose required factors tie at 3 decimals (excluded by default)")
    a = ap.parse_args(argv)
    root = Path(a.results)
    frames = []
    for f in sorted(root.glob("*/scores.csv")):
        d = pd.read_csv(f)
        local = f.parent / "scores_local.csv"                  # BERTScore / NLI from testbed_local.py
        if local.exists():
            d = d.merge(pd.read_csv(local), on="text_id", how="left")
        frames.append(d)
    if not frames:
        raise SystemExit(f"no */scores.csv under {root}")
    df = pd.concat(frames, ignore_index=True)
    df["unit"] = df.dataset + "/" + df.pair_id
    n_tie = int(df.get("rank_tie_3dp", pd.Series(False, index=df.index)).astype(bool).sum())
    if n_tie and not a.keep_rank_ties:
        df = df[~df.rank_tie_3dp.astype(bool)].copy()
    metrics = [(c, l) for c, l in METRICS if c in df.columns and df[c].notna().any()]
    datasets = sorted(df.dataset.unique())
    out = root / "analysis"; out.mkdir(exist_ok=True)

    rows = []
    for col, lab in metrics:
        for cond in CORRUPTIONS:
            auc, lo, hi = detection(df, col, cond, a.boot)
            r = {"metric": lab, "column": col, "corruption": f"{cond} {CNAME[cond]}", "auroc": auc, "ci_low": lo, "ci_high": hi}
            for ds in datasets:
                r[f"auroc_{ds}"] = detection(df[df.dataset == ds], col, cond)[0]
            rows.append(r)
        # false alarm: C0 (positive) vs C0p (treated as the "corruption")
        d = df[df.condition.isin(["C0", "C0p"])][[col, "condition"]].dropna()
        fa_auc = weighted_auc(d[col].to_numpy(float), (d.condition == "C0").to_numpy(), np.ones(len(d))) if len(d) else np.nan
        rows.append({"metric": lab, "column": col, "corruption": "false alarm: C0 vs C0p", "auroc": fa_auc,
                     "ci_low": np.nan, "ci_high": np.nan})
    det = pd.DataFrame(rows)
    det.to_csv(out / "detection.csv", index=False)

    piv = det[det.corruption.str.match(r"C\d")].pivot(index="metric", columns="corruption", values="auroc")
    piv = piv.reindex([l for _, l in metrics])
    fa = det[det.corruption.str.startswith("false")].set_index("metric").auroc.reindex(piv.index)
    piv["mean C1-C6"] = piv.mean(axis=1)
    piv["false alarm (C0 vs C0p)"] = fa
    ci = det[det.corruption.str.match(r"C\d")].assign(ci=lambda x: x.ci_low.map("{:.2f}".format) + "–" + x.ci_high.map("{:.2f}".format))
    md = ["# Detection AUROC: faithful (C0, C0p) vs each corruption, pooled over " + ", ".join(datasets),
          f"\n{df.pair_id.groupby(df.dataset).nunique().sum()} pairs, {len(df)} texts"
          + (f" ({n_tie} texts whose required factors tie at 3 decimals excluded)" if n_tie and not a.keep_rank_ties else "")
          + ". 0.5 = blind, 1.0 = perfect. "
          "False alarm: AUROC of C0 vs its faithful paraphrase C0p (0.5 = no penalty for rewording).\n",
          "| Metric | " + " | ".join(piv.columns) + " |", "|---" * (len(piv.columns) + 1) + "|"]
    for m, r in piv.iterrows():
        md.append(f"| {m} | " + " | ".join("" if pd.isna(v) else f"{v:.2f}" for v in r) + " |")
    md += ["\n## 95% bootstrap intervals (pooled; resampling pairs)\n", "| Metric | " + " | ".join(CNAME[c] for c in CORRUPTIONS) + " |",
           "|---" * 7 + "|"]
    for m in piv.index:
        sub = ci[ci.metric == m].set_index("corruption").ci
        md.append(f"| {m} | " + " | ".join(sub.get(f"{c} {CNAME[c]}", "") for c in CORRUPTIONS) + " |")
    md += ["\n## Mean AUROC over C1-C6 by dataset\n", "| Metric | " + " | ".join(datasets) + " |", "|---" * (len(datasets) + 1) + "|"]
    for col, lab in metrics:
        sub = det[(det.column == col) & det.corruption.str.match(r"C\d")]
        md.append(f"| {lab} | " + " | ".join(f"{sub[f'auroc_{ds}'].mean():.2f}" for ds in datasets) + " |")
    (out / "detection.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    means = df.groupby("condition")[[c for c, _ in metrics]].mean().T.reindex(columns=["C0", "C0p"] + CORRUPTIONS)
    means.index = [dict(metrics)[c] for c in means.index]
    means.round(4).to_csv(out / "means.csv")

    # ---------------- extractors
    ex = ["# Extractors against known claims (testbed texts)\n"]
    for tag in ("a", "b"):
        if f"ext_{tag}_tp" not in df:
            continue
        tp, ng, nk = df[f"ext_{tag}_tp"].sum(), df[f"ext_{tag}_n_got"].sum(), df[f"ext_{tag}_n_gold"].sum()
        verdict, oracle = df[f"sf1_{tag}"] >= 1 - 1e-9, df.oracle_f1 >= 1 - 1e-9
        ex.append(f"**Extractor {tag.upper()}**: claim precision {tp / max(ng, 1):.4f}, recall {tp / max(nk, 1):.4f}, "
                  f"exact claim set {df[f'ext_{tag}_exact'].mean():.4f}; faithful-verdict accuracy vs oracle "
                  f"{(verdict == oracle).mean():.4f} (kappa {kappa(verdict, oracle):.3f}); "
                  f"unresolved extractions {(df[f'ext_{tag}_status'] != 'ok').sum()}.\n")
        g = df.groupby("condition")
        ex.append("| Condition | " + " | ".join(["C0", "C0p"] + CORRUPTIONS) + " |")
        ex.append("|---" * 9 + "|")
        ex.append("| exact claim set | " + " | ".join(f"{g.get_group(c)[f'ext_{tag}_exact'].mean():.3f}" for c in ["C0", "C0p"] + CORRUPTIONS) + " |")
        ex.append("| verdict = oracle | " + " | ".join(
            f"{((g.get_group(c)[f'sf1_{tag}'] >= 1 - 1e-9) == (g.get_group(c).oracle_f1 >= 1 - 1e-9)).mean():.3f}"
            for c in ["C0", "C0p"] + CORRUPTIONS) + " |\n")
    if "sf1_b" in df:
        va, vb = df.sf1_a >= 1 - 1e-9, df.sf1_b >= 1 - 1e-9
        def as_set(js):
            return sorted(json.dumps(c, sort_keys=True) for c in json.loads(js))
        same = (df.claims_a.map(as_set) == df.claims_b.map(as_set)).mean() if "claims_a" in df else float("nan")
        ex.append(f"**A vs B on testbed texts**: faithful-verdict agreement {(va == vb).mean():.4f}, "
                  f"Cohen's kappa {kappa(va, vb):.3f}; identical claim lists {same:.4f}; "
                  f"Statement-F1 correlation {np.corrcoef(df.sf1_a, df.sf1_b)[0, 1]:.3f}.\n")

    llm = sorted(root.glob("*/llm_texts_extractor_b.jsonl"))
    if llm and a.testbed:
        from . import pipeline as P
        from .claims import score as sscore
        agree = []
        for f in llm:
            ds = f.parent.name
            evs = pd.read_csv(Path(a.testbed) / ds / "pairs.csv").to_dict("records")
            for l in open(f, encoding="utf-8"):
                r = json.loads(l)
                pair = P.order_factors(evs[r["k"]])
                fa_, fb_ = sscore(r["claims_a"], pair, r["depth"])["f1"], sscore(r["claims_b"], pair, r["depth"])["f1"]
                agree.append({"dataset": ds, "condition": r["condition"], "depth": r["depth"], "f1_a": fa_, "f1_b": fb_})
        ag = pd.DataFrame(agree)
        va, vb = ag.f1_a >= 1 - 1e-9, ag.f1_b >= 1 - 1e-9
        ex.append(f"**A vs B on {len(ag)} LLM texts** (gpt-oss-20b explanations, all conditions): faithful-verdict "
                  f"agreement {(va == vb).mean():.4f}, Cohen's kappa {kappa(va, vb):.3f}; Statement-F1 correlation "
                  f"{np.corrcoef(ag.f1_a, ag.f1_b)[0, 1]:.3f}; mean F1 A {ag.f1_a.mean():.4f} vs B {ag.f1_b.mean():.4f}.\n")
        t = ag[ag.condition == "true_evidence"].groupby(["dataset", "depth"])[["f1_a", "f1_b"]].mean().round(4)
        ex.append("True-evidence texts, mean Statement-F1 by extractor:\n\n| Dataset | Depth | A | B |\n|---|---|---|---|")
        ex += [f"| {ds} | {dp} | {r.f1_a:.4f} | {r.f1_b:.4f} |" for (ds, dp), r in t.iterrows()]
        ex.append("")
        ag.to_csv(out / "llm_texts_extractor_agreement.csv", index=False)
    (out / "extractors.md").write_text("\n".join(ex) + "\n", encoding="utf-8")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        h = piv[[c for c in piv.columns if c.startswith("C")]]
        fig, ax = plt.subplots(figsize=(8.5, 0.45 * len(h) + 1.4))
        im = ax.imshow(h.to_numpy(float), vmin=0.5, vmax=1.0, cmap="Greys", aspect="auto")
        ax.set_xticks(range(len(h.columns)), [c.split(" ", 1)[1] for c in h.columns], rotation=30, ha="right")
        ax.set_yticks(range(len(h)), h.index)
        for i in range(h.shape[0]):
            for j in range(h.shape[1]):
                v = h.iat[i, j]
                if not pd.isna(v):
                    ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8, color="white" if v > 0.8 else "black")
        fig.colorbar(im, ax=ax, label="Detection AUROC (0.5 = blind)")
        ax.set_title("Which metrics detect which corruptions")
        fig.tight_layout(); fig.savefig(out / "detection_heatmap.png", dpi=200)
    except ImportError:
        print("heatmap skipped: matplotlib is not installed (pip install matplotlib)")
    except Exception as e:  # pragma: no cover
        print("heatmap skipped:", e)
    print((out / "detection.md").read_text(encoding="utf-8"))
    print((out / "extractors.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
