"""Build the template text set for a frozen sample: C0, C0p and C1-C6 at every depth.

For every text it records the gold claims (what the text asserts), the edit log, the
oracle Statement precision/recall/F1 against the attribution, and whether the rule-based
extractor recovers exactly the gold claims from the text (the edit-correctness check).

Output: texts.jsonl (one record per text) and texts_summary.csv.
Seeds: every random choice is seeded by (pair index, depth, condition), so reruns are identical.
"""
from __future__ import annotations

import json
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

from .claims import score, same_claims
from .corrupt import CORRUPTIONS
from .extract_rules import extract
from .paraphrase import paraphrase
from .template import render

DEPTHS = ["brief", "medium", "detailed"]
CONDITIONS = ["C0", "C0p", "C1", "C2", "C3", "C4", "C5", "C6"]


def _seed(*parts) -> int:
    return zlib.crc32("|".join(map(str, parts)).encode())


def build(run_dir: Path, generator="template"):
    pairs = pd.read_csv(run_dir / "pairs.csv")
    recs = []
    for _, p in pairs.iterrows():
        for depth in DEPTHS:
            base_text, base_claims = render(p, depth)
            for cond in CONDITIONS:
                rng = np.random.default_rng(_seed(p.pair_id, depth, cond))
                if cond == "C0":
                    text, claims, edit = base_text, base_claims, {"op": "C0", "status": "ok"}
                elif cond == "C0p":
                    text, claims = paraphrase(base_text, _seed(p.pair_id, depth, cond)), base_claims
                    edit = {"op": "C0p", "status": "ok", "method": "scripted"}
                else:
                    text, claims, edit = CORRUPTIONS[cond](base_text, base_claims, p, rng)
                ok = edit["status"] == "ok"
                recs.append({
                    "text_id": f"{p.pair_id}-{depth}-{cond}", "pair_id": p.pair_id, "depth": depth,
                    "condition": cond, "generator": generator, "injection": "text", "text": text,
                    "n_words": len(text.split()), "gold_claims": claims, "edit": edit,
                    "extractor_check": bool(ok and same_claims(extract(text, p.title), claims)),
                    "oracle": score(claims, p, depth, "strict") if ok else None,
                    "oracle_lenient": score(claims, p, depth, "lenient") if ok else None,
                })
    with open(run_dir / "texts.jsonl", "w") as f:
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    df = pd.DataFrame([{**{k: r[k] for k in ("text_id", "pair_id", "depth", "condition", "n_words",
                                             "extractor_check")},
                        "status": r["edit"]["status"],
                        **({f"oracle_{k}": v for k, v in r["oracle"].items() if k in ("precision", "recall", "f1")}
                           if r["oracle"] else {}),
                        **({"oracle_f1_lenient": r["oracle_lenient"]["f1"]} if r["oracle_lenient"] else {})} for r in recs])
    df.to_csv(run_dir / "texts_summary.csv", index=False)
    hand_check_sheet(run_dir, recs, pairs)
    import hashlib
    (run_dir / "texts_manifest.json").write_text(json.dumps({
        "generator": generator, "n_texts": len(recs), "conditions": CONDITIONS, "depths": DEPTHS,
        "failed_edits": int((df.status != "ok").sum()),
        "extractor_check_rate": float(df.extractor_check.mean()),
        "sha256": {"texts.jsonl": hashlib.sha256((run_dir / "texts.jsonl").read_bytes()).hexdigest(),
                   "pairs.csv": hashlib.sha256((run_dir / "pairs.csv").read_bytes()).hexdigest()},
    }, indent=2))
    return df


def hand_check_sheet(run_dir: Path, recs, pairs, n=50, seed=7):
    """50 corrupted texts (balanced over C1-C6, medium depth first) next to their faithful
    version and the evidence, with blank columns for a human to confirm each edit."""
    rng = np.random.default_rng(seed)
    base = {(r["pair_id"], r["depth"]): r["text"] for r in recs if r["condition"] == "C0"}
    ev = pairs.set_index("pair_id")
    pool = [r for r in recs if r["condition"] in CONDITIONS[2:]]
    picks = []
    for k, cond in enumerate(CONDITIONS[2:]):
        cand = [r for r in pool if r["condition"] == cond]
        take = n // 6 + (1 if k < n % 6 else 0)
        picks += [cand[i] for i in rng.choice(len(cand), take, replace=False)]
    rows = []
    for r in picks:
        p = ev.loc[r["pair_id"]]
        rows.append({"text_id": r["text_id"], "condition": r["condition"],
                     "intended_edit": json.dumps({k: v for k, v in r["edit"].items() if k != "status"}),
                     "evidence": f"e_PB={p.e_PB:+.3f} e_IB={p.e_IB:+.3f} e_DB={p.e_DB:+.3f} "
                                 f"net={p.net:+.3f} r_hat={p.r_hat:.3f} r_fair={p.r_fair:.3f}",
                     "faithful_text": base[(r["pair_id"], r["depth"])], "corrupted_text": r["text"],
                     "edit_is_exactly_as_intended (y/n)": "", "text_still_fluent (y/n)": "", "notes": ""})
    pd.DataFrame(rows).to_csv(run_dir / "hand_check_50.csv", index=False)


if __name__ == "__main__":
    import sys
    df = build(Path(sys.argv[1]))
    print(df.groupby(["condition"]).agg(n=("text_id", "size"), failed=("status", lambda s: (s != "ok").sum()),
                                         extractor_ok=("extractor_check", "mean")).to_string())
    print(df.pivot_table(index="condition", columns="depth", values="oracle_f1", aggfunc="mean").round(3).to_string())
