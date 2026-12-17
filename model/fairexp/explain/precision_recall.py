"""Statement-F1's two halves on the testbed: detection AUROC of precision alone and recall alone.

Recomputes precision and recall from the claims stored in each scores.csv (columns claims_a,
claims_b) with the same verifier as testbed_run.py, then reports, for each corruption, how well
each half separates faithful texts (C0, C0p) from corrupted ones. Texts whose required factors
tie at three decimals are excluded, as in testbed_analyze.py. It also checks that the recomputed
Statement-F1 equals the stored one.

    python -m fairexp.explain.precision_recall --results ../results/testbed --testbed ../testbed/out

Writes <results>/analysis/precision_recall.csv and .md.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import pipeline as P
from .claims import score as statement_score
from .testbed_analyze import CNAME, CORRUPTIONS, detection


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", required=True, help="the --out folder of testbed_run.py")
    ap.add_argument("--testbed", required=True, help="testbed/out (for pairs.csv)")
    ap.add_argument("--keep-rank-ties", action="store_true")
    a = ap.parse_args(argv)
    root = Path(a.results)
    rows, mism = [], 0
    for f in sorted(root.glob("*/scores.csv")):
        d = pd.read_csv(f)
        ds = d.dataset.iloc[0]
        pairs = {r["pair_id"]: P.order_factors(r)
                 for r in pd.read_csv(Path(a.testbed) / ds / "pairs.csv").to_dict("records")}
        for r in d.to_dict("records"):
            out = {"dataset": ds, "unit": f"{ds}/{r['pair_id']}", "condition": r["condition"],
                   "rank_tie_3dp": bool(r.get("rank_tie_3dp", False))}
            for tag in ("a", "b"):
                cl = json.loads(r[f"claims_{tag}"]) if isinstance(r[f"claims_{tag}"], str) else []
                s = statement_score(cl, pairs[r["pair_id"]], r["depth"], "strict")
                out[f"precision_{tag}"], out[f"recall_{tag}"] = s["precision"], s["recall"]
                if not np.isnan(r[f"sf1_{tag}"]) and abs(s["f1"] - r[f"sf1_{tag}"]) > 1e-9:
                    mism += 1
            rows.append(out)
    df = pd.DataFrame(rows)
    if not a.keep_rank_ties:
        df = df[~df.rank_tie_3dp]
    res = []
    for col in ("precision_a", "recall_a", "precision_b", "recall_b"):
        for cond in CORRUPTIONS:
            res.append({"measure": col, "corruption": f"{cond} {CNAME[cond]}", "auroc": detection(df, col, cond)[0]})
    res = pd.DataFrame(res)
    out = root / "analysis"
    out.mkdir(exist_ok=True)
    res.to_csv(out / "precision_recall.csv", index=False)
    piv = res.pivot(index="measure", columns="corruption", values="auroc")
    md = ["# Detection AUROC of Statement-F1's precision and recall separately",
          f"\n{len(df)} texts; recomputed Statement-F1 differs from the stored value for {mism} texts.\n",
          "| Measure | " + " | ".join(piv.columns) + " |", "|---" * (len(piv.columns) + 1) + "|"]
    md += [f"| {m} | " + " | ".join(f"{v:.2f}" for v in piv.loc[m]) + " |" for m in piv.index]
    (out / "precision_recall.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
