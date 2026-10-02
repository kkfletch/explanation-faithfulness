"""The LLM's ranking error at brief depth (paper, Sec. 5, RQ3).

At brief depth the generator is asked for the single largest contribution by absolute magnitude.
For every true-evidence brief text this reads the factor the text names (extractor A's first
factor claim) and compares it with the true largest factor, split by the sign of the largest one.

  python -m fairexp.explain.sign_error --results ../results --testbed ../testbed/out

Prints the counts the paper reports (wrong factor when the largest is positive vs negative; how
often the wrong factor is the most negative one; BAA on correct and wrong texts) and writes
<results>/sign_error.csv with one row per text.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from . import pipeline as P

DATASETS = ["ml1m", "rtr", "douban_book", "douban_music", "douban_movie"]
TRUE = {"true_evidence"}


def rows_for(results: Path, testbed: Path, ds: str, prompt="v2"):
    pairs = pd.read_csv(testbed / ds / "pairs.csv").to_dict("records")
    k = -1
    out = []
    for line in open(results / ds / "groq" / f"texts_{prompt}.jsonl", encoding="utf-8"):
        r = json.loads(line)
        if r["condition"] not in TRUE or r["depth"] != "brief":
            continue
        k += 1
        ev = P.order_factors(pairs[k])
        e = {g: ev[f"e_{g}"] for g in ("PB", "IB", "DB")}
        named = next((c["factor"] for c in r.get("claims", []) if c.get("type") == "factor"), None)
        most_neg = min(e, key=e.get)
        out.append({"dataset": ds, "k": k, "top": ev["top1"], "top_sign": "+" if e[ev["top1"]] > 0 else "-",
                    "named": named, "correct": named == ev["top1"],
                    "named_most_negative": named == most_neg and e[most_neg] < 0,
                    "baa": P.baa(r["text"], ev)})
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", required=True, help="folder holding <dataset>/groq/texts_v2.jsonl")
    ap.add_argument("--testbed", required=True, help="the testbed's out folder (pairs.csv per dataset)")
    ap.add_argument("--prompt", default="v2")
    a = ap.parse_args(argv)
    df = pd.DataFrame([x for ds in DATASETS for x in rows_for(Path(a.results), Path(a.testbed), ds, a.prompt)])
    df.to_csv(Path(a.results) / "sign_error.csv", index=False)
    pos, neg = df[df.top_sign == "+"], df[df.top_sign == "-"]
    wrong = df[~df.correct]
    print(f"brief true-evidence texts: {len(df)}")
    print(f"largest factor positive: wrong factor named in {(~pos.correct).sum()} of {len(pos)} "
          f"({(~pos.correct).mean():.1%})")
    print(f"largest factor negative: wrong factor named in {(~neg.correct).sum()} of {len(neg)} "
          f"({(~neg.correct).mean():.1%})")
    print(f"errors naming the most negative factor: {wrong.named_most_negative.sum()} of {len(wrong)}")
    print(f"BAA on correct texts {df[df.correct].baa.mean():.2f}, on wrong texts {wrong.baa.mean():.2f}")
    print(df.groupby("dataset").apply(lambda d: f"{(~d.correct).sum()} wrong of {len(d)}, "
                                                f"{(d.top_sign == '+').mean():.0%} with a positive largest factor"
                                      ).to_string())


if __name__ == "__main__":
    main()
