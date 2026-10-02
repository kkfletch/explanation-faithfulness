"""Score the human annotation of LLM explanations (verifier validation, ECIR paper Sec. 4).

Two annotators each fill in a copy of annotation_sheet_annotator_<n>.xlsx: for 100 gpt-oss-20b
explanations, every claim the text makes (net change, start/end score, PB/IB/DB direction and
value, reference term, any other factor). They see only the text. This script compares:

  1. the two annotators with each other (Cohen's kappa per direction field, value agreement,
     identical claim sets, and kappa on the faithful/unfaithful verdict their claims imply);
  2. each extractor (A = gpt-oss-120b, B = the second extractor) with the human readings:
     claim precision / recall / exact claim set, and verdict agreement (Cohen's kappa).
  Items where the annotators disagree are written to adjudication.csv; if you fill its
  'adjudicated' column (A, B, or leave blank) and re-run with --adjudication, those items use
  the chosen annotator's reading as the reference.

  python -m fairexp.explain.annotation_score --key annotation_key.csv ^
      --sheets annotation_sheet_annotator_1.xlsx annotation_sheet_annotator_2.xlsx ^
      --results results --testbed ..\\testbed\\out --out results\\annotation
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from . import pipeline as P
from .claims import score as statement_score

TOL = 0.0005 + 1e-9
DIR = {"increase": 1, "decrease": -1}
FIELDS = {  # sheet column header -> (claim type, factor, part)
    "Net change: direction": ("net", None, "dir"), "Net change: value": ("net", None, "val"),
    "Score before": ("score_from", None, "val"), "Score after": ("score_to", None, "val"),
    "PB (popularity): direction": ("factor", "PB", "dir"), "PB: value": ("factor", "PB", "val"),
    "IB (interaction history): direction": ("factor", "IB", "dir"), "IB: value": ("factor", "IB", "val"),
    "DB (demographic balance): direction": ("factor", "DB", "dir"), "DB: value": ("factor", "DB", "val"),
    "Reference term: value (with its sign)": ("reference", None, "val"),
    "Other factor: direction": ("factor", "OTHER", "dir"), "Other factor: value": ("factor", "OTHER", "val"),
}


def num(x):
    if x is None or (isinstance(x, float) and np.isnan(x)) or str(x).strip() == "":
        return None
    s = str(x).strip().replace("−", "-").replace("–", "-").replace(",", "")
    try:
        return float(s)
    except ValueError:
        m = re.search(r"-?\d+(?:\.\d+)?", s)
        return float(m.group()) if m else None


def read_sheet(path):
    df = pd.read_excel(path, sheet_name="Annotate", header=0)
    df = df[pd.to_numeric(df["Item"], errors="coerce").notna()].copy()     # drops the example row
    df["Item"] = df["Item"].astype(int)
    return df.set_index("Item")


def row_claims(r):
    """Claims in the extractor's format; a factor/net with no stated direction is not a claim
    the scorer can use (the extractor's parser drops those too) and is counted separately."""
    claims, undirected = [], 0
    for t, f in (("net", None), ("factor", "PB"), ("factor", "IB"), ("factor", "DB"), ("factor", "OTHER")):
        dcol = next(k for k, v in FIELDS.items() if v == (t, f, "dir"))
        vcol = next(k for k, v in FIELDS.items() if v == (t, f, "val"))
        d = DIR.get(str(r.get(dcol, "") or "").strip().lower())
        v = num(r.get(vcol))
        if d is None:
            undirected += int(v is not None or str(r.get(dcol, "") or "").strip().lower() == "not stated")
            continue
        c = {"type": t, "direction": d, "value": None if v is None else abs(v)}
        if t == "factor":
            c["factor"] = f if f != "OTHER" else (str(r.get("Other factor: name") or "other").strip() or "other")
        claims.append(c)
    for t, col in (("score_from", "Score before"), ("score_to", "Score after"),
                   ("reference", "Reference term: value (with its sign)")):
        v = num(r.get(col))
        if v is not None:
            claims.append({"type": t, "value": v})
    return claims, undirected


def key_of(c):
    return (c["type"], c.get("factor"), c.get("direction"))


def match(got, ref):
    rest, tp = list(ref), 0
    for c in got:
        h = next((g for g in rest if key_of(g) == key_of(c) and (g.get("value") is None) == (c.get("value") is None)
                  and (g.get("value") is None or abs(g["value"] - c["value"]) <= TOL)), None)
        if h is not None:
            tp += 1; rest.remove(h)
    return tp, len(got), len(ref), int(tp == len(got) == len(ref))


def kappa(a, b):
    a, b = list(a), list(b)
    cats = sorted(set(a) | set(b), key=str)
    if len(cats) < 2:
        return float("nan")
    po = np.mean([x == y for x, y in zip(a, b)])
    pe = sum((a.count(c) / len(a)) * (b.count(c) / len(b)) for c in cats)
    return float((po - pe) / (1 - pe)) if pe < 1 else float("nan")


def verdict(claims, pair, depth):
    return statement_score(claims, pair, depth)["f1"] >= 1 - 1e-9


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--key", required=True)
    ap.add_argument("--sheets", nargs=2, required=True)
    ap.add_argument("--results", required=True, help="folder holding <dataset>/groq and testbed/<dataset>")
    ap.add_argument("--testbed", required=True, help="the testbed's out folder (pairs.csv per dataset)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--adjudication", default=None, help="adjudication.csv with the 'adjudicated' column filled")
    a = ap.parse_args(argv)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    key = pd.read_csv(a.key).set_index("item")
    s1, s2 = read_sheet(a.sheets[0]), read_sheet(a.sheets[1])
    res = Path(a.results)

    # extractor claims for the sampled texts, located by (condition, depth, k)
    ext = {}
    for ds in key.dataset.unique():
        seen = {}
        for l in open(res / ds / "groq" / "texts_v2.jsonl", encoding="utf-8"):
            r = json.loads(l)
            k = seen[(r["condition"], r["depth"])] = seen.get((r["condition"], r["depth"]), -1) + 1
            ext[(ds, r["condition"], r["depth"], k, "A")] = (r["text"], r["claims"])
        fb = res / "testbed" / ds / "llm_texts_extractor_b.jsonl"
        if fb.exists():
            for l in open(fb, encoding="utf-8"):
                r = json.loads(l)
                ext[(ds, r["condition"], r["depth"], r["k"], "B")] = (None, r["claims_b"])
    pairs = {ds: pd.read_csv(Path(a.testbed) / ds / "pairs.csv").to_dict("records") for ds in key.dataset.unique()}

    adj = {}
    if a.adjudication:
        ad = pd.read_csv(a.adjudication)
        adj = {int(r.item): str(r.adjudicated).strip().upper() for r in ad.itertuples()
               if str(r.adjudicated).strip().upper() in ("A", "B")}

    rows, fields = [], {k: ([], []) for k in FIELDS if FIELDS[k][2] == "dir"}
    vals = {k: [] for k in FIELDS if FIELDS[k][2] == "val"}
    for item, kr in key.iterrows():
        r1, r2 = s1.loc[item].to_dict(), s2.loc[item].to_dict()
        for col in fields:
            fields[col][0].append(str(r1.get(col) or "").strip().lower() or "blank")
            fields[col][1].append(str(r2.get(col) or "").strip().lower() or "blank")
        for col in vals:
            v1, v2 = num(r1.get(col)), num(r2.get(col))
            if FIELDS[col][0] in ("factor", "net"):          # direction is recorded separately
                v1, v2 = (None if v1 is None else abs(v1)), (None if v2 is None else abs(v2))
            vals[col].append((v1 is None and v2 is None) or (v1 is not None and v2 is not None and abs(v1 - v2) <= TOL))
        c1, u1 = row_claims(r1)
        c2, u2 = row_claims(r2)
        pair = P.order_factors(pairs[kr.dataset][int(kr.k)])
        text, ca = ext.get((kr.dataset, kr.condition, kr.depth, int(kr.k), "A"), (None, None))
        cb = ext.get((kr.dataset, kr.condition, kr.depth, int(kr.k), "B"), (None, None))[1]
        if text is not None and text.strip() != str(kr.text).strip():
            raise SystemExit(f"item {item}: the text in texts_v2.jsonl differs from the annotation key")
        same = match(c1, c2)[3] == 1
        ref = c1 if same else ({"A": c1, "B": c2}.get(adj.get(item)))
        rows.append({"item": item, "dataset": kr.dataset, "condition": kr.condition, "depth": kr.depth,
                     "same_claims": same, "undirected_1": u1, "undirected_2": u2,
                     "unsure_1": str(r1.get("Unsure or conflicting? (y/n)") or "").lower() == "y",
                     "unsure_2": str(r2.get("Unsure or conflicting? (y/n)") or "").lower() == "y",
                     "v1": verdict(c1, pair, kr.depth), "v2": verdict(c2, pair, kr.depth),
                     "c1": c1, "c2": c2, "ref": ref, "ca": ca, "cb": cb, "pair": pair,
                     "notes_1": r1.get("Notes"), "notes_2": r2.get("Notes"), "text": kr.text})
    df = pd.DataFrame(rows)

    lines = ["# Human annotation of LLM explanations: agreement and extractor validation\n",
             f"{len(df)} explanations (gpt-oss-20b), two annotators, blind to condition and evidence.\n",
             "## Annotator 1 vs annotator 2\n", "| Field | Cohen's kappa | Raw agreement |", "|---|---|---|"]
    for col, (x, y) in fields.items():
        k = kappa(x, y)
        lines.append(f"| {col} | {'n/a (no variation)' if np.isnan(k) else f'{k:.3f}'} | "
                     f"{np.mean([p == q for p, q in zip(x, y)]):.3f} |")
    for col, ok in vals.items():
        lines.append(f"| {col} (same number, ±0.0005) | — | {np.mean(ok):.3f} |")
    lines += ["", f"Identical claim sets: {df.same_claims.mean():.3f} ({df.same_claims.sum()} of {len(df)}). "
              f"Faithful/unfaithful verdict implied by each annotator's claims: agreement {(df.v1 == df.v2).mean():.3f}, "
              f"Cohen's kappa {kappa(df.v1, df.v2):.3f}. Items marked unsure: {int(df.unsure_1.sum())} (annotator 1), "
              f"{int(df.unsure_2.sum())} (annotator 2).\n"]

    ref = df[df.ref.notna()]
    lines += [f"## Extractors vs the human reading\n",
              f"Reference = the annotators' shared claim set ({len(ref)} items: {int(df.same_claims.sum())} where they agree"
              f"{'' if not adj else f', {len(ref) - int(df.same_claims.sum())} adjudicated'}).\n",
              "| Extractor | Claim precision | Claim recall | Exact claim set | Verdict agreement | Cohen's kappa |", "|---|---|---|---|---|---|"]
    for tag, col in (("A (gpt-oss-120b)", "ca"), ("B (second extractor)", "cb")):
        sub = ref[ref[col].notna()]
        if sub.empty:
            lines.append(f"| {tag} | not available | | | | |"); continue
        m = np.array([match(c, g) for c, g in zip(sub[col], sub.ref)])
        ve = [verdict(c, p, d) for c, p, d in zip(sub[col], sub.pair, sub.depth)]
        vh = [verdict(g, p, d) for g, p, d in zip(sub.ref, sub.pair, sub.depth)]
        lines.append(f"| {tag} | {m[:, 0].sum() / max(m[:, 1].sum(), 1):.3f} | {m[:, 0].sum() / max(m[:, 2].sum(), 1):.3f} | "
                     f"{m[:, 3].mean():.3f} | {np.mean([x == y for x, y in zip(ve, vh)]):.3f} | {kappa(ve, vh):.3f} |")
    lines.append("\nVerdict = Statement-F1 = 1 (every claim supported by the evidence and every required fact covered).")
    (out / "annotation_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    dis = df[~df.same_claims][["item", "dataset", "condition", "depth", "text", "c1", "c2", "notes_1", "notes_2"]].copy()
    dis["c1"], dis["c2"] = dis.c1.map(json.dumps), dis.c2.map(json.dumps)
    dis["adjudicated"] = ""
    dis.rename(columns={"c1": "claims_annotator_1", "c2": "claims_annotator_2"}).to_csv(out / "adjudication.csv", index=False)
    print((out / "annotation_report.md").read_text(encoding="utf-8"))
    print(f"{len(dis)} items where the annotators differ: {out / 'adjudication.csv'}")


if __name__ == "__main__":
    main()
