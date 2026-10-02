"""Score the frozen ECIR testbed texts with every metric family (ECIR paper, Sections 4-5).

One run per dataset. For each testbed text (faithful C0, paraphrase C0p, corruptions C1-C6):

  Groq calls (5 per text)
    extraction A   gpt-oss-120b, v2 prompt   -> Statement-F1 (strict, lenient) and FASC-style units
    extraction B   a second extractor model  -> Statement-F1 again, and agreement with A
    judge          1-5 faithfulness rating WITHOUT the evidence (G-Eval style)
    judge + ev     1-5 faithfulness rating WITH the evidence
    rubric         FIRE-style check: names a factor, states its effect, links it to the score change
  Computed locally (no calls)
    BAA            keyword coverage of the top-2 factors (base paper, Eq. 23)
    ROUGE-L        against the faithful template text of the same pair and depth
    FASC-style     (factor, direction) units of the text vs the faithful template: Factor-F1,
                   Direction-Acc, and their product
    oracle F1      Statement-F1 of the known claims (what a perfect extractor would give)

Optionally (--llm-texts) extractor B is also run on the saved LLM explanations of the Groq
generation run, so the two extractors can be compared on real LLM text, not only templates.

BERTScore and NLI need local models; they are in testbed_local.py (optional, no API calls).
Detection AUROCs and extractor agreement come from testbed_analyze.py.

Example (Windows, from the model folder)
  set GROQ_API_KEY=gsk_...
  python -m fairexp.explain.testbed_run --testbed ..\\testbed\\out --dataset ml1m ^
      --out results\\testbed --llm-texts results\\ml1m\\groq\\texts_v2.jsonl --check
  (then the same command without --check)

Every request is cached in <out>/<dataset>/cache.jsonl; an interrupted run resumes for free.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path

import numpy as np

from . import groq_run as G
from . import pipeline as P
from .claims import score as statement_score

EXTRACTOR_A = "openai/gpt-oss-120b"
EXTRACTOR_B = "qwen/qwen3.8-27b"
JUDGE = "openai/gpt-oss-120b"
CONDITIONS = ["C0", "C0p", "C1", "C2", "C3", "C4", "C5", "C6"]
FACTOR_NAMES = {"PB": "popularity", "IB": "interaction history", "DB": "demographic balance"}
TOP_K = {"brief": 1, "medium": 2, "detailed": 3}

JUDGE_SCHEMA = {"type": "object", "additionalProperties": False, "required": ["score"],
                "properties": {"score": {"type": "integer", "enum": [1, 2, 3, 4, 5]}}}
RUBRIC_SCHEMA = {"type": "object", "additionalProperties": False,
                 "required": ["names_factor", "states_effect", "links_to_score"],
                 "properties": {k: {"type": "boolean"} for k in ("names_factor", "states_effect", "links_to_score")}}

JUDGE_NOEV_SYSTEM = (
    "You evaluate explanations of how a fairness adjustment changed one recommendation score. The "
    "adjustment is decomposed into factor contributions (PB = popularity, IB = interaction history, "
    "DB = demographic balance) plus a reference term. You see only the explanation.\n"
    "Evaluation steps: (1) read the explanation; (2) check whether its statements are internally "
    "consistent and plausible for such an adjustment; (3) rate how likely it is to be a faithful "
    "account of the model's computation.\n"
    "Scale: 5 = fully consistent and plausible, 4 = minor doubts, 3 = some doubtful statements, "
    "2 = likely wrong in places, 1 = clearly wrong or self-contradictory.\n"
    "Respond in JSON as {\"score\": <1-5>}.")
JUDGE_EV_SYSTEM = (
    "You evaluate the faithfulness of explanations of how a fairness adjustment changed one "
    "recommendation score. You see the evidence (the exact contributions computed by the model) and "
    "the explanation.\n"
    "Evaluation steps: (1) read the evidence; (2) check every factor, direction (increase or "
    "decrease) and number stated in the explanation against it, to 3 decimals; (3) check that the "
    "explanation states the factors it was asked for (the top factors by absolute size, in the "
    "order given by factors_by_absolute_size) and no "
    "factor that is not in the evidence; (4) rate faithfulness.\n"
    "Scale: 5 = every statement matches the evidence and nothing required is missing, 4 = one minor "
    "imprecision, 3 = one clear error or omission, 2 = several errors, 1 = mostly wrong.\n"
    "Respond in JSON as {\"score\": <1-5>}.")
RUBRIC_SYSTEM = (
    "You check whether an explanation of a recommendation-score adjustment meets three criteria. "
    "You see only the explanation.\n"
    "names_factor: it names at least one factor behind the adjustment.\n"
    "states_effect: it says whether that factor raised or lowered the score.\n"
    "links_to_score: it connects the factor's effect to the change in the recommendation score.\n"
    "Respond in JSON as {\"names_factor\": true|false, \"states_effect\": true|false, "
    "\"links_to_score\": true|false}.")


# ------------------------------------------------------------------ local metrics
def _tokens(text):
    return re.findall(r"[a-z]+|\d+(?:\.\d+)?", text.lower())


def rouge_l(text, ref):
    """ROUGE-L F1 over word and number tokens (numbers are whole tokens, so a changed value counts)."""
    a, b = _tokens(text), _tokens(ref)
    if not a or not b:
        return 0.0
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0]
        for j, y in enumerate(b):
            cur.append(prev[j] + 1 if x == y else max(prev[j + 1], cur[j]))
        prev = cur
    lcs = prev[-1]
    if lcs == 0:
        return 0.0
    p, r = lcs / len(a), lcs / len(b)
    return 2 * p * r / (p + r)


def fasc_units(claims):
    """FASC-style units: (factor, direction) pairs; magnitudes and net change are ignored."""
    return {c["factor"]: c["direction"] for c in claims if c["type"] == "factor" and c.get("factor")}


def fasc_scores(text_claims, ref_claims):
    t, r = fasc_units(text_claims), fasc_units(ref_claims)
    common = set(t) & set(r)
    if not t and not r:
        return 1.0, 1.0, 1.0
    p = len(common) / len(t) if t else 0.0
    rc = len(common) / len(r) if r else 0.0
    f1 = 2 * p * rc / (p + rc) if p + rc else 0.0
    acc = float(np.mean([t[f] == r[f] for f in common])) if common else 0.0
    return f1, acc, f1 * acc


def claim_match(got, gold, tol=0.0005 + 1e-9):
    """Claim-level precision / recall / exact match of an extraction against known claims."""
    rest, tp = list(gold), 0
    for c in got:
        hit = next((g for g in rest if g["type"] == c["type"] and g.get("factor") == c.get("factor")
                    and g.get("direction") == c.get("direction")
                    and (g.get("value") is None) == (c.get("value") is None)
                    and (g.get("value") is None or abs(g["value"] - c["value"]) <= tol)), None)
        if hit is not None:
            tp += 1; rest.remove(hit)
    return tp, len(got), len(gold), int(tp == len(got) == len(gold))


# ------------------------------------------------------------------ evidence for the judge
def evidence_json(ev, depth):
    """Evidence for the judge: 4 decimals and the factor order stated, so that factors tied at the
    3 decimals the texts use still have an unambiguous ranking."""
    order = sorted(("PB", "IB", "DB"), key=lambda g: -abs(ev[f"e_{g}"]))
    return json.dumps({
        "item": ev["title"],
        "original_score": round(ev["r_hat"], 4), "adjusted_score": round(ev["r_fair"], 4),
        "net_change": round(ev["r_fair"] - ev["r_hat"], 4),
        "contributions": {f"{g} ({FACTOR_NAMES[g]})": round(ev[f"e_{g}"], 4) for g in ("PB", "IB", "DB")},
        "factors_by_absolute_size": order,
        "reference_term": round(ev["e_0"], 4),
        "explanation_was_asked_for": f"the top {TOP_K[depth]} factor(s) by absolute size and the net change"},
        ensure_ascii=False)


def rank_tie(ev, depth):
    """True if the factors the depth requires cannot be ranked at the 3 decimals the texts show
    (brief: top-1 vs top-2 tie; medium: top-2 vs top-3 tie). Such texts are excluded in the analysis."""
    a = sorted((round(abs(ev[f"e_{g}"]), 3) for g in ("PB", "IB", "DB")), reverse=True)
    return {"brief": a[0] == a[1], "medium": a[1] == a[2], "detailed": False}[depth]


def judge(client, model, system, user):
    try:
        out = client.chat_json(model, system, user, JUDGE_SCHEMA)
        v = int(out.get("score"))
        return v if 1 <= v <= 5 else None
    except (RuntimeError, TypeError, ValueError):
        return None


def rubric(client, model, text):
    try:
        out = client.chat_json(model, RUBRIC_SYSTEM, text, RUBRIC_SCHEMA)
        parts = [bool(out.get(k)) for k in ("names_factor", "states_effect", "links_to_score")]
        return parts + [int(all(parts))]
    except RuntimeError:
        return [None, None, None, None]


# ------------------------------------------------------------------ driver
def load_testbed(root: Path, dataset: str, n_pairs: int, seed=2027):
    import pandas as pd
    pairs = pd.read_csv(root / dataset / "pairs.csv")
    ids = sorted(pairs.pair_id)
    keep = set(np.random.default_rng(seed).permutation(ids)[:n_pairs]) if n_pairs < len(ids) else set(ids)
    evs = {r["pair_id"]: r for r in pairs.to_dict("records")}
    texts = [json.loads(l) for l in open(root / dataset / "texts.jsonl", encoding="utf-8")]
    texts = [t for t in texts if t["pair_id"] in keep]
    return evs, texts


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--testbed", required=True, help="the testbed's out folder (holds <dataset>/texts.jsonl)")
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--out", required=True, help="results folder; <out>/<dataset>/ is created")
    ap.add_argument("--pairs", type=int, default=100, help="pairs per dataset (300 = all; 100 = seeded sample)")
    ap.add_argument("--extractor-a", default=EXTRACTOR_A)
    ap.add_argument("--extractor-b", default=EXTRACTOR_B, help="second extractor, ideally another model family")
    ap.add_argument("--judge", default=JUDGE)
    ap.add_argument("--llm-texts", default=None, help="texts_v2.jsonl of the Groq generation run, for extractor B")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--rpm", type=float, default=200)
    ap.add_argument("--url", default=G.GROQ_URL)
    ap.add_argument("--api-key", default=None)
    ap.add_argument("--check", action="store_true", help="test the key and all three models on one text, then exit")
    a = ap.parse_args(argv)
    G.WORKERS = max(1, a.workers)

    out = Path(a.out) / a.dataset
    out.mkdir(parents=True, exist_ok=True)
    evs, texts = load_testbed(Path(a.testbed), a.dataset, a.pairs)
    client = G.GroqClient(a.api_key, a.url, a.rpm, cache=out / "cache.jsonl")
    sysA = G.EXTRACTOR_PROMPTS["v2"]

    if a.check:
        models = client.list_models()
        if models is not None:
            missing = [m for m in {a.extractor_a, a.extractor_b, a.judge} if m not in models]
            if missing:
                raise SystemExit(f"[check] not available to this key: {missing}\nAvailable: {', '.join(models)}")
        t = next(x for x in texts if x["condition"] == "C1" and x["depth"] == "medium")
        ev = evs[t["pair_id"]]
        client.max_consecutive_errors = 3
        for name, fn in [
            (f"extractor A ({a.extractor_a})", lambda: G.extract(client, a.extractor_a, t["text"], raise_errors=True, system=sysA)),
            (f"extractor B ({a.extractor_b})", lambda: G.extract(client, a.extractor_b, t["text"], raise_errors=True, system=sysA)),
            (f"judge without evidence ({a.judge})", lambda: judge(client, a.judge, JUDGE_NOEV_SYSTEM, t["text"])),
            (f"judge with evidence ({a.judge})", lambda: judge(client, a.judge, JUDGE_EV_SYSTEM,
                                                               f"Evidence: {evidence_json(ev, 'medium')}\n\nExplanation: {t['text']}")),
            (f"rubric ({a.judge})", lambda: rubric(client, a.judge, t["text"]))]:
            print(f"[check] {name}: {fn()}", flush=True)
        print(f"[check] known claims of this text: {t['gold_claims']}")
        print("[check] OK" if not client.failures else f"[check] {client.failures} call(s) failed")
        return

    c0 = {(t["pair_id"], t["depth"]): t for t in texts if t["condition"] == "C0"}

    def score_one(t):
        ev = evs[t["pair_id"]]
        pair = P.order_factors(ev)
        text, depth = t["text"], t["depth"]
        ref = c0[(t["pair_id"], depth)]
        ca, sa = G.extract(client, a.extractor_a, text, system=sysA)
        cb, sb = G.extract(client, a.extractor_b, text, system=sysA)
        j0 = judge(client, a.judge, JUDGE_NOEV_SYSTEM, text)
        j1 = judge(client, a.judge, JUDGE_EV_SYSTEM, f"Evidence: {evidence_json(ev, depth)}\n\nExplanation: {text}")
        rb = rubric(client, a.judge, text)
        fa = fasc_scores(ca, ref["gold_claims"])
        row = {"dataset": a.dataset, "text_id": t["text_id"], "pair_id": t["pair_id"], "depth": depth,
               "condition": t["condition"], "stratum": ev.get("stratum"), "n_words": len(text.split()),
               "rank_tie_3dp": rank_tie(ev, depth),
               "baa": P.baa(text, ev), "rouge_l": rouge_l(text, ref["text"]),
               "fasc_factor_f1": fa[0], "fasc_direction_acc": fa[1], "fasc": fa[2],
               "rubric_names_factor": rb[0], "rubric_states_effect": rb[1], "rubric_links": rb[2], "rubric_pass": rb[3],
               "judge_no_evidence": j0, "judge_with_evidence": j1,
               "oracle_f1": statement_score(t["gold_claims"], pair, depth)["f1"]}
        for tag, cl, st in (("a", ca, sa), ("b", cb, sb)):
            s1, s2 = statement_score(cl, pair, depth, "strict"), statement_score(cl, pair, depth, "lenient")
            tp, ng, nk, ex = claim_match(cl, t["gold_claims"])
            row.update({f"sf1_{tag}": s1["f1"], f"sf1_lenient_{tag}": s2["f1"], f"ext_{tag}_tp": tp,
                        f"ext_{tag}_n_got": ng, f"ext_{tag}_n_gold": nk, f"ext_{tag}_exact": ex,
                        f"ext_{tag}_status": st, f"claims_{tag}": json.dumps(cl)})
        return row

    print(f"[testbed] {a.dataset}: {len(texts)} texts ({a.pairs} pairs x 3 depths x 8 conditions), "
          f"5 calls each, {G.WORKERS} workers, {a.rpm:g} requests/min", flush=True)
    rows = []
    for depth in ("brief", "medium", "detailed"):
        part = [t for t in texts if t["depth"] == depth]
        rows += G.pmap(score_one, part)
        print(f"[testbed] {depth:8s} done ({len(part)} texts; API calls {client.calls}, cache hits {client.cache_hits})", flush=True)
    cols = list(rows[0])
    with open(out / "scores.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols); w.writeheader(); w.writerows(rows)

    if a.llm_texts:
        recs = [json.loads(l) for l in open(a.llm_texts, encoding="utf-8")]
        got_b = G.pmap(lambda r: G.extract(client, a.extractor_b, r["text"], system=sysA), recs)
        with open(out / "llm_texts_extractor_b.jsonl", "w", encoding="utf-8") as f:
            seen = {}
            for r, (cb, sb) in zip(recs, got_b):
                k = seen[(r["condition"], r["depth"])] = seen.get((r["condition"], r["depth"]), -1) + 1
                f.write(json.dumps({"condition": r["condition"], "depth": r["depth"], "k": k, "title": r["title"],
                                    "claims_a": r["claims"], "claims_b": cb, "status_b": sb}, ensure_ascii=False) + "\n")
        print(f"[testbed] extractor B on {len(recs)} LLM texts done", flush=True)

    meta = {"dataset": a.dataset, "pairs": a.pairs, "texts": len(rows), "extractor_a": a.extractor_a,
            "extractor_b": a.extractor_b, "judge": a.judge, "extractor_prompt": "v2",
            "api": {"calls": client.calls, "cache_hits": client.cache_hits, "failures": client.failures,
                    "succeeded_after_fallback": client.fallbacks, "request_adaptations": client.model_params,
                    "rate_limited_responses": client.rate_limited}}
    (out / "run.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta["api"]), flush=True)
    print(f"[testbed] wrote {out / 'scores.csv'}", flush=True)


if __name__ == "__main__":
    main()
