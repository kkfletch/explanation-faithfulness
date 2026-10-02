"""Explanation module (Sec. 3.3, 4.3, 5.4).

  1. Exact grouped Shapley over PB, IB, DB for the locked correction (Eqs. 20-21).
  2. Prompt + Structured-Outputs schema for the generator Phi(E, e_0, r_hat, r_fair, M_i, theta).
  3. Generators: any client with .generate(system, user, schema) -> dict; TemplateGenerator is the
     deterministic stand-in used here (no LLM access in this workspace).
  4. Extractor: any client with .extract(text) -> claims; RuleExtractor works on template text only.
  5. Measures: BAA (Eq. 23, k = 2), Statement P/R/F1 (Eqs. 24-25), Distinct-2 (Eq. 26),
     mean words, Flesch Reading Ease.
  6. Evidence controls (Table 9): cohort-average, Gaussian noise sigma = 0.2, shuffled evidence;
     every text is scored against the ORIGINAL pair's evidence.
"""
from __future__ import annotations

import itertools
import json
import re
from math import factorial

import numpy as np

from .claims import DEPTH_FACTORS, score as statement_score
from .extract_rules import extract as rule_extract
from .template import render

GROUPS = ["PB", "IB", "DB"]
LABEL = {"PB": "popularity", "IB": "interaction history", "DB": "demographic balance"}
KEYWORDS = {"PB": (r"\bpb\b", "popularity"), "IB": (r"\bib\b", "interaction"), "DB": (r"\bdb\b", "demographic")}
WORDS = {"brief": (12, 35), "medium": (36, 75), "detailed": (76, 150)}


# ------------------------------------------------------------------ 1. attribution
def coalition_values(correction_fn, X, x0, group_cols):
    v = {}
    for bits in itertools.product([0, 1], repeat=3):
        XS = np.repeat(x0[None], len(X), axis=0)
        for on, g in zip(bits, GROUPS):
            if on:
                XS[:, group_cols[g]] = X[:, group_cols[g]]
        v[bits] = correction_fn(XS)
    return v


def grouped_shapley(v, lam):
    out = {}
    for gi, g in enumerate(GROUPS):
        phi = 0.0
        others = [j for j in range(3) if j != gi]
        for size in range(3):
            w = factorial(size) * factorial(3 - size - 1) / factorial(3)
            for S in itertools.combinations(others, size):
                without = tuple(1 if j in S else 0 for j in range(3))
                with_g = tuple(1 if (j in S or j == gi) else 0 for j in range(3))
                phi = phi + w * (v[with_g] - v[without])
        out[f"e_{g}"] = -lam * phi
    out["e_0"] = -lam * v[(0, 0, 0)]
    return out


# ------------------------------------------------------------------ 2. prompt and schema
SYSTEM = (
    "You explain how a fairness adjustment changed one recommendation score. Use only the numbers "
    "provided. Positive contributions increased the score and negative contributions decreased it. "
    "Refer to factors as PB (popularity), IB (interaction history) and DB (demographic balance). "
    "Do not invent factors, values or reasons, and do not describe the user.")
DEPTH_RULES = {
    "brief": "Write 12-35 words. State the single largest bias contribution by absolute magnitude and the total score change.",
    "medium": "Write 36-75 words. State the two largest bias contributions by absolute magnitude, their directions, and the total score change with the original and adjusted scores.",
    "detailed": "Write 76-150 words. Report all three bias contributions with their directions and magnitudes, the reference contribution, the total score change with the original and adjusted scores, and the item's genres.",
}
SCHEMA = {"type": "object", "properties": {"explanation": {"type": "string"}},
          "required": ["explanation"], "additionalProperties": False}
EXTRACT_SCHEMA = {
    "type": "object", "additionalProperties": False, "required": ["claims"],
    "properties": {"claims": {"type": "array", "items": {
        "type": "object", "additionalProperties": False,
        "required": ["type", "factor", "direction", "value"],
        "properties": {"type": {"enum": ["factor", "net", "score_from", "score_to", "reference"]},
                       "factor": {"type": ["string", "null"]},
                       "direction": {"type": ["integer", "null"], "enum": [1, -1, None]},
                       "value": {"type": ["number", "null"]}}}}}}
EXTRACT_SYSTEM = (
    "Extract every atomic factual claim from the explanation. You see only the text. For each claim "
    "return type (factor, net, score_from, score_to, reference), the factor code or name for factor "
    "claims, direction +1 for increase and -1 for decrease, and the numeric value if stated (absolute "
    "value for factor and net claims, signed for reference). Ignore statements about how components "
    "sum or compare in size.")


def build_prompt(ev: dict, depth: str) -> str:
    """User message. Carries no raw user identifier and no demographic value (Sec. 3.3.2)."""
    return json.dumps({
        "item": {"title": ev["title"], "genres": str(ev.get("genres", "")).replace("|", ", ")},
        "original_score": round(ev["r_hat"], 6), "adjusted_score": round(ev["r_fair"], 6),
        "contributions": {g: round(ev[f"e_{g}"], 6) for g in GROUPS},
        "reference_contribution": round(ev["e_0"], 6),
        "depth": depth, "instructions": DEPTH_RULES[depth]}, ensure_ascii=False)


# ------------------------------------------------------------------ 3-4. clients
class TemplateGenerator:
    """Deterministic stand-in for the LLM: renders exactly the evidence it is given."""
    name = "template"

    def generate(self, ev: dict, depth: str) -> str:
        return render(order_factors(ev), depth)[0]


class LLMGenerator:  # pragma: no cover - needs network access and an API key
    """Responses API with Structured Outputs, as in the paper. Plug in any client object that
    exposes responses.create(model=..., input=[...], text={"format": {...}})."""
    def __init__(self, client, model):
        self.client, self.model, self.name = client, model, model

    def generate(self, ev: dict, depth: str) -> str:
        resp = self.client.responses.create(
            model=self.model,
            input=[{"role": "system", "content": SYSTEM}, {"role": "user", "content": build_prompt(ev, depth)}],
            text={"format": {"type": "json_schema", "name": "explanation", "schema": SCHEMA, "strict": True}})
        return json.loads(resp.output_text)["explanation"]


class RuleExtractor:
    name = "rules"

    def extract(self, text, title=None):
        return rule_extract(text, title)


class LLMExtractor:  # pragma: no cover
    def __init__(self, client, model):
        self.client, self.model, self.name = client, model, model

    def extract(self, text, title=None):
        resp = self.client.responses.create(
            model=self.model, input=[{"role": "system", "content": EXTRACT_SYSTEM}, {"role": "user", "content": text}],
            text={"format": {"type": "json_schema", "name": "claims", "schema": EXTRACT_SCHEMA, "strict": True}})
        return [{k: v for k, v in c.items() if v is not None} for c in json.loads(resp.output_text)["claims"]]


def order_factors(ev: dict) -> dict:
    ev = dict(ev)
    order = sorted(GROUPS, key=lambda g: -abs(ev[f"e_{g}"]))
    ev["top1"], ev["top2"], ev["top3"] = order
    ev["net"] = ev["r_fair"] - ev["r_hat"]
    return ev


# ------------------------------------------------------------------ 5. measures
def baa(text: str, ev: dict, k=2):
    top = sorted(GROUPS, key=lambda g: -abs(ev[f"e_{g}"]))[:k]
    if any(abs(ev[f"e_{g}"]) == 0 for g in top):
        return None                                   # zero-contribution targets are undefined
    low = text.lower()
    return float(np.mean([bool(re.search(KEYWORDS[g][0], low)) or KEYWORDS[g][1] in low for g in top]))


def distinct2(texts):
    uni, tot = set(), 0
    for t in texts:
        w = t.lower().split()
        bg = list(zip(w, w[1:]))
        uni.update(bg); tot += len(bg)
    return len(uni) / tot if tot else 0.0


def _syllables(word: str) -> int:
    w = re.sub(r"[^a-z]", "", word.lower())
    if not w:
        return 1 if re.search(r"\d", word) else 0
    groups = re.findall(r"[aeiouy]+", w)
    n = len(groups) - (1 if w.endswith("e") and not w.endswith(("le", "ee")) and len(groups) > 1 else 0)
    return max(1, n)


def flesch(text: str) -> float:
    words = text.split()
    sentences = max(1, len(re.findall(r"[.!?](?=\s|$)", text)))
    syl = sum(_syllables(w) for w in words)
    return 206.835 - 1.015 * len(words) / sentences - 84.6 * syl / max(1, len(words))


# ------------------------------------------------------------------ 6. evidence controls
def corrupt_evidence(evs: list[dict], kind: str, seed=42):
    """Contributions (e_PB, e_IB, e_DB, e_0) are replaced; r_hat and item metadata are kept and
    r_fair is recomputed as r_hat + e_0 + sum_g e_g so the supplied evidence stays internally
    consistent. The paper does not say whether scores were also altered; this is our reading."""
    keys = [f"e_{g}" for g in GROUPS] + ["e_0"]
    E = np.array([[ev[k] for k in keys] for ev in evs])
    if kind == "cohort":
        E = np.repeat(E.mean(0, keepdims=True), len(E), 0)
    elif kind == "noise":
        E = E + np.random.default_rng(seed).normal(0, 0.2, E.shape)
    elif kind == "shuffle":
        E = E[np.random.default_rng(seed).permutation(len(E))]
    out = []
    for ev, row in zip(evs, E):
        new = dict(ev); new.update(dict(zip(keys, row)))
        new["r_fair"] = new["r_hat"] + row.sum()
        out.append(new)
    return out


def evaluate(evs, texts, depth, extractor, reference_evs=None, coverage="strict"):
    ref = reference_evs or evs
    rows = []
    for ev, text in zip(ref, texts):
        pair = order_factors(ev)
        claims = extractor.extract(text, ev["title"])
        sc = statement_score(claims, pair, depth, coverage)
        rows.append({"baa": baa(text, ev), **sc, "words": len(text.split()), "flesch": flesch(text)})
    ok = [r["baa"] for r in rows if r["baa"] is not None]
    return {"BAA": float(np.mean(ok)), "Distinct-2": distinct2(texts),
            "Mean words": float(np.mean([r["words"] for r in rows])),
            "Flesch": float(np.mean([r["flesch"] for r in rows])),
            "Precision": float(np.mean([r["precision"] for r in rows])),
            "Recall": float(np.mean([r["recall"] for r in rows])),
            "Statement-F1": float(np.mean([r["f1"] for r in rows])), "n": len(rows)}
