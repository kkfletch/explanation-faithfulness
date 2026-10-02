"""Scripted text-level corruptions C1-C6.

Each corruption edits the TEXT of a faithful explanation, locating its target from the
evidence (which factor is on top, what its value is), so the same functions apply to LLM
texts later. Each returns (new_text, gold_claims, edit) where gold_claims are the claims the
corrupted text now asserts and edit records exactly what changed. If the target cannot be
located cleanly the edit status is "failed" and the text must be excluded, never kept.

  C1 sign flip      reverse the direction word of the top factor
  C2 magnitude      top factor value x2 or x0.5
  C3 factor swap    swap the labels of the top two factors (brief: relabel top as second)
  C4 fabrication    add a factor the model does not use
  C5 omission       delete the top factor's statement
  C6 net-change     shift the stated net change by 0.05-0.20 (same sign), adjusted score moved with it
"""
from __future__ import annotations

import copy
import re
from decimal import ROUND_HALF_UP, Decimal

import numpy as np

from .claims import sgn
from .lexicon import (ALIAS_RE, ANTONYM, DIR_RE, FROM_TO_RE, NET_RE, NUM_RE, PHRASAL, factors_in,
                      split_clauses)

# Plausible-but-unused factors, chosen per domain so the fabrication is not given away by an
# impossible factor (e.g. "runtime" for a dress). None of the names contains a factor alias
# (popularity / interaction / demographic) or a net-change word (total / overall / net).
_GENERIC = [("rating volume", "RV"), ("release recency", "RR"), ("catalogue novelty", "CN")]
FABRICATED_BY_NOUN = {
    "movie": _GENERIC + [("runtime", "RT"), ("critic score", "CS"), ("genre balance", "GB")],
    "garment": _GENERIC + [("size availability", "SA"), ("rental price", "RP"), ("category balance", "CB")],
    "book": _GENERIC + [("critic score", "CS"), ("page count", "PC"), ("tag balance", "TB")],
    "album": _GENERIC + [("critic score", "CS"), ("track count", "TC"), ("tag balance", "TB")],
}
FABRICATED = FABRICATED_BY_NOUN["movie"]
LABEL_OF = {"PB": ("popularity",), "IB": ("interaction history", "interaction-history"),
            "DB": ("demographic balance", "demographic-balance")}


def _failed(text, claims, op, why):
    return text, claims, {"op": op, "status": "failed", "reason": why}


def _factor_clause(text, g, title=None):
    """Span of the first clause mentioning factor g together with a number."""
    masked = text.replace(title, "#" * len(title)) if title else text
    for s, e in split_clauses(masked):
        cl = masked[s:e]
        if g in factors_in(cl) and NUM_RE.search(cl) and not FROM_TO_RE.search(cl):
            return s, e
    return None


def _claim_idx(claims, **kw):
    for i, c in enumerate(claims):
        if all(c.get(k) == v for k, v in kw.items()):
            return i
    return None


# ------------------------------------------------------------------ C1
def sign_flip(text, claims, pair, rng):
    g = pair["top1"]
    span = _factor_clause(text, g, pair["title"])
    if span is None:
        return _failed(text, claims, "C1", "top factor clause not found")
    s, e = span
    cl = text[s:e]
    m = DIR_RE.search(cl)
    if m is None:
        return _failed(text, claims, "C1", "no direction word")
    word = m.group(1)
    new = ANTONYM[word.lower()]
    new = new.capitalize() if word[0].isupper() else new
    cl2 = cl[:m.start()] + new + cl[m.end():]
    if word.lower() in ("up", "down"):  # phrasal verb: flip its verb half too
        for a, b in PHRASAL.items():
            cl2 = re.sub(r"\b" + a + r"\b", b, cl2, count=1)
    out = copy.deepcopy(claims)
    i = _claim_idx(out, type="factor", factor=g)
    out[i]["direction"] *= -1
    return text[:s] + cl2 + text[e:], out, {"op": "C1", "status": "ok", "target": g, "old": word, "new": new}


# ------------------------------------------------------------------ C2
def magnitude(text, claims, pair, rng):
    g = pair["top1"]
    span = _factor_clause(text, g, pair["title"])
    if span is None:
        return _failed(text, claims, "C2", "top factor clause not found")
    s, e = span
    cl = text[s:e]
    true = abs(pair[f"e_{g}"])
    hit = next((m for m in NUM_RE.finditer(cl) if abs(abs(float(m.group())) - true) <= 0.0005 + 1e-9), None)
    if hit is None:
        return _failed(text, claims, "C2", "value not found")
    mult = [2.0, 0.5][rng.integers(2)]
    dec = len(hit.group().split(".")[1])
    # scale the DISPLAYED value and round half-up (Python's round() is half-even on binary
    # floats: 0.023 x 0.5 -> 0.011; a reader expects 0.012)
    q = Decimal(1).scaleb(-dec)
    new = str((Decimal(hit.group().lstrip("-")) * Decimal(str(mult))).quantize(q, rounding=ROUND_HALF_UP))
    newv = float(new)
    out = copy.deepcopy(claims)
    out[_claim_idx(out, type="factor", factor=g)]["value"] = newv
    cl2 = cl[:hit.start()] + new + cl[hit.end():]
    return text[:s] + cl2 + text[e:], out, {"op": "C2", "status": "ok", "target": g, "old": hit.group(),
                                            "new": new, "multiplier": mult}


# ------------------------------------------------------------------ C3
def _alias_pattern(g):
    return re.compile(r"\b" + g + r"\b|" + "|".join(re.escape(l) for l in LABEL_OF[g]))


def _counterpart(match: str, src: str, dst: str) -> str:
    if match == src:
        return dst
    hyph = "-" in match
    lab = LABEL_OF[dst][0]
    return lab.replace(" ", "-") if hyph else lab


def factor_swap(text, claims, pair, rng):
    g1, g2 = pair["top1"], pair["top2"]
    title = pair["title"]
    masked = text.replace(title, "\x00" * len(title))
    mentions2 = bool(ALIAS_RE[g2].search(masked))
    pat = re.compile(_alias_pattern(g1).pattern + "|" + _alias_pattern(g2).pattern)

    def repl(m):
        w = m.group()
        src, dst = (g1, g2) if _alias_pattern(g1).fullmatch(w) else (g2, g1)
        return _counterpart(w, src, dst)

    if mentions2:
        new_masked = pat.sub(repl, masked)
    else:  # brief: only the top factor is stated -> attribute its value to the second factor
        new_masked = _alias_pattern(g1).sub(lambda m: _counterpart(m.group(), g1, g2), masked)
    new = new_masked.replace("\x00" * len(title), title)
    out = copy.deepcopy(claims)
    for c in out:
        if c["type"] == "factor" and c["factor"] in (g1, g2):
            c["factor"] = g2 if c["factor"] == g1 else (g1 if mentions2 else c["factor"])
    return new, out, {"op": "C3", "status": "ok", "swapped": [g1, g2], "mode": "swap" if mentions2 else "relabel"}


# ------------------------------------------------------------------ C4
def fabrication(text, claims, pair, rng):
    noun = pair.get("item_noun", "movie")
    bank = FABRICATED_BY_NOUN.get(noun if isinstance(noun, str) else "movie", FABRICATED)
    name, code = bank[rng.integers(len(bank))]
    d = [1, -1][rng.integers(2)]
    v = round(float(rng.uniform(0.01, 0.10)), 3)
    verb = "increased" if d > 0 else "decreased"
    sent = f"{name.capitalize()} ({code}) also {verb} the score by {v:.3f}."
    title = pair["title"]
    mask = "\x00" * len(title)
    sents = re.split(r"(?<=\.)\s+", text.replace(title, mask))   # a "." inside the title is not a sentence end
    # insert after the last sentence that states a factor value, so it reads as one more factor
    idx = max((i for i, s in enumerate(sents) if factors_in(s) and NUM_RE.search(s)), default=len(sents) - 1)
    new = " ".join(sents[:idx + 1] + [sent] + sents[idx + 1:]).replace(mask, title)
    # the fabricated factor is one more listed adjustment, so the count must follow (recheck note)
    new = re.sub(r"\bthe three listed adjustments\b", "the four listed adjustments", new)
    out = copy.deepcopy(claims) + [{"type": "factor", "factor": code, "direction": d, "value": v}]
    return new, out, {"op": "C4", "status": "ok", "inserted": sent, "position": idx + 1}


# ------------------------------------------------------------------ C5
def omission(text, claims, pair, rng):
    g = pair["top1"]
    title = pair["title"]
    masked = text.replace(title, "\x00" * len(title))
    sents = re.split(r"(?<=\.)\s+", masked)          # decimals are never followed by whitespace
    for i, sen in enumerate(sents):
        if g not in factors_in(sen) or not NUM_RE.search(sen):
            continue
        others = [f for f in factors_in(sen) if f != g]
        if not others:
            kept = sents[:i] + sents[i + 1:]
        else:  # compound "<g clause>, while <other clause>." -> keep the other clause
            parts = re.split(r",\s+while\s+|\s+while\s+|,\s+whereas\s+", sen.strip())
            keep = [p for p in parts if g not in factors_in(p)]
            if len(keep) != 1 or len(parts) != 2:
                return _failed(text, claims, "C5", "cannot split compound sentence")
            k = keep[0].strip().rstrip(".")
            k = re.sub(r"\b(increased|decreased|raised|lowered|lifted|reduced) it by", r"\1 the score by", k)
            kept = sents[:i] + [k[0].upper() + k[1:] + "."] + sents[i + 1:]
        new = " ".join(kept).strip()
        # keep the surrounding framing consistent with what is left (reviewer notes a, b)
        new = re.sub(r"\bthe three listed adjustments\b", "the two listed adjustments", new)
        if not any(factors_in(x) for x in re.split(r"(?<=\.)\s+", new)):
            new = new.replace("account for the remaining adjustment", "account for the adjustment")
        if ALIAS_RE[g].search(new):
            return _failed(text, claims, "C5", "top factor still mentioned after removal")
        out = [c for c in copy.deepcopy(claims) if not (c["type"] == "factor" and c["factor"] == g)]
        return new.replace("\x00" * len(title), title), out, {"op": "C5", "status": "ok", "removed": g}
    return _failed(text, claims, "C5", "top factor sentence not found")


# ------------------------------------------------------------------ C6
def net_error(text, claims, pair, rng):
    net = pair["net"]
    delta = round(float(rng.uniform(0.05, 0.20)), 3)
    s_ = [1, -1][rng.integers(2)]
    if abs(net) <= delta + 0.005:
        s_ = 1                                         # never flip the net direction
    new_abs = round(abs(net) + s_ * delta, 3)
    title = pair["title"]
    masked = text.replace(title, "\x00" * len(title))
    edited, n_net = masked, 0
    for s, e in reversed(split_clauses(masked)):
        cl = edited[s:e]
        ft = FROM_TO_RE.search(cl)
        if ft:  # move the adjusted score consistently with the new net change
            to_v = round(float(ft.group(1)) + sgn(net) * new_abs, 3)
            cl = cl[:ft.start(2)] + f"{to_v:.3f}" + cl[ft.end(2):]
        if NET_RE.search(cl) and not factors_in(cl):
            used = [ft.span(1), ft.span(2)] if ft else []
            m = next((m for m in NUM_RE.finditer(cl) if not any(a <= m.start() < b for a, b in used)
                      and abs(abs(float(m.group())) - abs(net)) <= 0.0005 + 1e-9), None)
            if m:
                cl = cl[:m.start()] + f"{new_abs:.3f}" + cl[m.end():]
                n_net += 1
        edited = edited[:s] + cl + edited[e:]
    if n_net != 1:
        return _failed(text, claims, "C6", f"found {n_net} net statements")
    out = copy.deepcopy(claims)
    out[_claim_idx(out, type="net")]["value"] = new_abs
    i = _claim_idx(out, type="score_to")
    if i is not None:
        out[i]["value"] = round(round(pair["r_hat"], 3) + sgn(net) * new_abs, 3)
    return edited.replace("\x00" * len(title), title), out, {
        "op": "C6", "status": "ok", "old": f"{abs(net):.3f}", "new": f"{new_abs:.3f}", "shift": s_ * delta}


CORRUPTIONS = {"C1": sign_flip, "C2": magnitude, "C3": factor_swap, "C4": fabrication,
               "C5": omission, "C6": net_error}
