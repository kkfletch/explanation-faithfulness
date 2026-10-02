"""Claim schema and the arithmetic verifier behind Statement-F1 (base paper, Eqs. 24-25).

A claim is a dict:
  {"type": "factor", "factor": "PB"|"IB"|"DB"|<other name>, "direction": +1|-1, "value": float|None}
  {"type": "net", "direction": +1|-1, "value": float|None}
  {"type": "score_from", "value": float}     base score r_hat
  {"type": "score_to", "value": float}       adjusted score r_fair
  {"type": "reference", "value": float}      signed reference term e_0
Statements about how components sum or compare are outside the schema (they hold by
construction and would inflate precision).

Required facts per depth: the signed net change (direction and value) and the direction of
each factor requested at that depth (brief: top 1, medium: top 2, detailed: all 3), plus the
factor values at detailed depth. A fact is covered when a claim states it and no claim
about the same target contradicts it (see score() for the strict and lenient readings).
"""
from __future__ import annotations

TOL = 0.0005 + 1e-9
FACTORS = ("PB", "IB", "DB")
DEPTH_FACTORS = {"brief": 1, "medium": 2, "detailed": 3}


def truth(pair) -> dict:
    return {"PB": pair["e_PB"], "IB": pair["e_IB"], "DB": pair["e_DB"], "net": pair["net"],
            "e_0": pair["e_0"], "r_hat": pair["r_hat"], "r_fair": pair["r_fair"]}


def sgn(v: float) -> int:
    return 1 if v > 0 else -1


def supported(c: dict, t: dict) -> bool:
    ty = c["type"]
    if ty == "factor":
        if c["factor"] not in FACTORS:
            return False
        tv = t[c["factor"]]
        if c["direction"] != sgn(tv):
            return False
        return c.get("value") is None or abs(c["value"] - abs(tv)) <= TOL
    if ty == "net":
        if c["direction"] != sgn(t["net"]):
            return False
        return c.get("value") is None or abs(c["value"] - abs(t["net"])) <= TOL
    if ty == "score_from":
        return abs(c["value"] - t["r_hat"]) <= TOL
    if ty == "score_to":
        return abs(c["value"] - t["r_fair"]) <= TOL
    if ty == "reference":
        return abs(c["value"] - t["e_0"]) <= TOL
    return False


def required_facts(pair, depth: str) -> list[dict]:
    t = truth(pair)
    order = [pair["top1"], pair["top2"], pair["top3"]][:DEPTH_FACTORS[depth]]
    with_value = depth == "detailed"
    facts = [{"type": "net", "direction": sgn(t["net"]), "value": abs(t["net"])}]
    facts += [{"type": "factor", "factor": g, "direction": sgn(t[g]),
               "value": abs(t[g]) if with_value else None} for g in order]
    return facts


def _about(c: dict, f: dict) -> bool:
    return c["type"] == f["type"] and (f["type"] != "factor" or c.get("factor") == f["factor"])


def _matches(c: dict, f: dict) -> bool:
    if c["direction"] != f["direction"]:
        return False
    if f.get("value") is None:
        return True
    return c.get("value") is not None and abs(c["value"] - f["value"]) <= TOL


def _contradicts(c: dict, f: dict) -> bool:
    """A claim contradicts a required fact only on the fields that fact requires: a wrong
    magnitude does not contradict a direction-only fact (it still lowers precision)."""
    if c["direction"] != f["direction"]:
        return True
    return (f.get("value") is not None and c.get("value") is not None
            and abs(c["value"] - f["value"]) > TOL)


def score(claims: list[dict], pair, depth: str, coverage: str = "strict") -> dict:
    """coverage="strict" (default, the paper's rule): any unsupported claim about a fact's target,
    such as the right direction with a wrong magnitude, blocks that fact's coverage. This is the
    only rule that reproduces the paper's Table 9 (recall near 0 under corrupted evidence).
    coverage="lenient": only the fields the fact requires count (a wrong magnitude then lowers
    precision but not recall of a direction-only fact)."""
    t = truth(pair)
    n_sup = sum(supported(c, t) for c in claims)
    P = n_sup / len(claims) if claims else 0.0
    facts = required_facts(pair, depth)
    covered = 0
    for f in facts:
        about = [c for c in claims if _about(c, f)]
        blocked = (any(not supported(c, t) for c in about) if coverage == "strict"
                   else any(_contradicts(c, f) for c in about))
        if any(_matches(c, f) for c in about) and not blocked:
            covered += 1
    R = covered / len(facts)
    F = 2 * P * R / (P + R) if P + R > 0 else 0.0
    return {"precision": P, "recall": R, "f1": F, "n_claims": len(claims), "n_supported": n_sup,
            "n_required": len(facts), "n_covered": covered}


def same_claims(a: list[dict], b: list[dict], tol=1e-9) -> bool:
    """Multiset equality of claim lists (values compared within tol)."""
    def key(c):
        return (c["type"], c.get("factor", ""), c.get("direction", 0))
    rest = list(b)
    for c in a:
        hit = next((d for d in rest if key(d) == key(c) and
                    ((c.get("value") is None and d.get("value") is None) or
                     (c.get("value") is not None and d.get("value") is not None
                      and abs(c["value"] - d["value"]) <= tol))), None)
        if hit is None:
            return False
        rest.remove(hit)
    return not rest
