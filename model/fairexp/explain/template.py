"""Deterministic template generator (the faithful-by-construction baseline).

Depth rules follow the base paper, Sec. 3.3.3: brief states the top factor, medium the top two,
detailed all three plus the reference term; every tier states the net change. Values are
printed to 3 decimals, so rounding error is at most 0.0005 (the verification tolerance).
Word ranges: brief 12-35, medium 36-75, detailed 76-150.

render(pair, depth) -> (text, gold_claims): the claims are exactly what the text asserts.
"""
from __future__ import annotations

from .claims import DEPTH_FACTORS, sgn

CODE = {"PB": "PB", "IB": "IB", "DB": "DB"}
LABEL = {"PB": "popularity", "IB": "interaction history", "DB": "demographic balance"}


def f3(v: float) -> str:
    return f"{abs(v):.3f}"


def r3(v: float) -> float:
    return round(abs(v), 3)


def _dir(v, up="increased", down="decreased"):
    return up if v > 0 else down


def _genres(g) -> str:
    parts = [p for p in str(g).split("|") if p and p != "nan"]
    if not parts:
        return ""
    return parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + (", and " if len(parts) > 2 else " and ") + parts[-1]


def render(pair, depth: str):
    e = {g: pair[f"e_{g}"] for g in ("PB", "IB", "DB")}
    order = [pair["top1"], pair["top2"], pair["top3"]][:DEPTH_FACTORS[depth]]
    net, title = pair["net"], pair["title"]
    claims = [{"type": "factor", "factor": g, "direction": sgn(e[g]), "value": r3(e[g])} for g in order]
    claims.append({"type": "net", "direction": sgn(net), "value": r3(net)})

    if depth == "brief":
        g = order[0]
        text = (f"{CODE[g]} ({LABEL[g]}) {_dir(e[g])} the score by {f3(e[g])}. "
                f"Reference and unlisted-factor changes account for the remaining adjustment; "
                f"the total score {_dir(net)} by {f3(net)}.")
        return text, claims

    claims += [{"type": "score_from", "value": round(pair["r_hat"], 3)},
               {"type": "score_to", "value": round(pair["r_fair"], 3)}]
    if depth == "medium":
        g1, g2 = order
        text = (f"The score adjustment for {title} {_dir(net)} the recommendation score by {f3(net)} overall, "
                f"from {pair['r_hat']:.3f} to {pair['r_fair']:.3f}. "
                f"{CODE[g1]} ({LABEL[g1]}) {_dir(e[g1])} the score by {f3(e[g1])}, "
                f"while {CODE[g2]} ({LABEL[g2]}) {_dir(e[g2])} it by {f3(e[g2])}. "
                f"Reference and unlisted-factor changes account for the remaining adjustment.")
        return text, claims

    # detailed
    claims.append({"type": "reference", "value": round(pair["e_0"], 3)})
    body = " ".join(f"The {CODE[g]} factor, labeled {LABEL[g]}, {_dir(e[g])} the score by {f3(e[g])}."
                    for g in order)
    text = (f"For “{title},” the recommendation score was adjusted {_dir(net, 'upward', 'downward')} "
            f"from {pair['r_hat']:.3f} to {pair['r_fair']:.3f}, a total {_dir(net, 'increase', 'decrease')} of {f3(net)}. "
            f"{body} The reference change was {pair['e_0']:.3f}. "
            f"Together, the three listed adjustments and the reference change account for the full reported net score adjustment. "
            + (f"The movie’s recorded genres are {_genres(pair.get('genres', ''))}."
               if _genres(pair.get("genres", "")) else "No genre information is recorded for this item."))
    return text, claims
