"""Rule-based claim extractor for template-family texts (C0, C0p and their scripted
corruptions). It exists to prove that each generated text asserts exactly its gold claims;
it is not the paper's extractor and is not expected to work on free LLM text."""
from __future__ import annotations

import re

from .lexicon import (DIR_RE, FROM_TO_RE, NET_RE, NUM_RE, REF_RE, direction_of, factors_in,
                      split_clauses)

UNKNOWN_CODE_RE = re.compile(r"\(([A-Z]{2,3})\)")


def extract(text: str, title: str | None = None) -> list[dict]:
    if title:
        text = text.replace(title, "TITLE")
    claims = []
    for s, e in split_clauses(text):
        cl = text[s:e]
        used = []
        for m in FROM_TO_RE.finditer(cl):
            claims += [{"type": "score_from", "value": float(m.group(1))},
                       {"type": "score_to", "value": float(m.group(2))}]
            used.append(m.span())
        nums = [m for m in NUM_RE.finditer(cl) if not any(a <= m.start() < b for a, b in used)]
        if not nums:
            continue
        num = nums[0]
        if REF_RE.search(cl):
            claims.append({"type": "reference", "value": float(num.group())})
            continue
        dirs = [m for m in DIR_RE.finditer(cl) if m.start() < num.start()]
        if not dirs:
            continue
        d = direction_of(dirs[-1].group(1))
        val = abs(float(num.group()))
        fs = factors_in(cl)
        if fs:
            claims.append({"type": "factor", "factor": fs[0], "direction": d, "value": val})
        elif NET_RE.search(cl):
            claims.append({"type": "net", "direction": d, "value": val})
        else:
            code = UNKNOWN_CODE_RE.search(cl)
            claims.append({"type": "factor", "factor": code.group(1) if code else "UNKNOWN",
                           "direction": d, "value": val})
    return claims
