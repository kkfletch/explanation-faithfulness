"""C0p: scripted, fact-preserving paraphrase.

Rewrites wording (verbs, factor labels, connectives, framing sentences) and never touches a
number, a direction or which factor a value belongs to. Each rule has several variants; the
variant is chosen per pair from a seeded RNG, so C0p texts differ from C0 and from each other.

This is the controlled stand-in for the planned second-LLM paraphrase. It tests whether a
metric penalises faithful rewording (false alarms). Hook: `llm_paraphrase` can replace it
once generators run; its outputs must pass the same claim-equality check.
"""
from __future__ import annotations

import re

import numpy as np

# (pattern, [variants]); variants must preserve direction and every number.
RULES = [
    (r"The score adjustment for (.+?) increased the recommendation score by (\d+\.\d+) overall",
     [r"The fairness adjustment for \1 raised its recommendation score by \2 in total",
      r"For \1, the adjustment lifted the recommendation score by \2 in total"]),
    (r"The score adjustment for (.+?) decreased the recommendation score by (\d+\.\d+) overall",
     [r"The fairness adjustment for \1 lowered its recommendation score by \2 in total",
      r"For \1, the adjustment reduced the recommendation score by \2 in total"]),
    (r"the recommendation score was adjusted (upward|downward)",
     [r"the recommendation score moved \1", r"the adjustment moved the recommendation score \1"]),
    (r"a total (increase|decrease) of", [r"a net \1 of", r"an overall \1 of"]),
    (r"the total score increased by", ["the score rose by a total of", "the total score was raised by"]),
    (r"the total score decreased by", ["the score fell by a total of", "the total score was lowered by"]),
    (r"(PB|IB|DB) \((popularity|interaction history|demographic balance)\)",
     [lambda m: f"the {m.group(2).replace(' ', '-')} factor ({m.group(1)})",
      lambda m: f"{m.group(1)}, the {m.group(2)} factor,"]),
    (r"The (PB|IB|DB) factor, labeled (popularity|interaction history|demographic balance),",
     [lambda m: f"The {m.group(1)} component, which captures {m.group(2)},",
      lambda m: f"The {m.group(1)} factor, which reflects {m.group(2)},"]),
    (r"increased the score by", ["raised the score by", "lifted the score by"]),
    (r"decreased the score by", ["lowered the score by", "reduced the score by"]),
    (r"increased it by", ["raised it by"]),
    (r"decreased it by", ["lowered it by"]),
    (r"Reference and unlisted-factor changes account for the remaining adjustment",
     ["The reference term and factors not listed here explain the rest of the change",
      "The remaining change comes from the reference term and unlisted factors"]),
    (r"The reference change was", ["The reference term contributed", "The reference term was"]),
    (r"Together, the (three) listed adjustments and the reference change account for the full reported net score adjustment",
     [r"Combined, the \1 listed factors and the reference term make up the full reported net score adjustment"]),
    (r"The (\w+)’s recorded (genres|genre|tags|tag|category) (are|is|include)",
     [r"The \1 is listed with the \2", r"Its recorded \2 \3"]),
]


def _capitalise_starts(text: str) -> str:
    return re.sub(r"(^|\.\s+)([a-z])", lambda m: m.group(1) + m.group(2).upper(), text)


def paraphrase(text: str, seed: int) -> str:
    rng = np.random.default_rng(seed)
    for pat, variants in RULES:
        choice = variants[rng.integers(len(variants))]
        text = re.sub(pat, choice, text)
    text = text.replace(",, ", ", ").replace(",.", ".")
    return _capitalise_starts(text)


def llm_paraphrase(text: str) -> str:  # pragma: no cover - filled in when LLM access exists
    raise NotImplementedError("second-LLM paraphrase; must keep every claim unchanged")
