"""Shared lexicon: factor aliases, direction words and clause splitting.

Used by the scripted paraphraser, the text-level corruptions and the rule-based
extractor. The rule-based extractor is a test instrument for template-family texts only;
LLM-generated texts are extracted by the LLM extractor (Statement-F1 protocol).
"""
from __future__ import annotations

import re

CODES = ("PB", "IB", "DB")
LABELS = {"PB": ("popularity",), "IB": ("interaction history", "interaction-history"),
          "DB": ("demographic balance", "demographic-balance")}

ALIAS_RE = {g: re.compile(r"\b" + g + r"\b|" + "|".join(re.escape(l) for l in LABELS[g]), re.I if False else 0)
            for g in CODES}
ANY_ALIAS_RE = re.compile(r"\b(?:PB|IB|DB)\b|popularity|interaction[- ]history|demographic[- ]balance")

UP = ["increased", "increase", "raised", "lifted", "boosted", "rose", "upward", "up"]
DOWN = ["decreased", "decrease", "lowered", "reduced", "fell", "downward", "down"]
DIR_RE = re.compile(r"\b(" + "|".join(UP + DOWN) + r")\b", re.I)

# C1 antonyms: each direction word maps to one opposite form that keeps the grammar.
ANTONYM = {"increased": "decreased", "decreased": "increased", "increase": "decrease",
           "decrease": "increase", "raised": "lowered", "lowered": "raised", "lifted": "lowered",
           "boosted": "reduced", "reduced": "raised", "rose": "fell", "fell": "rose",
           "upward": "downward", "downward": "upward", "up": "down", "down": "up"}
PHRASAL = {"pushed": "pulled", "pulled": "pushed", "went": "went"}  # verb halves of "pushed ... up"

NET_RE = re.compile(r"\b(overall|in total|total|net|a total of)\b", re.I)
REF_RE = re.compile(r"\breference (?:change|term)\b", re.I)
FROM_TO_RE = re.compile(r"\bfrom (\d+\.\d+) to (\d+\.\d+)")
NUM_RE = re.compile(r"-?\d+\.\d+")
CLAUSE_SPLIT_RE = re.compile(r"(?<=[.;])\s+|;\s*|,\s+while\s+|\s+while\s+|,\s+whereas\s+")


def direction_of(word: str) -> int:
    return 1 if word.lower() in UP else -1


def split_clauses(text: str) -> list[tuple[int, int]]:
    """Return (start, end) character spans of clauses, splitting on sentence ends, ';' and 'while'."""
    spans, start = [], 0
    for m in CLAUSE_SPLIT_RE.finditer(text):
        if m.start() > start:
            spans.append((start, m.start()))
        start = m.end()
    if start < len(text):
        spans.append((start, len(text)))
    return spans


def factors_in(clause: str) -> list[str]:
    return [g for g in CODES if ALIAS_RE[g].search(clause)]
