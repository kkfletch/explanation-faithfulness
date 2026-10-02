"""LLM explanation generation and evaluation through the Groq API (Tables 7 and 9, plus checks
the paper does not report). Runs on any machine with network access; needs only numpy and
requests (textstat is used for Flesch if installed, otherwise a documented heuristic).

Input: an evidence file (JSONL), one pair per line with
    title, genres, r_hat, r_fair, e_PB, e_IB, e_DB, e_0     (+ any id fields)
written by `python -m fairexp.explain.run ... --export-evidence` or by another model.

What it runs
  generation   every pair at brief / medium / detailed depth with the true evidence, and at
               medium depth with cohort-average, noisy (sigma 0.2) and shuffled evidence
  extraction   one extraction call per text; the extractor sees only the text
  extractor    the same extractor run on template texts whose claims are known exactly, so
  validation   claim-level precision/recall of the extractor itself is measured
  measures     BAA, Distinct-2, mean words, Flesch, Statement P/R/F1 (strict, as in the paper;
               lenient also reported), word-range compliance, output-format failures

API key: set GROQ_API_KEY in the environment, or paste it into GROQ_API_KEY below.
Every request and response is cached in <out>/cache.jsonl, so an interrupted run (or one
spread over several days on the free tier, 1,000 requests/day for gpt-oss) resumes where
it stopped and never pays twice for the same call.

Example
  export GROQ_API_KEY=gsk_...
  python -m fairexp.explain.groq_run --evidence results/ml1m/evidence_lambda0.5.jsonl \\
      --out results/ml1m/groq --generator openai/gpt-oss-20b --extractor openai/gpt-oss-120b
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from . import pipeline as P
from .claims import score as statement_score
from .template import render

GROQ_API_KEY = ""                        # optional: paste a key here instead of using the environment
GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
STRICT_SCHEMA_MODELS = ("openai/gpt-oss-20b", "openai/gpt-oss-120b", "qwen/qwen3.8-27b")

RETRYABLE_400 = ("json_validate_failed", "output_parse_failed")


def _parse_json(content):
    """JSON object from a reply; tolerates code fences or text around the object."""
    try:
        out = json.loads(content)
        return out if isinstance(out, dict) else None
    except (json.JSONDecodeError, TypeError):
        pass
    m = re.search(r"\{.*\}", content or "", re.S)
    if m:
        try:
            out = json.loads(m.group())
            return out if isinstance(out, dict) else None
        except json.JSONDecodeError:
            return None
    return None


GEN_SCHEMA = {"type": "object", "additionalProperties": False, "required": ["explanation"],
              "properties": {"explanation": {"type": "string"}}}
EXT_SCHEMA = {"type": "object", "additionalProperties": False, "required": ["claims"],
              "properties": {"claims": {"type": "array", "items": {
                  "type": "object", "additionalProperties": False,
                  "required": ["type", "factor", "direction", "value"],
                  "properties": {"type": {"type": "string", "enum": ["factor", "net", "score_from", "score_to", "reference"]},
                                 "factor": {"type": ["string", "null"]},
                                 "direction": {"type": ["integer", "null"]},
                                 "value": {"type": ["number", "null"]}}}}}}
EXT_SYSTEM = P.EXTRACT_SYSTEM + (
    " Use factor codes PB (popularity), IB (interaction history) and DB (demographic balance) when "
    "the text refers to them by name; otherwise give the factor name exactly as written. direction is "
    "1 for an increase and -1 for a decrease; use null for fields that do not apply. Respond in JSON "
    "matching the schema: {\"claims\": [{\"type\", \"factor\", \"direction\", \"value\"}]}.")
# v2 (default): the v1 prompt left two things undefined, found in the MovieLens pilot (Sep 2026):
#  - direction of a net change written as a noun ("a total increase of 0.020") or of a factor
#    written as a signed number without a verb ("DB (-0.12)") came back null, so the claim was
#    dropped (47 of 200 medium/detailed template texts, 52-67 of 300 LLM texts per depth);
#  - "from X to Y" was not returned as score_from / score_to (93 of 100 medium template texts).
EXT_SYSTEM_V2 = (
    "Extract every atomic factual claim from a short explanation of how a fairness adjustment changed "
    "one recommendation score. You see only the text. Return JSON {\"claims\": [...]}; each claim has "
    "type, factor, direction and value.\n"
    "Types:\n"
    "- factor: a contribution of one named factor. factor = PB for popularity, IB for interaction "
    "history, DB for demographic balance; any other factor = its name exactly as written.\n"
    "- net: the overall / total / net change of the score (factor = null).\n"
    "- score_from and score_to: the score before and after the adjustment, e.g. \"from 3.534 to "
    "3.282\" gives score_from 3.534 and score_to 3.282 (factor = null, direction = null).\n"
    "- reference: the reference term, only when a number is given for it (signed value; factor = "
    "null, direction = null). Do not return a reference claim without a number.\n"
    "Direction for factor and net claims is never null: 1 if the text says the score went up "
    "(increased, raised, rose, upward, an increase, a gain, a positive number), -1 if it went down "
    "(decreased, lowered, dropped, fell, downward, a decrease, a reduction, a negative number such as "
    "-0.12 or \u22120.12). Value is the absolute number for factor and net claims. Return one claim per "
    "number stated. Ignore statements about how components sum, which factor is largest, or that "
    "other factors account for the rest.")
EXTRACTOR_PROMPTS = {"v1": EXT_SYSTEM, "v2": EXT_SYSTEM_V2}      # v1 = EXT_SYSTEM (the base paper's prompt)
GEN_SYSTEM = P.SYSTEM + " Respond in JSON as {\"explanation\": \"...\"}."
ALIASES = {"PB": ("pb", "popularity"), "IB": ("ib", "interaction"), "DB": ("db", "demographic")}


# ------------------------------------------------------------------ client
class GroqClient:
    def __init__(self, api_key=None, url=GROQ_URL, rpm=25, max_retries=8, cache: Path | None = None,
                 timeout=120, session=None):
        self.key = api_key or os.environ.get("GROQ_API_KEY") or GROQ_API_KEY
        if not self.key:
            raise SystemExit("Set GROQ_API_KEY (environment) or fill GROQ_API_KEY in groq_run.py")
        import requests
        self._session, self._local, self.lock = session, threading.local(), threading.Lock()
        self.stopped = None
        self.url, self.min_gap, self.max_retries, self.timeout = url, 60.0 / rpm, max_retries, timeout
        self.last, self.calls, self.cache_hits, self.failures = 0.0, 0, 0, 0
        self._requests_mod = requests
        self.consecutive_errors, self.max_consecutive_errors, self.seen_errors = 0, 5, set()
        self.fallbacks = {}
        self.model_gap, self.model_last, self.model_gap_reported, self.rate_limited = {}, {}, {}, 0
        self.model_params = {}
        self.cache_path, self.cache = cache, {}
        if cache and cache.exists():
            for line in open(cache, encoding="utf-8"):
                rec = json.loads(line); self.cache[rec["key"]] = rec["content"]

    @property
    def http(self):
        """One HTTP session per worker thread (a requests.Session is not safe to share)."""
        if self._session is not None:
            return self._session
        if not hasattr(self._local, "s"):
            self._local.s = self._requests_mod.Session()
        return self._local.s

    def _wait_turn(self, model=None):
        """Space requests at least 60/rpm seconds apart across all worker threads, and further apart
        for a model that has recently answered 429 (see _throttle)."""
        with self.lock:
            now = time.time()
            slot = max(now, self.last + self.min_gap, self.model_last.get(model, 0.0) + self.model_gap.get(model, 0.0))
            self.last = slot
            self.model_last[model] = slot
        if slot > now:
            time.sleep(slot - now)

    def _throttle(self, model, hit):
        """Adaptive per-model pacing: each 429 widens the gap between that model's requests
        (x1.5, up to 12 s); each success narrows it again (x0.95). Groq's limits differ by model."""
        with self.lock:
            g = self.model_gap.get(model, 0.0)
            if hit:
                g = min(12.0, max(self.min_gap, g) * 1.5)
                if g > self.model_gap_reported.get(model, 0.0) * 2 or not self.model_gap_reported.get(model):
                    self.model_gap_reported[model] = g
                    print(f"[groq] {model}: rate-limited; slowing to about {60 / g:.0f} requests/min for this model",
                          flush=True)
            else:
                g = g * 0.95 if g > self.min_gap else 0.0
            self.model_gap[model] = g

    def _error(self, msg):
        """Print each distinct error once and stop the run after several failures in a row, so a
        bad key or model name costs a handful of requests instead of a day's quota."""
        short = msg[:300]
        with self.lock:
            if short not in self.seen_errors:
                self.seen_errors.add(short)
                print(f"\n[groq] request failed: {short}\n", file=sys.stderr, flush=True)
            self.consecutive_errors += 1
            if self.consecutive_errors >= self.max_consecutive_errors:
                self.stopped = f"[groq] stopping: {self.consecutive_errors} requests in a row failed. Last error:\n{msg}"
        if self.stopped:
            raise SystemExit(self.stopped)
        raise RuntimeError(msg)

    def _apply_model_params(self, model, body):
        for k, v in self.model_params.get(model, {}).items():
            if v is None:
                body.pop(k, None)
            else:
                body[k] = v

    def _adapt(self, model, base, text):
        """Some models reject a request field (e.g. a Qwen reasoning model in JSON mode wants
        reasoning_format='hidden'; another may not take a strict JSON schema). Learn the fix once
        per model, apply it to this and later requests, and say so. Returns True if the request changed."""
        t = text.lower()
        with self.lock:
            mp = self.model_params.setdefault(model, {})
            stale = any(base.get(k) != v if v is not None else k in base for k, v in mp.items())
        if stale:                     # sent before another worker learned the fix: apply it and retry
            self._apply_model_params(model, base)
            return True
        change = None
        if "reasoning_format" in t and "reasoning_format" not in mp:
            change = ("reasoning_format", None if "reasoning_format" in base else "hidden")
        elif "reasoning_effort" in t and "reasoning_effort" in base and "reasoning_effort" not in mp:
            change = ("reasoning_effort", None)
        elif (("json_schema" in t or "response_format" in t) and base.get("response_format", {}).get("type") == "json_schema"
              and "response_format" not in mp):
            change = ("response_format", {"type": "json_object"})
        if change is None:
            return False
        with self.lock:
            mp[change[0]] = change[1]
            print(f"[groq] {model}: adapting request ({change[0]} -> {change[1]}) after: {text[:160]}", flush=True)
        self._apply_model_params(model, base)
        return True

    @staticmethod
    def _mode(attempt):
        return ("as_requested", "as_requested", "json_object", "json_object",
                "json_object_t0.3", "json_object_t0.3", "no_format_t0.3", "no_format_t0.3")[min(attempt, 7)]

    @staticmethod
    def _variant(base, attempt, strict, reasoning, seed):
        """Retry ladder. Groq sometimes rejects a gpt-oss reply (json_validate_failed /
        output_parse_failed). Re-sending the identical request at temperature 0 fails the same way,
        so each step changes something: new seed -> JSON-object mode instead of the strict schema ->
        temperature 0.3 and a larger token budget -> no response format (JSON parsed from the text).
        The mode that succeeded is saved with each cached reply and counted in results.json."""
        b = json.loads(json.dumps(base))
        b["seed"] = seed + attempt
        mode = GroqClient._mode(attempt)
        if mode.startswith("json_object"):
            b["response_format"] = {"type": "json_object"}
        if mode.endswith("t0.3"):
            b["temperature"] = 0.3
            b["max_completion_tokens"] = max(b["max_completion_tokens"], 8192 if reasoning else 2048)
            if reasoning:
                b["reasoning_effort"] = "medium"
        if mode.startswith("no_format"):
            b.pop("response_format", None)
        return b

    def chat_json(self, model, system, user, schema, temperature=0.0, seed=42, max_tokens=None, plain_text_ok=None):
        strict = model in STRICT_SCHEMA_MODELS
        reasoning = model.startswith("openai/gpt-oss")
        if max_tokens is None:                  # reasoning models spend part of the budget on reasoning tokens
            max_tokens = 4096 if (reasoning or model.startswith("qwen/")) else 1024
        rf = ({"type": "json_schema", "json_schema": {"name": "out", "strict": True, "schema": schema}}
              if strict else {"type": "json_object"})
        body = {"model": model, "temperature": temperature, "seed": seed, "max_completion_tokens": max_tokens,
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
                "response_format": rf}
        if reasoning:
            body["reasoning_effort"] = "low"
        key = hashlib.sha256(json.dumps(body, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
        if key in self.cache:
            with self.lock:
                self.cache_hits += 1
            return _parse_json(self.cache[key])
        if self.stopped:                         # another worker already stopped the run
            raise SystemExit(self.stopped)
        base = dict(body)
        self._apply_model_params(model, base)     # learned per-model request fixes (not part of the cache key)
        attempt, adaptations, waited = 0, 0, 0.0
        while attempt < self.max_retries:
            body = self._variant(base, attempt, strict, reasoning, seed)
            attempt += 1
            self._wait_turn(model)
            try:
                resp = self.http.post(self.url, json=body, timeout=self.timeout,
                                      headers={"Authorization": f"Bearer {self.key}"})
            except Exception as e:                                         # network hiccup
                time.sleep(min(60, 2 ** attempt)); last_err = repr(e); continue
            if resp.status_code == 429 and waited < 1800:
                # rate limit: wait and retry the same attempt (up to 30 min in total per request);
                # this is not a failure of the request, so it does not use up an attempt
                ra = resp.headers.get("retry-after")
                pause = float(ra) if ra and re.match(r"^[\d.]+$", ra) else min(60.0, 2.0 ** min(adaptations + 3, 6))
                pause = max(pause, 1.0)
                with self.lock:
                    self.rate_limited += 1
                self._throttle(model, True)
                time.sleep(pause); waited += pause; attempt -= 1
                last_err = "HTTP 429 (rate limit)"; continue
            if resp.status_code == 429 or resp.status_code >= 500:
                ra = resp.headers.get("retry-after")
                time.sleep(float(ra) if ra and re.match(r"^[\d.]+$", ra) else min(60, 2 ** attempt))
                last_err = f"HTTP {resp.status_code}"; continue
            if resp.status_code == 400 and any(c in resp.text for c in RETRYABLE_400):
                # Groq rejected the model's reply (not valid JSON, or reasoning leaked into the answer).
                # The next attempt changes the request (see _variant) so it does not fail the same way.
                last_err = f"HTTP 400 {resp.text[:300]}"; continue
            if resp.status_code == 400 and adaptations < 4 and self._adapt(model, base, resp.text):
                adaptations += 1; attempt -= 1          # same attempt again, with the fixed request
                last_err = f"HTTP 400 (request adapted): {resp.text[:200]}"; continue
            if resp.status_code != 200:
                self._error(f"Groq error {resp.status_code} (model {model}): {resp.text[:800]}")
            choice = resp.json()["choices"][0]
            content = choice["message"].get("content") or ""
            out = _parse_json(content)
            if out is None and plain_text_ok and "response_format" not in body and content.strip():
                out = {plain_text_ok: content.strip()}           # last resort: plain-text explanation
                content = json.dumps(out, ensure_ascii=False)
            if out is None:
                last_err = f"invalid JSON (finish_reason={choice.get('finish_reason')}): {content[:200]!r}"; continue
            self._throttle(model, False)
            with self.lock:
                self.calls += 1
                self.consecutive_errors = 0
                if attempt > 1:                          # attempt counts from 1 here
                    self.fallbacks[self._mode(attempt - 1)] = self.fallbacks.get(self._mode(attempt - 1), 0) + 1
                self.cache[key] = content
                if self.cache_path:
                    with open(self.cache_path, "a", encoding="utf-8") as f:
                        f.write(json.dumps({"key": key, "model": model, "content": content,
                                            "attempt": attempt - 1, "mode": self._mode(attempt - 1)}, ensure_ascii=False) + "\n")
            return out
        with self.lock:
            self.failures += 1
        self._error(f"gave up after {self.max_retries} attempts (model {model}): {last_err}")

    def list_models(self):
        """Model ids this key can use (GET .../models), or None if the endpoint is unavailable."""
        try:
            r = self.http.get(self.url.rsplit("/chat/completions", 1)[0] + "/models", timeout=30,
                              headers={"Authorization": f"Bearer {self.key}"})
        except Exception as e:
            print(f"[groq] could not list models: {e!r}", flush=True); return None
        if r.status_code == 401:
            raise SystemExit(f"[groq] the API key was rejected (401): {r.text[:300]}")
        if r.status_code != 200:
            print(f"[groq] could not list models (HTTP {r.status_code}); skipping the model check", flush=True)
            return None
        return sorted(m["id"] for m in r.json().get("data", []))


def preflight(client, generator, extractor, ev, system=None):
    """Check the key and both models with one real generation and one real extraction."""
    models = client.list_models()
    if models is not None:
        missing = [m for m in (generator, extractor) if m not in models]
        if missing:
            raise SystemExit(f"[groq] model(s) not available to this key: {missing}\nAvailable: {', '.join(models)}")
        print(f"[groq] key OK; {generator} and {extractor} are available", flush=True)
    client.max_consecutive_errors = 1
    try:
        text, st = generate(client, generator, ev, "medium", raise_errors=True)
        if not text:
            raise SystemExit(f"[groq] generation returned no text ({st})")
        print(f"[groq] generation OK ({len(text.split())} words): {text[:160]}...", flush=True)
        claims, st = extract(client, extractor, text, raise_errors=True, system=system)
        print(f"[groq] extraction OK: {len(claims)} claims ({st})", flush=True)
    finally:
        client.max_consecutive_errors = 5


WORKERS = 1


def pmap(fn, items):
    """Order-preserving map over WORKERS threads. If any call stops the run (SystemExit), queued
    calls are cancelled so no further requests are sent."""
    items = list(items)
    if WORKERS <= 1:
        return [fn(x) for x in items]
    ex = ThreadPoolExecutor(max_workers=WORKERS)
    try:
        return list(ex.map(fn, items))
    finally:
        ex.shutdown(wait=True, cancel_futures=True)


# ------------------------------------------------------------------ generation and extraction
def generate(client, model, ev, depth, raise_errors=False):
    try:
        out = client.chat_json(model, GEN_SYSTEM, P.build_prompt(ev, depth), GEN_SCHEMA, plain_text_ok="explanation")
        text = str(out.get("explanation", "")).strip()
        return text, ("ok" if text else "empty")
    except RuntimeError as e:
        if raise_errors:
            raise SystemExit(f"[groq] generation failed: {e}")
        return "", f"error: {e}"


def canonical_factor(name):
    if name is None:
        return None
    n = str(name).strip().lower()
    for code, keys in ALIASES.items():
        if n == code.lower() or any(k in n for k in keys[1:]) or re.search(rf"\b{keys[0]}\b", n):
            return code
    m = re.search(r"\(([A-Z]{2,3})\)\s*$", str(name).strip())   # "Critic score (CS)" -> "CS"
    return m.group(1) if m else str(name).strip()


MINUS = "-\u2212\u2013"


def repair_signs(claims, text):
    """Restore a minus sign the extractor dropped from a reference value: if the value occurs in
    the text only with a minus sign in front (e.g. "The reference change was -0.003"), make it
    negative. Uses the explanation text only, never the evidence; ambiguous cases are left alone."""
    for c in claims:
        v = c.get("value")
        if c["type"] != "reference" or v is None or v <= 0:
            continue
        forms = {f"{v:.6f}".rstrip("0").rstrip("."), f"{v:.3f}", f"{v:.4f}"}
        neg = pos = False
        for f in forms:
            for m in re.finditer(rf"(?<![\d.]){re.escape(f)}(?!\d)", text):
                before = text[:m.start()].rstrip(" ")
                if before and before[-1] in MINUS:
                    neg = True
                else:
                    pos = True
        if neg and not pos:
            c["value"] = -v
    return claims


def extract(client, model, text, raise_errors=False, system=None):
    if not text:
        return [], "empty text"
    try:
        out = client.chat_json(model, system or EXT_SYSTEM, text, EXT_SCHEMA)
    except RuntimeError as e:
        if raise_errors:
            raise SystemExit(f"[groq] extraction failed: {e}")
        return [], f"error: {e}"
    claims, bad = [], 0
    for c in out.get("claims", []) or []:
        t = c.get("type")
        if t not in ("factor", "net", "score_from", "score_to", "reference"):
            bad += 1; continue
        cl = {"type": t}
        if t in ("factor", "net"):
            d = c.get("direction")
            if d not in (1, -1):
                bad += 1; continue
            cl["direction"] = int(d)
            if t == "factor":
                cl["factor"] = canonical_factor(c.get("factor"))
                if not cl["factor"]:
                    bad += 1; continue
        v = c.get("value")
        if v is not None:
            cl["value"] = abs(float(v)) if t in ("factor", "net") else float(v)
            if t == "reference" and c.get("direction") in (1, -1) and float(v) >= 0:
                # the extractor sometimes splits "-0.003" into value 0.003 + direction -1; recombine
                cl["value"] = c["direction"] * abs(float(v))
        elif t in ("score_from", "score_to", "reference"):
            bad += 1; continue
        claims.append(cl)
    return repair_signs(claims, text), ("ok" if bad == 0 else f"{bad} unresolved claim(s)")


# ------------------------------------------------------------------ measures
def flesch(text):
    try:
        import textstat
        return float(textstat.flesch_reading_ease(text)), "textstat"
    except ImportError:
        return P.flesch(text), "heuristic"


def summarise(evs_ref, texts, claims, depth, statuses):
    rows = []
    lo, hi = P.WORDS[depth]
    for ev, t, cl in zip(evs_ref, texts, claims):
        pair = P.order_factors(ev)
        s_strict = statement_score(cl, pair, depth, "strict")
        s_len = statement_score(cl, pair, depth, "lenient")
        fl, how = flesch(t) if t else (float("nan"), "")
        rows.append({"baa": P.baa(t, ev) if t else None, "words": len(t.split()), "flesch": fl,
                     "p": s_strict["precision"], "r": s_strict["recall"], "f1": s_strict["f1"],
                     "f1_lenient": s_len["f1"], "in_range": lo <= len(t.split()) <= hi, "flesch_tool": how})
    ok = [t for t in texts if t]
    baas = [r["baa"] for r in rows if r["baa"] is not None]
    return {"n": len(rows), "failed_generations": sum(1 for s in statuses["gen"] if s != "ok"),
            "unresolved_extractions": sum(1 for s in statuses["ext"] if s != "ok"),
            "BAA": float(np.mean(baas)) if baas else float("nan"), "Distinct-2": P.distinct2(ok),
            "Mean words": float(np.mean([r["words"] for r in rows])),
            "Flesch": float(np.nanmean(fl)) if (fl := [r["flesch"] for r in rows if r["flesch"] == r["flesch"]]) else float("nan"),
            "Precision": float(np.mean([r["p"] for r in rows])), "Recall": float(np.mean([r["r"] for r in rows])),
            "Statement-F1": float(np.mean([r["f1"] for r in rows])),
            "Statement-F1 (lenient)": float(np.mean([r["f1_lenient"] for r in rows])),
            "Word range compliance": float(np.mean([r["in_range"] for r in rows])),
            "Flesch tool": rows[0]["flesch_tool"] if rows else ""}


def extractor_validation(client, model, evs, n, seed=42, system=None):
    """Run the extractor on template texts, whose claims are known exactly."""
    from .claims import same_claims
    rng = np.random.default_rng(seed)
    pick = rng.choice(len(evs), min(n, len(evs)), replace=False)
    tp = fp = fn = exact = 0
    by_type = {}                                   # recall per claim type: which kinds of claim are missed
    jobs = [render(P.order_factors(evs[k]), depth) for k in pick for depth in ("brief", "medium", "detailed")]
    results = pmap(lambda job: extract(client, model, job[0], system=system), jobs)
    for (text, gold), (got, _) in zip(jobs, results):
        if True:
            rest = list(gold)
            for g in gold:
                by_type.setdefault(g["type"], [0, 0])[1] += 1
            for c in got:
                hit = next((g for g in rest if g["type"] == c["type"] and g.get("factor") == c.get("factor")
                            and g.get("direction") == c.get("direction")
                            and (g.get("value") is None) == (c.get("value") is None)
                            and (g.get("value") is None or abs(g["value"] - c["value"]) <= 0.0005 + 1e-9)), None)
                if hit is None:
                    fp += 1
                else:
                    tp += 1; rest.remove(hit)
            for g in gold:
                if not any(g is r for r in rest):
                    by_type[g["type"]][0] += 1
            fn += len(rest); exact += same_claims(got, gold, tol=0.0005 + 1e-9)
    n_texts = 3 * len(pick)
    return {"texts": n_texts, "claim_precision": tp / max(1, tp + fp), "claim_recall": tp / max(1, tp + fn),
            "exact_match_rate": exact / max(1, n_texts),
            "recall_by_type": {t: round(h / m, 4) for t, (h, m) in sorted(by_type.items())}}


# ------------------------------------------------------------------ driver
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--evidence", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--generator", default="openai/gpt-oss-20b")
    ap.add_argument("--extractor", default="openai/gpt-oss-120b")
    ap.add_argument("--n", type=int, default=500, help="pairs to use (the paper uses 500)")
    ap.add_argument("--validate-extractor", type=int, default=100, help="pairs whose template texts test the extractor")
    ap.add_argument("--rpm", type=float, default=25, help="max requests per minute (free tier: 25; Developer tier: e.g. 300)")
    ap.add_argument("--workers", type=int, default=1, help="requests in flight at once (Developer tier: e.g. 8)")
    ap.add_argument("--url", default=GROQ_URL)
    ap.add_argument("--api-key", default=None)
    ap.add_argument("--extractor-prompt", choices=sorted(EXTRACTOR_PROMPTS), default="v2",
                    help="v1 = the base paper's extraction prompt; v2 (default) defines net direction and from/to scores")
    ap.add_argument("--check", action="store_true", help="only test the key and both models (2-3 requests), then exit")
    ap.add_argument("--no-preflight", action="store_true")
    a = ap.parse_args(argv)
    global WORKERS
    WORKERS = max(1, a.workers)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    if a.evidence.endswith(".csv"):                     # e.g. the ECIR testbed's pairs.csv
        import pandas as pd
        evs = pd.read_csv(a.evidence).to_dict("records")[:a.n]
    else:
        evs = [json.loads(l) for l in open(a.evidence, encoding="utf-8")][:a.n]
    client = GroqClient(a.api_key, a.url, a.rpm, cache=out / "cache.jsonl")
    if a.check or not a.no_preflight:
        preflight(client, a.generator, a.extractor, evs[0], system=EXTRACTOR_PROMPTS[a.extractor_prompt])
        if a.check:
            return
    res = {"generator": a.generator, "extractor": a.extractor, "extractor_prompt": a.extractor_prompt, "n_pairs": len(evs), "table7": {}, "table9": {}}
    records = []

    def run_condition(label, depth, gen_evs):
        texts, gst = zip(*pmap(lambda ev: generate(client, a.generator, ev, depth), gen_evs))
        cls, est = zip(*pmap(lambda t: extract(client, a.extractor, t, system=EXTRACTOR_PROMPTS[a.extractor_prompt]), texts))
        for ev, t, c, s1, s2 in zip(gen_evs, texts, cls, gst, est):
            records.append({"condition": label, "depth": depth, "title": ev["title"], "text": t, "claims": c,
                            "gen_status": s1, "ext_status": s2})
        summ = summarise(evs, list(texts), list(cls), depth, {"gen": gst, "ext": est})
        print(f"{label:28s} {depth:8s} F1 {summ['Statement-F1']:.4f}  BAA {summ['BAA']:.4f}  "
              f"(API calls {client.calls}, cache hits {client.cache_hits})", flush=True)
        return summ

    for depth in ("brief", "medium", "detailed"):
        res["table7"][depth] = run_condition("true_evidence", depth, evs)
    res["table9"]["true_evidence"] = res["table7"]["medium"]
    for kind, label in (("cohort", "Cohort-average evidence"), ("noise", "Noise (sigma = 0.2)"),
                        ("shuffle", "Shuffled evidence")):
        res["table9"][label] = run_condition(label, "medium", P.corrupt_evidence(evs, kind))
    if a.validate_extractor:
        res["extractor_validation"] = extractor_validation(client, a.extractor, evs, a.validate_extractor,
                                                         system=EXTRACTOR_PROMPTS[a.extractor_prompt])
    res["api"] = {"calls": client.calls, "cache_hits": client.cache_hits, "failures": client.failures,
                  "succeeded_after_fallback": client.fallbacks}
    (out / f"results_{a.extractor_prompt}.json").write_text(json.dumps(res, indent=2, ensure_ascii=False))
    with open(out / f"texts_{a.extractor_prompt}.jsonl", "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    cols = ["BAA", "Distinct-2", "Mean words", "Flesch", "Precision", "Recall", "Statement-F1",
            "Statement-F1 (lenient)", "Word range compliance", "failed_generations", "unresolved_extractions"]
    lines = [f"# LLM explanations: generator {a.generator}, extractor {a.extractor} (prompt {a.extractor_prompt}), {len(evs)} pairs\n",
             "## Table 7 (by depth)\n", "| Depth | " + " | ".join(cols) + " |", "|" + "---|" * (len(cols) + 1)]
    lines += [f"| {d} | " + " | ".join(f"{v[c]:.4f}" if isinstance(v[c], float) else str(v[c]) for c in cols) + " |"
              for d, v in res["table7"].items()]
    lines += ["\n## Table 9 (medium depth, evidence controls)\n", "| Variant | " + " | ".join(cols) + " |",
              "|" + "---|" * (len(cols) + 1)]
    lines += [f"| {k} | " + " | ".join(f"{v[c]:.4f}" if isinstance(v[c], float) else str(v[c]) for c in cols) + " |"
              for k, v in res["table9"].items()]
    if "extractor_validation" in res:
        ev_ = res["extractor_validation"]
        lines += ["\n## Extractor validation on template texts (known claims)\n",
                  f"{ev_['texts']} texts: claim precision {ev_['claim_precision']:.4f}, claim recall "
                  f"{ev_['claim_recall']:.4f}, exact claim-set match {ev_['exact_match_rate']:.4f}.",
                  "Recall by claim type: " + ", ".join(f"{t} {v:.4f}" for t, v in ev_["recall_by_type"].items()) + "."]
    lines += ["\n## API\n", f"{client.calls} new calls, {client.cache_hits} cache hits, {client.failures} calls failed "
              f"after all retries. Replies that needed a retry fallback: {client.fallbacks or 'none'}."]
    (out / f"summary_{a.extractor_prompt}.md").write_text("\n".join(lines) + "\n")
    print((out / f"summary_{a.extractor_prompt}.md").read_text())


if __name__ == "__main__":
    main()
