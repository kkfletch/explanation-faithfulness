"""Explanation experiments on the locked seed-42 NCF + correction checkpoint (Tables 6, 7, 9).

500 eligible test pairs are drawn once with the checkpoint seed and held fixed across depths
and evidence conditions. Generator and extractor are pluggable; by default the deterministic
template and the rule extractor are used (no LLM access here), so these numbers validate the
pipeline and give the faithful-by-construction reference, not the paper's LLM results.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from .. import jbf as J
from ..experiments import Run
from . import pipeline as P


def evidence(run: Run, lam: float, n=500, seed=42):
    rhat = run.base_pred("NCF", 42)
    m = run.load_jbf("NCF", 42, lam)
    x0 = run.X[run.tr].mean(0)                                   # training-mean reference
    te = np.flatnonzero(run.te)
    pick = np.sort(np.random.default_rng(seed).choice(te, min(n, len(te)), replace=False))
    v = P.coalition_values(lambda XS: J.correction(m, XS), run.X[pick], x0, run.groups)
    E = P.grouped_shapley(v, lam)
    items = run.z["items"].set_index("item").reindex(run.z["iids"])
    evs = []
    for k, row in enumerate(pick):
        it = items.iloc[run.i[row]]
        ev = {"row": int(row), "title": str(it["title"]), "genres": str(it["genres"]),
              "r_hat": float(rhat[row]), **{key: float(val[k]) for key, val in E.items()}}
        ev["r_fair"] = float(rhat[row] - lam * v[(1, 1, 1)][k])
        ev["identity_error"] = ev["r_fair"] - ev["r_hat"] - (ev["e_0"] + ev["e_PB"] + ev["e_IB"] + ev["e_DB"])
        evs.append(ev)
    return evs


def main(work: Path, out: Path, lam: float, generator=None, extractor=None):
    run = Run(work, out)
    gen, ext = generator or P.TemplateGenerator(), extractor or P.RuleExtractor()
    evs = evidence(run, lam)
    assert max(abs(e["identity_error"]) for e in evs) < 1e-9
    res = {"lambda": lam, "generator": gen.name, "extractor": ext.name, "n_pairs": len(evs)}
    texts = {d: [gen.generate(ev, d) for ev in evs] for d in ("brief", "medium", "detailed")}
    res["table7"] = {d: P.evaluate(evs, texts[d], d, ext) for d in texts}
    res["table9"] = {"true_evidence": res["table7"]["medium"]}
    for kind, label in (("cohort", "Cohort-average evidence"), ("noise", "Noise (sigma = 0.2)"),
                        ("shuffle", "Shuffled evidence")):
        bad = P.corrupt_evidence(evs, kind)
        t = [gen.generate(ev, "medium") for ev in bad]
        res["table9"][label] = P.evaluate(bad, t, "medium", ext, reference_evs=evs)
    ex = next((k for k, e in enumerate(evs) if "Santa Claus" in e["title"]), 0)
    keep = ("row", "title", "genres", "r_hat", "r_fair", "e_PB", "e_IB", "e_DB", "e_0")
    with open(out / f"evidence_lambda{lam:.1f}.jsonl", "w") as f:           # input for groq_run.py
        for ev in evs:
            f.write(json.dumps({k: ev[k] for k in keep}, ensure_ascii=False) + "\n")
    res["table6"] = {"pair": evs[ex], "texts": {d: texts[d][ex] for d in texts},
                     "prompt_medium": P.build_prompt(evs[ex], "medium")}
    (out / f"explanations_lambda{lam:.1f}.json").write_text(json.dumps(res, indent=2, ensure_ascii=False))
    with open(out / f"explanations_lambda{lam:.1f}_texts.jsonl", "w") as f:
        for d in texts:
            for ev, t in zip(evs, texts[d]):
                f.write(json.dumps({"row": ev["row"], "depth": d, "text": t}, ensure_ascii=False) + "\n")
    return res


if __name__ == "__main__":
    r = main(Path(sys.argv[1]), Path(sys.argv[2]), float(sys.argv[3]))
    for t in ("table7", "table9"):
        for k, v in r[t].items():
            print(t, k, {a: round(b, 4) for a, b in v.items() if isinstance(b, float)})
