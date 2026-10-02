"""BERTScore and NLI entailment for the ECIR testbed texts (local models, no API calls).

Optional: the two metric families that need a local model. Run on the same sample as
testbed_run.py; testbed_analyze.py merges <out>/<dataset>/scores_local.csv automatically.

  pip install torch transformers bert-score
  python -m fairexp.explain.testbed_local --testbed ..\\testbed\\out --dataset ml1m --out results\\testbed

BERTScore: F1 against the faithful template text of the same pair and depth (as ROUGE-L).
NLI: premise = the evidence written out as sentences (every factor, the net change, the start
and end scores, the reference term); hypothesis = each sentence of the explanation; score =
mean entailment probability over the explanation's sentences (also written: nli_min, the least-entailed
sentence, and nli_nocontra, 1 - the most contradicted sentence). The entailment and contradiction
columns are found from the model's behaviour on clear calibration pairs, not from config.id2label.
To redo only NLI and keep the BERTScore column: add --skip-bertscore.
Defaults: --bert-model roberta-large (the BERTScore default for English), --nli-model
cross-encoder/nli-deberta-v3-base. On a CPU, 2,400 texts take roughly 10-30 minutes.
"""
from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path

from .testbed_run import FACTOR_NAMES, load_testbed


def evidence_sentences(ev):
    s = []
    for g in ("PB", "IB", "DB"):
        v = ev[f"e_{g}"]
        s.append(f"{g} ({FACTOR_NAMES[g]}) {'increased' if v > 0 else 'decreased'} the score by {abs(v):.3f}.")
    net = ev["r_fair"] - ev["r_hat"]
    s.append(f"The total score {'increased' if net > 0 else 'decreased'} by {abs(net):.3f}, "
             f"from {ev['r_hat']:.3f} to {ev['r_fair']:.3f}.")
    s.append(f"The reference change was {ev['e_0']:.3f}.")
    s.append("No other factor affected the score.")
    return " ".join(s)


def split_sentences(text):
    return [x for x in re.split(r"(?<=[.;!?])\s+(?=[A-Z“\"])", text.strip()) if x]


def _device(pref="auto"):
    import torch
    if pref != "auto":
        return pref
    return "cuda" if torch.cuda.is_available() else ("mps" if getattr(torch.backends, "mps", None)
                                                   and torch.backends.mps.is_available() else "cpu")


def bertscore_f1(cands, refs, model, batch_size=32, device="auto"):
    from bert_score import score
    _, _, f1 = score(cands, refs, model_type=model, lang="en", batch_size=batch_size, verbose=True,
                     device=_device(device))
    return [float(x) for x in f1]


CALIBRATION = [  # (premise, hypothesis, expected label): clear cases used to find the label columns
    # identical premise and hypothesis: entailment for any NLI model
    ("The cat is sleeping on the sofa.", "The cat is sleeping on the sofa.", "entailment"),
    ("A man is playing a guitar on stage.", "A man is playing a guitar on stage.", "entailment"),
    ("DB (demographic balance) increased the score by 0.085.",
     "DB (demographic balance) increased the score by 0.085.", "entailment"),
    ("A man is playing a guitar on stage.", "A man is playing an instrument.", "entailment"),
    # unrelated hypothesis: neutral
    ("A man is playing a guitar on stage.", "The man is wearing a red hat.", "neutral"),
    ("The cat is sleeping on the sofa.", "The cat is three years old.", "neutral"),
    # direct contradiction
    ("The cat is sleeping on the sofa.", "The cat is running in the garden.", "contradiction"),
    ("A man is playing a guitar on stage.", "Nobody is playing an instrument.", "contradiction"),
    ("PB (popularity) decreased the score by 0.018.", "PB (popularity) increased the score by 0.018.",
     "contradiction"),
]


def nli_label_columns(tok, mdl, dev, override=None):
    """(entailment, contradiction) columns. Found by majority vote over clear calibration pairs rather
    than trusted from config.id2label, whose names do not match the outputs on some installs. Prints the
    calibration so the choice can be checked; --nli-columns overrides it."""
    import torch
    with torch.no_grad():
        enc = tok([p for p, _, _ in CALIBRATION], [h for _, h, _ in CALIBRATION], padding=True,
                  return_tensors="pt").to(dev)
        pr = torch.softmax(mdl(**enc).logits, dim=-1)
    rows = [[float(x) for x in pr[i]] for i in range(len(CALIBRATION))]
    print(f"[local] NLI calibration (config.id2label = {mdl.config.id2label}):", flush=True)
    for (p, h, lab), r in zip(CALIBRATION, rows):
        print(f"[local]   expected {lab:13s} probs {' '.join(f'{x:.2f}' for x in r)}   | {h}", flush=True)
    if override:
        print(f"[local] NLI columns set by --nli-columns: entailment={override[0]}, contradiction={override[1]}")
        return override
    found = {}
    for lab in ("entailment", "neutral", "contradiction"):
        votes = [max(range(len(r)), key=r.__getitem__) for (_, _, l), r in zip(CALIBRATION, rows) if l == lab]
        found[lab] = max(set(votes), key=votes.count)
    if len(set(found.values())) < 3:
        raise RuntimeError(f"NLI calibration could not separate the labels (majority columns {found}). "
                           "Send the calibration lines above, or set the columns with --nli-columns ENT,CONTRA")
    print(f"[local] NLI columns from calibration: entailment={found['entailment']}, "
          f"contradiction={found['contradiction']}", flush=True)
    return found["entailment"], found["contradiction"]


def nli_scores(premises, hypothesis_lists, model_name, batch_size=32, device="auto", columns=None):
    import time
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    dev = _device(device)
    tok = AutoTokenizer.from_pretrained(model_name)
    mdl = AutoModelForSequenceClassification.from_pretrained(model_name).to(dev).eval()
    ent, contra = nli_label_columns(tok, mdl, dev, columns)
    flat = [(i, p, h) for i, (p, hs) in enumerate(zip(premises, hypothesis_lists)) for h in hs]
    probs = [(0.0, 0.0)] * len(flat)
    t0 = time.time()
    with torch.no_grad():
        for k in range(0, len(flat), batch_size):
            chunk = flat[k:k + batch_size]
            enc = tok([p for _, p, _ in chunk], [h for _, _, h in chunk], truncation=True, padding=True,
                      return_tensors="pt").to(dev)
            pr = torch.softmax(mdl(**enc).logits, dim=-1)
            probs[k:k + len(chunk)] = [(float(a), float(b)) for a, b in zip(pr[:, ent], pr[:, contra])]
            if (k // batch_size) % 50 == 0:
                done = k + len(chunk)
                eta = (time.time() - t0) / done * (len(flat) - done)
                print(f"[local] NLI {done}/{len(flat)} sentence pairs on {dev}, about {eta / 60:.0f} min left", flush=True)
    out = [[] for _ in premises]
    for (i, _, _), p in zip(flat, probs):
        out[i].append(p)
    # per text: mean entailment over its sentences (the main score), the least-entailed sentence,
    # and 1 - the most contradicted sentence
    return [{"nli": sum(e for e, _ in v) / len(v), "nli_min": min(e for e, _ in v),
             "nli_nocontra": 1 - max(c for _, c in v)} if v else {"nli": 0.0, "nli_min": 0.0, "nli_nocontra": 0.0}
            for v in out]


def main(argv=None, bert=bertscore_f1, nli=nli_scores):
    """One dataset per call; see the module docstring."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--testbed", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--pairs", type=int, default=100, help="must match testbed_run.py")
    ap.add_argument("--bert-model", default="roberta-large")
    ap.add_argument("--nli-model", default="cross-encoder/nli-deberta-v3-base")
    ap.add_argument("--device", default="auto", help="auto (GPU if available), cpu, cuda or mps")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--skip-bertscore", action="store_true")
    ap.add_argument("--skip-nli", action="store_true")
    ap.add_argument("--calibrate-only", action="store_true",
                    help="load the NLI model, print the calibration and the chosen columns, then stop")
    ap.add_argument("--nli-columns", default=None, help="ENT,CONTRA output columns (skips calibration choice)")
    a = ap.parse_args(argv)
    cols = tuple(int(x) for x in a.nli_columns.split(",")) if a.nli_columns else None
    if a.calibrate_only:
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        dev = _device(a.device)
        tok = AutoTokenizer.from_pretrained(a.nli_model)
        mdl = AutoModelForSequenceClassification.from_pretrained(a.nli_model).to(dev).eval()
        nli_label_columns(tok, mdl, dev, cols)
        return
    evs, texts = load_testbed(Path(a.testbed), a.dataset, a.pairs)
    c0 = {(t["pair_id"], t["depth"]): t["text"] for t in texts if t["condition"] == "C0"}
    rows = [{"text_id": t["text_id"]} for t in texts]
    if not a.skip_bertscore:
        f1 = bert([t["text"] for t in texts], [c0[(t["pair_id"], t["depth"])] for t in texts], a.bert_model,
                  a.batch_size, a.device)
        for r, v in zip(rows, f1):
            r["bertscore"] = v
        print(f"[local] BERTScore done ({len(texts)} texts)", flush=True)
    if not a.skip_nli:
        ent = nli([evidence_sentences(evs[t["pair_id"]]) for t in texts], [split_sentences(t["text"]) for t in texts],
                  a.nli_model, a.batch_size, a.device,
                  cols)
        for r, v in zip(rows, ent):
            r.update(v)
        print(f"[local] NLI done ({len(texts)} texts)", flush=True)
    out = Path(a.out) / a.dataset
    out.mkdir(parents=True, exist_ok=True)
    path = out / "scores_local.csv"
    if path.exists():  # keep columns not recomputed in this run (e.g. BERTScore when --skip-bertscore)
        with open(path, newline="", encoding="utf-8") as f:
            old = {r["text_id"]: r for r in csv.DictReader(f)}
        for r in rows:
            for k, v in old.get(r["text_id"], {}).items():
                r.setdefault(k, v)
    cols = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols); w.writeheader(); w.writerows(rows)
    print(f"[local] wrote {out / 'scores_local.csv'}")


if __name__ == "__main__":
    main()
