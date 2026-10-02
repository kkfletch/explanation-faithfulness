"""Offline test of testbed_local's NLI path with a fake torch/transformers (no model download).
The fake model's config names the labels wrongly, as observed on a real install; the calibration must
still find the entailment column."""
import csv
import sys
import types
from contextlib import nullcontext

import numpy as np

# fake model: column 0 = contradiction, 1 = neutral, 2 = entailment; config claims 1 = entailment
ENT, NEU, CON = 2, 1, 0


class T:  # minimal tensor
    def __init__(self, a): self.a = np.asarray(a, float)
    def __getitem__(self, k): return T(self.a[k])
    def __iter__(self): return iter(self.a)
    def argmax(self, d): return T(self.a.argmax(d))
    def tolist(self): return self.a.astype(int).tolist()
    def to(self, *_): return self


def softmax(x, dim=-1):
    e = np.exp(x.a - x.a.max(dim, keepdims=True)); return T(e / e.sum(dim, keepdims=True))


def judge(p, h):
    h0 = h.rstrip(".")
    if h0 in p or "instrument." in h and "Nobody" not in h: return ENT
    if ("Rating volume" in h or "Nobody" in h or "running" in h
            or h0.replace("increased", "decreased") in p): return CON
    return NEU


class Out:
    def __init__(self, l): self.logits = l


class Mdl:
    config = types.SimpleNamespace(id2label={0: "contradiction", 1: "entailment", 2: "neutral"})
    def to(self, *_): return self
    def eval(self): return self
    def __call__(self, pairs):
        z = np.zeros((len(pairs), 3))
        for i, (p, h) in enumerate(pairs):
            z[i, judge(p, h)] = 5.0
        return Out(T(z))


class Enc(dict):
    def to(self, *_): return self


class Model(Mdl):
    def __call__(self, **enc): return Mdl.__call__(self, enc["pairs"])


def install_fakes():
    torch = types.ModuleType("torch")
    torch.no_grad = nullcontext
    torch.softmax = softmax
    torch.cuda = types.SimpleNamespace(is_available=lambda: False)
    torch.backends = types.SimpleNamespace()
    tr = types.ModuleType("transformers")
    tr.AutoTokenizer = types.SimpleNamespace(
        from_pretrained=lambda _: (lambda ps, hs, **k: Enc(pairs=list(zip(ps, hs)))))
    tr.AutoModelForSequenceClassification = types.SimpleNamespace(from_pretrained=lambda _: Model())
    sys.modules["torch"] = torch
    sys.modules["transformers"] = tr


def test_nli_finds_entailment_column_and_keeps_bertscore(tmp_path):
    install_fakes()
    from fairexp.explain import testbed_local as tl
    prem = "DB (demographic balance) increased the score by 0.085. No other factor affected the score."
    res = tl.nli_scores([prem, prem], [["DB (demographic balance) increased the score by 0.085."],
                                       ["DB (demographic balance) increased the score by 0.085.",
                                        "Rating volume also changed the score."]], "fake", 2, "cpu")
    assert res[0]["nli"] > 0.95 and res[0]["nli_min"] > 0.95 and res[0]["nli_nocontra"] > 0.95
    assert res[1]["nli_min"] < 0.05 and res[1]["nli_nocontra"] < 0.05 and 0.4 < res[1]["nli"] < 0.6

    # rerun with --skip-bertscore keeps the existing BERTScore column
    import fairexp.explain.testbed_local as mod
    texts = [{"text_id": "t1", "pair_id": "p1", "depth": "brief", "condition": "C0", "text": "A."}]
    evs = {"p1": None}
    mod.load_testbed = lambda *_: (evs, texts)
    mod.evidence_sentences = lambda ev: "A."
    out = tmp_path / "res"; (out / "ds").mkdir(parents=True)
    with open(out / "ds" / "scores_local.csv", "w", newline="") as f:
        f.write("text_id,bertscore,nli\nt1,0.97,0.001\n")
    mod.main(["--testbed", "x", "--dataset", "ds", "--out", str(out), "--skip-bertscore"],
             nli=lambda *a: [{"nli": 0.9, "nli_min": 0.8, "nli_nocontra": 0.95}])
    row = next(csv.DictReader(open(out / "ds" / "scores_local.csv")))
    assert row["bertscore"] == "0.97" and float(row["nli"]) == 0.9 and row["nli_min"] == "0.8"
