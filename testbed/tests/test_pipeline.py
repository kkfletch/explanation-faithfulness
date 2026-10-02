"""End-to-end checks on a built run directory (default out/ml1m).

Run: python -m tests.test_pipeline [run_dir]
"""
import hashlib
import itertools
import json
import shutil
import sys
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from testbed.attribution import grouped_shapley
from testbed.build_texts import CONDITIONS, DEPTHS
from testbed.sample import freeze

RUN = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("out/ml1m")
WORDS = {"brief": (12, 35), "medium": (36, 75), "detailed": (76, 150)}


def test_shapley_on_known_functions():
    rng = np.random.default_rng(0)
    rows = []
    for _ in range(50):
        a, b, c, ab = rng.normal(size=4)
        # v(S) = a*[PB] + b*[IB] + c*[DB] + ab*[PB and IB]: Shapley splits ab equally
        row = {"lambda": 0.5, "r_hat": 3.0, "a": a, "b": b, "c": c, "ab": ab}
        for bits in itertools.product([0, 1], repeat=3):
            row["v_" + "".join(map(str, bits))] = a * bits[0] + b * bits[1] + c * bits[2] + ab * bits[0] * bits[1]
        rows.append(row)
    d = grouped_shapley(pd.DataFrame(rows))
    assert np.allclose(d.e_PB, -0.5 * (d.a + d.ab / 2))
    assert np.allclose(d.e_IB, -0.5 * (d.b + d.ab / 2))
    assert np.allclose(d.e_DB, -0.5 * d.c)
    assert np.allclose(d.e_0, 0) and d.identity_error.abs().max() < 1e-12


def test_identity_on_run():
    d = grouped_shapley(pd.read_csv(RUN / "coalitions.csv.gz"))
    assert d.identity_error.abs().max() < 1e-9


def test_sample_is_frozen():
    orig = hashlib.sha256((RUN / "pairs.csv").read_bytes()).hexdigest()
    manifest = json.loads((RUN / "manifest.json").read_text())
    assert manifest["sha256"]["pairs.csv"] == orig
    with tempfile.TemporaryDirectory() as tmp:
        for f in ("coalitions.csv.gz", "model_meta.json"):
            shutil.copy(RUN / f, tmp)
        items = RUN / "items.csv.gz"
        freeze(Path(tmp), items if items.exists() else None)
        again = hashlib.sha256((Path(tmp) / "pairs.csv").read_bytes()).hexdigest()
    assert again == orig, "re-running the sampler changed the frozen sample"
    s = pd.read_csv(RUN / "pairs.csv")
    assert len(s) == 300 and s.pair_id.is_unique and not s.duplicated(["user", "item"]).any()


def _load():
    return [json.loads(l) for l in open(RUN / "texts.jsonl")]


def test_every_text_built_and_checked():
    R = _load()
    assert len(R) == 300 * len(DEPTHS) * len(CONDITIONS)
    assert all(r["edit"]["status"] == "ok" for r in R)
    assert all(r["extractor_check"] for r in R), "some text does not assert exactly its gold claims"


def test_word_ranges():
    for r in _load():
        if r["condition"] in ("C0", "C0p"):
            lo, hi = WORDS[r["depth"]]
            assert lo <= r["n_words"] <= hi, (r["text_id"], r["n_words"])


def test_faithful_verify_and_corruptions_do_not():
    for r in _load():
        f1 = r["oracle"]["f1"]
        if r["condition"] in ("C0", "C0p"):
            assert f1 == 1.0, r["text_id"]
        else:
            assert f1 < 1.0, r["text_id"]


def _key(c):
    return (c["type"], c.get("factor"), c.get("direction"), c.get("value"))


def test_each_corruption_changes_only_its_target():
    R = _load()
    base = {(r["pair_id"], r["depth"]): r["gold_claims"] for r in R if r["condition"] == "C0"}
    pairs = pd.read_csv(RUN / "pairs.csv").set_index("pair_id")
    for r in R:
        c0 = Counter(map(_key, base[(r["pair_id"], r["depth"])]))
        ck = Counter(map(_key, r["gold_claims"]))
        removed, added = c0 - ck, ck - c0
        top1 = pairs.loc[r["pair_id"], "top1"]
        cond = r["condition"]
        if cond == "C0p":
            assert not removed and not added
        elif cond in ("C1", "C2"):
            assert len(removed) == 1 and len(added) == 1
            (old,), (new,) = removed, added
            assert old[1] == new[1] == top1
            assert (old[2] != new[2]) == (cond == "C1") and (old[3] != new[3]) == (cond == "C2")
        elif cond == "C3":
            assert all(k[0] == "factor" for k in removed + added) and removed
            assert {k[1] for k in removed} <= {top1, pairs.loc[r["pair_id"], "top2"]}
        elif cond == "C4":
            assert not removed and len(added) == 1 and next(iter(added))[1] not in ("PB", "IB", "DB")
        elif cond == "C5":
            assert not added and list(removed) == [k for k in removed if k[1] == top1] and len(removed) == 1
        elif cond == "C6":
            assert {k[0] for k in removed} <= {"net", "score_to"} and "net" in {k[0] for k in removed}


if __name__ == "__main__":
    fns = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    for f in fns:
        f(); print("passed", f.__name__)
