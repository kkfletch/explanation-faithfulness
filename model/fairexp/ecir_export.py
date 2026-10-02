"""Export the frozen ECIR testbed from this reimplementation.

For one dataset: the locked seed-42 NCF and its JBF correction at a fixed lambda (default 0.5,
the paper's value, used on every dataset so the instrument is the same everywhere). Writes, for
every eligible held-out test pair, the correction's value at all 8 coalitions (bits PB, IB, DB),
the base score, the scaled features and the item context. This is exactly the file format the
ECIR testbed consumes (testbed/testbed/sample.py), so nothing downstream touches a model.

  python -m fairexp.ecir_export work/ml1m results/ml1m ../testbed/out/ml1m 0.5
"""
from __future__ import annotations

import hashlib
import itertools
import json
import sys
from pathlib import Path

import numpy as np

from . import jbf as J
from .experiments import Run

ITEM_NOUN = {"ml1m": ("movie", "genres"), "rtr": ("garment", "category"), "douban_book": ("book", "tags"),
             "douban_music": ("album", "tags"), "douban_movie": ("movie", "tags")}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def export(work: Path, results: Path, out: Path, lam=0.5, seed=42):
    out.mkdir(parents=True, exist_ok=True)
    run = Run(work, results)
    name = run.z["meta"]["name"]
    rhat = run.base_pred("NCF", seed)
    m = run.load_jbf("NCF", seed, lam)
    te = np.flatnonzero(run.te)
    X = run.X[te]
    x0 = run.X[run.tr].mean(0)                                   # training-mean reference (Sec. 3.3.1)
    items = run.z["items"].set_index("item").reindex(run.z["iids"])
    noun, gword = ITEM_NOUN[name]
    import pandas as pd
    df = pd.DataFrame({"user": run.z["uids"][run.u[te]], "item": run.z["iids"][run.i[te]], "rating": run.r[te],
                       "r_hat": rhat[te]})
    df["title"] = items["title"].values[run.i[te]]
    df["genres"] = items["genres"].fillna("").astype(str).values[run.i[te]]
    df["item_noun"], df["genre_word"] = noun, gword
    for bits in itertools.product([0, 1], repeat=3):
        XS = np.repeat(x0[None], len(X), axis=0)
        for on, g in zip(bits, ["PB", "IB", "DB"]):
            if on:
                XS[:, run.groups[g]] = X[:, run.groups[g]]
        df["v_" + "".join(map(str, bits))] = J.correction(m, XS)
    assert np.allclose(df["v_111"].values, J.correction(m, X), atol=1e-12)
    feats = run.z["meta"]["features"]
    for k, f in enumerate(feats):
        df[f] = X[:, k]
    df["lambda"] = lam
    df.to_csv(out / "coalitions.csv.gz", index=False)
    ck = run.ck
    meta = {"model": "base-model reimplementation (numpy): NCF seed 42 + JBF (Eqs. 14-18)", "dataset": name,
            "lambda": lam, "seed": seed, "x0": dict(zip(feats, map(float, x0))), "n_pairs": int(len(df)),
            "groups": run.groups, "item_noun": noun, "genre_word": gword,
            "checkpoints_sha256": {f.name: sha(f) for f in (ck / f"base_NCF_{seed}.npz", ck / f"jbf_NCF_{seed}_{lam:.1f}_full.npz")},
            "prepared_sha256": sha(work / "prepared.npz")}
    (out / "model_meta.json").write_text(json.dumps(meta, indent=2))
    return df


if __name__ == "__main__":
    d = export(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), float(sys.argv[4]) if len(sys.argv) > 4 else 0.5)
    print(len(d), "pairs exported")
