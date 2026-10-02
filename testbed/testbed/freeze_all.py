"""Cross-dataset freeze record, combined hand-check sheet and oracle-score table.

  python -m testbed.freeze_all out ml1m rtr douban_book douban_music douban_movie

Writes out/TESTBED_MANIFEST.json (hashes of every frozen file per dataset + provenance),
out/hand_check_60.csv (2 texts per corruption per dataset, blank y/n columns) and
out/oracle_statement_f1.csv (expected Statement-F1 per dataset, condition and depth, strict
and lenient) - the numbers an ideal extractor must reproduce.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from .build_texts import CONDITIONS


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main(root: Path, datasets):
    man = {"frozen_on": pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds"), "datasets": {}}
    sheets, oracle = [], []
    for d in datasets:
        run = root / d
        m = json.loads((run / "manifest.json").read_text())
        man["datasets"][d] = {
            "model": m["model_meta"]["model"], "lambda": m["model_meta"]["lambda"], "seed": m["model_meta"].get("seed"),
            "n_pool": m["pool_size"], "n_eligible": m["eligible"], "allocation": m["allocation"],
            "population_by_stratum": m["population_by_stratum"],
            "sha256": {f: sha(run / f) for f in ("coalitions.csv.gz", "model_meta.json", "pairs.csv", "texts.jsonl")},
            "model_checkpoints_sha256": m["model_meta"].get("checkpoints_sha256", {})}
        s = pd.read_csv(run / "texts_summary.csv")
        g = s.groupby(["condition", "depth"]).agg(strict=("oracle_f1", "mean"), lenient=("oracle_f1_lenient", "mean")).reset_index()
        g.insert(0, "dataset", d)
        oracle.append(g)
        h = pd.read_csv(run / "hand_check_50.csv")
        rng = np.random.default_rng(11)
        for cond in CONDITIONS[2:]:
            part = h[h.condition == cond]
            sheets.append(part.iloc[rng.choice(len(part), min(2, len(part)), replace=False)].assign(dataset=d))
    (root / "TESTBED_MANIFEST.json").write_text(json.dumps(man, indent=2, ensure_ascii=False))
    hc = pd.concat(sheets)
    hc = hc[["dataset"] + [c for c in hc.columns if c != "dataset"]]
    hc.to_csv(root / "hand_check_60.csv", index=False)
    o = pd.concat(oracle)
    o.to_csv(root / "oracle_statement_f1.csv", index=False)
    piv = o[o.depth == "medium"].pivot_table(index="condition", columns="dataset", values="strict").reindex(CONDITIONS)
    print(piv.round(3).to_string())


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2:])
