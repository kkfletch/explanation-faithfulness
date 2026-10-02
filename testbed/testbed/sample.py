"""Freeze the evaluation sample: 300 pairs per dataset, stratified, with guards that make
every scripted corruption a real, visible error.

Eligibility (all at 3-decimal display, tolerance 0.0005):
  |e_g| >= 0.001 for every factor  -> every stated direction and value is well defined
  |e_top| >= 0.010                 -> C2 (x2 or x0.5) moves the value by >= 0.005
  |e_second| >= 0.005              -> the second factor is worth stating at medium depth
  |e_top - e_second| >= 0.002      -> C3 (factor swap) changes at least one stated value
  |net| >= 0.005                   -> the net direction is well defined
Strata: top factor (PB, IB, DB) x sign of its contribution. Equal quotas; a stratum with
too few eligible pairs contributes all of them and the remainder is shared out.

Writes pairs.csv (the frozen sample) and manifest.json (hashes of inputs, outputs and code).
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .attribution import GROUP_ORDER, grouped_shapley

GUARDS = {"min_each": 0.001, "min_top": 0.010, "min_second": 0.005, "min_gap_top2": 0.002, "min_net": 0.005}
N_SAMPLE, SEED = 300, 2027


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def annotate(d: pd.DataFrame) -> pd.DataFrame:
    E = d[[f"e_{g}" for g in GROUP_ORDER]].values
    order = np.argsort(-np.abs(E), axis=1)
    d = d.copy()
    d["top1"] = np.array(GROUP_ORDER)[order[:, 0]]
    d["top2"] = np.array(GROUP_ORDER)[order[:, 1]]
    d["top3"] = np.array(GROUP_ORDER)[order[:, 2]]
    e1 = E[np.arange(len(E)), order[:, 0]]; e2 = E[np.arange(len(E)), order[:, 1]]
    d["stratum"] = d.top1 + np.where(e1 > 0, "+", "-")
    d["eligible"] = ((np.abs(E) >= GUARDS["min_each"]).all(1) & (np.abs(e1) >= GUARDS["min_top"])
                     & (np.abs(e2) >= GUARDS["min_second"]) & (np.abs(e1 - e2) >= GUARDS["min_gap_top2"])
                     & (d.net.abs() >= GUARDS["min_net"]))
    return d


def allocate(sizes: dict, total: int) -> dict:
    alloc, left, open_ = {s: 0 for s in sizes}, total, set(s for s, n in sizes.items() if n > 0)
    while left > 0 and open_:
        share = max(1, left // len(open_))
        for s in sorted(open_):
            take = min(share, sizes[s] - alloc[s], left)
            alloc[s] += take; left -= take
        open_ = {s for s in open_ if alloc[s] < sizes[s]}
    return alloc


def freeze(run_dir: Path, items_file: Path | None = None, n=N_SAMPLE, seed=SEED) -> pd.DataFrame:
    coal = run_dir / "coalitions.csv.gz"
    d = annotate(grouped_shapley(pd.read_csv(coal)))
    assert d.identity_error.abs().max() < 1e-9, "attribution identity failed"
    if items_file is not None and "title" not in d:
        d = d.merge(pd.read_csv(items_file)[["item", "title", "genres"]], on="item", how="left")
    pool = d[d.eligible]
    sizes = pool.stratum.value_counts().to_dict()
    alloc = allocate(sizes, n)
    rng = np.random.default_rng(seed)
    parts = []
    for s in sorted(alloc):
        cand = pool[pool.stratum == s].sort_values(["user", "item"])
        parts.append(cand.iloc[np.sort(rng.choice(len(cand), alloc[s], replace=False))])
    sample = pd.concat(parts).sort_values(["stratum", "user", "item"]).reset_index(drop=True)
    sample.insert(0, "pair_id", [f"p{k:03d}" for k in range(len(sample))])
    cols = ["pair_id", "user", "item", "title", "genres", "rating", "r_hat", "r_fair", "net",
            "e_PB", "e_IB", "e_DB", "e_0", "top1", "top2", "top3", "stratum"]
    rest = [c for c in sample.columns if c not in cols and c not in ("eligible", "identity_error")]
    sample = sample[[c for c in cols if c in sample] + rest]
    out = run_dir / "pairs.csv"
    sample.to_csv(out, index=False, float_format="%.10f")
    code = {p.name: sha256(p) for p in sorted(Path(__file__).parent.glob("*.py"))}
    manifest = {
        "frozen_on": pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds"),
        "seed": seed, "n": len(sample), "guards": GUARDS,
        "pool_size": int(len(d)), "eligible": int(d.eligible.sum()),
        "eligible_by_stratum": {k: int(v) for k, v in sorted(sizes.items())},
        "allocation": {k: int(v) for k, v in sorted(alloc.items())},
        "population_by_stratum": {k: int(v) for k, v in d.stratum.value_counts().sort_index().items()},
        "sha256": {"coalitions.csv.gz": sha256(coal), "pairs.csv": sha256(out)},
        "code_sha256": code,
        "model_meta": json.loads((run_dir / "model_meta.json").read_text()),
    }
    (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return sample


if __name__ == "__main__":
    import sys
    s = freeze(Path(sys.argv[1]), Path(sys.argv[2]) if len(sys.argv) > 2 else None)
    print(s.stratum.value_counts().sort_index().to_dict())
    print(json.dumps(json.loads((Path(sys.argv[1]) / "manifest.json").read_text())["eligible_by_stratum"]))
