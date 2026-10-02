"""Prepare a dataset once: split, bias features (input + reference), scaled arrays.

Writes work/<name>/prepared.npz and tables users.csv.gz, items.csv.gz, inter.csv.gz.
Only pairs whose user and item appear in training are kept ("training-known").
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from . import data, features

SPLIT_CODE = {"train": 0, "val": 1, "test": 2}


def prepare(name: str, raw: Path, work: Path):
    work.mkdir(parents=True, exist_ok=True)
    r, users, items = data.load(name, raw)
    demos = data.DEMOGRAPHICS[name]
    inter = data.temporal_split(r)
    counts_all = inter.split.value_counts().to_dict()
    tr = inter[inter.split == "train"]
    known = inter.user.isin(tr.user.unique()) & inter.item.isin(tr.item.unique())
    inter = inter[known].reset_index(drop=True)
    trm = (inter.split == "train").values
    raw_in = features.compute(inter, users, demos, **features.INPUT_PARAMS)
    raw_ref = features.compute(inter, users, demos, **features.REFERENCE_PARAMS)
    sc_in, sc_ref = features.fit_scaler(raw_in, trm), features.fit_scaler(raw_ref, trm)
    X, Xref = features.scale(raw_in, sc_in), features.scale(raw_ref, sc_ref)
    uids = np.sort(inter.user.unique()); iids = np.sort(tr.item.unique())
    uidx = np.searchsorted(uids, inter.user.values); iidx = np.searchsorted(iids, inter.item.values)
    np.savez_compressed(work / "prepared.npz", u=uidx, i=iidx, r=inter.rating.values.astype(float),
                        ts=inter.ts.values, split=inter.split.map(SPLIT_CODE).values, X=X, Xref=Xref,
                        uids=uids, iids=iids)
    users[users.user.isin(uids)].to_csv(work / "users.csv.gz", index=False)
    items[items.item.isin(iids)].to_csv(work / "items.csv.gz", index=False)
    meta = {"name": name, "demographics": demos, "features": features.feature_names(demos),
            "rows_by_split_before_filter": counts_all,
            "rows_by_split": inter.split.value_counts().to_dict(),
            "n_users": int(len(uids)), "n_train_items": int(len(iids)),
            "scaler_input": sc_in, "scaler_reference": sc_ref}
    (work / "meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps({k: meta[k] for k in ("rows_by_split_before_filter", "rows_by_split", "n_users", "n_train_items")}))


def load_prepared(work: Path):
    z = dict(np.load(work / "prepared.npz", allow_pickle=True))
    z["meta"] = json.loads((work / "meta.json").read_text())
    z["users"] = pd.read_csv(work / "users.csv.gz", dtype=str)
    z["items"] = pd.read_csv(work / "items.csv.gz")
    return z


if __name__ == "__main__":
    prepare(sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]))
