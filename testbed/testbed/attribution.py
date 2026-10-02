"""Exact grouped Shapley attribution (base paper, Eqs. 20-21) from the 8 coalition values.

Input columns: v_000 ... v_111, bit order (PB, IB, DB), lambda, r_hat.
Output adds: e_PB, e_IB, e_DB, e_0, r_fair, net, identity_error.
  phi_g = sum_{S in G\\{g}} |S|!(3-|S|-1)!/3! [v(S u {g}) - v(S)]
  e_g   = -lambda * phi_g,  e_0 = -lambda * v(empty),  r_fair - r_hat = e_0 + sum_g e_g
"""
from __future__ import annotations

import itertools
from math import factorial

import numpy as np
import pandas as pd

GROUP_ORDER = ["PB", "IB", "DB"]


def _col(bits):
    return "v_" + "".join(str(b) for b in bits)


def grouped_shapley(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    n = 3
    for gi, g in enumerate(GROUP_ORDER):
        phi = np.zeros(len(df))
        others = [j for j in range(n) if j != gi]
        for size in range(n):
            w = factorial(size) * factorial(n - size - 1) / factorial(n)
            for S in itertools.combinations(others, size):
                without = [1 if j in S else 0 for j in range(n)]
                with_g = list(without); with_g[gi] = 1
                phi += w * (df[_col(with_g)].values - df[_col(without)].values)
        out[f"e_{g}"] = -df["lambda"].values * phi
    out["e_0"] = -df["lambda"].values * df["v_000"].values
    out["r_fair"] = df["r_hat"].values - df["lambda"].values * df["v_111"].values
    out["net"] = out["r_fair"] - out["r_hat"]
    out["identity_error"] = out["net"] - (out["e_0"] + out[[f"e_{g}" for g in GROUP_ORDER]].sum(1))
    return out
