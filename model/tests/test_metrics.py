"""Unit tests for evaluation measures and the explanation pipeline, on hand-computable cases."""
import itertools

import numpy as np

from fairexp import metrics as M
from fairexp.dcor import dcor2
from fairexp.explain import pipeline as P
from fairexp.explain.claims import score


def test_ndcg_perfect_and_reversed():
    u = np.array([0, 0, 0, 1, 1]); r = np.array([5., 3., 1., 4., 2.])
    assert abs(M.ndcg10(u, r, r) - 1) < 1e-12
    rev = M.ndcg10(u, r, -r)
    # user 0 reversed: DCG = 1/log2(2) + 7/log2(3) + 31/log2(4); IDCG = 31 + 7/log2(3) + 1/2
    d0 = (1 + 7 / np.log2(3) + 31 / 2) / (31 + 7 / np.log2(3) + 0.5)
    d1 = (3 + 15 / np.log2(3)) / (15 + 3 / np.log2(3))
    assert abs(rev - (d0 + d1) / 2) < 1e-12


def test_top10_and_gini():
    assert M.gini([1, 1, 1, 1]) == 0.0
    assert abs(M.gini([0, 0, 0, 4]) - 0.75) < 1e-12
    u = np.repeat(np.arange(3), 12); i = np.tile(np.arange(12), 3); s = -i.astype(float)
    idx, uo, rank = M.top10(u, i, s)
    assert len(idx) == 30 and set(i[idx]) == set(range(10))


def test_ild_jaccard():
    G = np.array([[1, 0, 0], [1, 1, 0], [0, 0, 1]], bool)
    u = np.zeros(3, int); i = np.arange(3); s = np.array([3., 2., 1.])
    # pairs: (0,1) J=1/2 -> 0.5; (0,2) -> 1; (1,2) -> 1  => mean 2.5/3
    assert abs(M.ild(u, i, s, G) - 2.5 / 3) < 1e-12


def test_group_summary_and_gaps():
    u = np.array([0, 0, 1, 1, 1]); s = np.array([1., 3., 4., 4., 4.])
    attrs = {"g": np.array(["a", "b"])}
    gs = M.group_summary(u, s, attrs)
    assert gs["per_attribute"]["g"]["means"] == {"a": 2.0, "b": 4.0}
    assert abs(gs["group_score"] - 3.0) < 1e-12 and abs(gs["score_gap"] - 2.0) < 1e-12
    y = np.array([1., 1., 1., 1., 1.])
    assert M.mae_gaps(u, y, s, attrs, min_rows=2) == {"g": 2.0}
    assert M.mae_gaps(u, y, s, attrs, min_rows=3) == {"g": None}


def test_dcor_properties():
    rng = np.random.default_rng(0)
    x = rng.normal(size=400)
    assert abs(dcor2(x, 3 * x + 1) - 1) < 1e-9
    assert dcor2(x, rng.normal(size=400)) < 0.02


def test_shapley_identity_and_symmetry():
    rng = np.random.default_rng(1)
    n = 50
    coef = rng.normal(size=(4, n))
    v = {b: coef[0] * b[0] + coef[1] * b[1] + coef[2] * b[2] + coef[3] * b[0] * b[2] for b in itertools.product([0, 1], repeat=3)}
    E = P.grouped_shapley(v, 0.5)
    total = E["e_0"] + E["e_PB"] + E["e_IB"] + E["e_DB"]
    assert np.allclose(total, -0.5 * v[(1, 1, 1)])
    assert np.allclose(E["e_PB"], -0.5 * (coef[0] + coef[3] / 2)) and np.allclose(E["e_DB"], -0.5 * (coef[2] + coef[3] / 2))


def _ev():
    return {"title": "Test Movie (1999)", "genres": "Drama", "r_hat": 3.2, "e_PB": -0.08, "e_IB": 0.02,
            "e_DB": 0.20, "e_0": 0.01, "r_fair": 3.35}


def test_template_faithful_and_baa():
    ev = _ev()
    for d in ("brief", "medium", "detailed"):
        t = P.TemplateGenerator().generate(ev, d)
        res = P.evaluate([ev], [t], d, P.RuleExtractor())
        assert res["Statement-F1"] == 1.0
        assert res["BAA"] == (0.5 if d == "brief" else 1.0)


def test_strict_vs_lenient_coverage():
    pair = P.order_factors(_ev())
    claims = [{"type": "factor", "factor": "DB", "direction": 1, "value": 0.40},   # right sign, wrong size
              {"type": "factor", "factor": "PB", "direction": -1, "value": 0.08},
              {"type": "net", "direction": 1, "value": 0.15}]
    strict, lenient = score(claims, pair, "medium", "strict"), score(claims, pair, "medium", "lenient")
    assert strict["recall"] == 2 / 3 and lenient["recall"] == 1.0 and strict["precision"] == lenient["precision"] == 2 / 3


def test_evidence_controls_keep_identity():
    evs = [dict(_ev(), e_DB=0.1 * k) for k in range(5)]
    for ev in evs:
        ev["r_fair"] = ev["r_hat"] + ev["e_0"] + ev["e_PB"] + ev["e_IB"] + ev["e_DB"]
    for kind in ("cohort", "noise", "shuffle"):
        for e in P.corrupt_evidence(evs, kind):
            assert abs(e["r_fair"] - e["r_hat"] - (e["e_0"] + e["e_PB"] + e["e_IB"] + e["e_DB"])) < 1e-12


def test_distinct2_and_flesch():
    assert P.distinct2(["a b a b"]) == 2 / 3
    assert 60 < P.flesch("The cat sat on the mat.") <= 121


if __name__ == "__main__":
    for k, fn in list(globals().items()):
        if k.startswith("test_"):
            fn(); print("passed", k)
