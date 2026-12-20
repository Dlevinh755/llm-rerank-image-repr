import itertools
import json
from math import log2

import numpy as np
import pytest

from llm_rerank.metrics import per_user_metrics
from llm_rerank.score import rank_of_target
from llm_rerank.stats import paired_bootstrap, wilcoxon_p
from llm_rerank.ties import add_holm, holm, load_tie_run, make_run, paired_test, subset, tie_counts, tie_metrics

KS = (1, 5, 10, 20)


def test_counts_and_absent_target():
    b, t = tie_counts([[3, 2, 2, 1], [1, 1, 1, 1], [4, 3, 2, 1]], [1, 2, -1])
    assert b.tolist() == [1, 0, -1] and t.tolist() == [1, 3, 0]


def test_expected_equals_brute_force_over_all_tie_orders():
    """All permutations of the tied block, ranked with the OLD metric code, averaged."""
    s = np.array([5, 3, 3, 3, 3, 1.0])
    ks = (1, 2, 3, 4, 5)
    ranks = []
    for perm in itertools.permutations(range(6)):
        x = s[list(perm)]
        ranks.append(rank_of_target(x, perm.index(2)))
    old = per_user_metrics(ranks, ks)
    new = tie_metrics(*tie_counts([s], [2]), ks=ks)
    for k in ks:
        for m in ("Recall", "NDCG"):
            assert new[f"{m}@{k}"][0] == pytest.approx(np.mean(old[f"{m}@{k}"]), abs=1e-12)
    assert new["MRR"][0] == pytest.approx(np.mean(old["MRR"]), abs=1e-12)


def test_matches_definition_for_every_b_t():
    for b in range(50):
        for t in range(50 - b):
            e = tie_metrics([b], [t])
            assert e["MRR"][0] == pytest.approx(sum(1 / x for x in range(b + 1, b + t + 2)) / (t + 1))
            for k in KS:
                r = range(b + 1, b + t + 2)
                assert e[f"Recall@{k}"][0] == pytest.approx(sum(x <= k for x in r) / (t + 1))
                assert e[f"NDCG@{k}"][0] == pytest.approx(sum(1 / log2(x + 1) for x in r if x <= k) / (t + 1))


def test_without_ties_all_kinds_equal_old_metrics():
    rng = np.random.default_rng(0)
    S, pos = rng.permuted(np.tile(np.arange(50.0), (200, 1)), axis=1), rng.integers(-1, 50, 200)
    old = per_user_metrics([rank_of_target(s, p) for s, p in zip(S, pos)])
    for kind, pu in make_run(range(200), S, pos)["pu"].items():
        for m, v in pu.items():
            assert np.allclose(v, old[m]), (kind, m)


def test_bounds_bracket_expected_and_miss_is_zero():
    rng = np.random.default_rng(1)
    pu = make_run(range(300), rng.integers(0, 8, (300, 50)), rng.integers(-1, 50, 300))["pu"]
    for m in pu["expected"]:
        assert (pu["pessimistic"][m] <= pu["expected"][m] + 1e-12).all()
        assert (pu["expected"][m] <= pu["optimistic"][m] + 1e-12).all()
    assert all(tie_metrics([-1], [0], k)[m][0] == 0 for k in ("expected", "pessimistic", "optimistic") for m in pu["expected"])


def test_holm_known_values_and_order():
    assert holm([0.01, 0.04, 0.03, 0.005]) == pytest.approx([0.03, 0.06, 0.06, 0.02])
    assert holm([0.9, 0.8]) == pytest.approx([1.0, 1.0])
    rows = add_holm([{"p_bootstrap": .01, "p_wilcoxon": .2}, {"p_bootstrap": .02, "p_wilcoxon": .01}])
    assert [r["p_bootstrap_holm"] for r in rows] == pytest.approx([.02, .02])


def test_paired_test_reproduces_the_old_tests():
    rng = np.random.default_rng(3)
    a = rng.integers(0, 5, 400) / 4
    b = np.where(rng.random(400) < .6, a, rng.integers(0, 5, 400) / 4)
    new, old = paired_test(a, b, 2000, seed=42, chunk=333), paired_bootstrap(a, b, 2000, seed=42)
    for k in ("diff", "ci_lo", "ci_hi", "p_bootstrap"):
        assert new[k] == pytest.approx(old[k], abs=1e-12)
    assert new["p_wilcoxon"] == pytest.approx(wilcoxon_p(a, b))
    same = paired_test(a, a, 100)
    assert same["p_bootstrap"] == 1.0 and same["p_wilcoxon"] == 1.0


def test_load_run_sorts_users_and_rejects_partial_scores(tmp_path):
    rows = [{"user_id": u, "candidates": [1, 2, 3], "scores": [2.0, 2.0, 1.0], "target_pos": u - 1, "rank": u - 1} for u in (3, 1, 2)]
    (tmp_path / "rankings.jsonl").write_text("\n".join(map(json.dumps, rows)))
    r = load_tie_run(tmp_path)
    assert r["users"] == [1, 2, 3] and r["t"].tolist() == [1, 1, 0] and r["b"].tolist() == [0, 0, 2]
    assert subset(r, np.array([True, False, True]))["users"] == [1, 3]
    rows[0]["scores"] = [1.0]
    (tmp_path / "rankings.jsonl").write_text("\n".join(map(json.dumps, rows)))
    with pytest.raises(ValueError):
        load_tie_run(tmp_path)


def test_rrf_mid_ranks_and_fusion():
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from compare_e5_lrurec import mid_ranks, rrf
    assert mid_ranks([[3, 1, 3, 0]]).tolist() == [[1.5, 3, 1.5, 4]]
    s = rrf([[4, 3, 2, 1]], [[1, 2, 2, 4]], k=60)[0]
    assert s == pytest.approx([1 / 61 + 1 / 64, 1 / 62 + 1 / 62.5, 1 / 63 + 1 / 62.5, 1 / 64 + 1 / 61], abs=1e-11)
    assert s[0] == s[3]                                        # symmetric ranks stay an exact tie
