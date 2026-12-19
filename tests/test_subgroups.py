import sys
from pathlib import Path

import numpy as np
import pytest

from llm_rerank.subgroups import assign, cuts, gain_contrast, group_values

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


def test_values_use_train_only():
    splits = {1: {"train": [1, 2, 3], "val": [4], "test": [2]}, 2: {"train": [2, 5], "val": [4], "test": [4]},
              3: {"train": [2, 1, 5, 6], "val": [4], "test": [1]}}
    v = group_values(splits, [3, 1, 2])
    assert v["popularity"].tolist() == [2, 3, 0]              # item 4 is only in val/test -> 0
    assert v["history"].tolist() == [4, 3, 2]


def test_cuts_and_assignment_partition_and_keep_equal_values_together():
    x = np.array([4] * 5 + [5] * 2 + [6, 7] + [9] * 3)
    c = cuts(x)
    g = assign(x, c)
    assert c == (4, 6) and np.bincount(g).tolist() == [5, 3, 4]
    assert all(len(set(g[x == v])) == 1 for v in set(x))
    assert np.bincount(assign(np.arange(9), cuts(np.arange(9)))).tolist() == [3, 3, 3]


def test_gain_contrast():
    rng = np.random.default_rng(0)
    d, mask = rng.normal(0, .1, 600), np.arange(600) < 200
    r = gain_contrast(d + .1 * mask, mask, 2000)
    assert r["ci_lo"] < .1 < r["ci_hi"] and r["p_bootstrap"] == pytest.approx(2 / 2000)
    assert gain_contrast(np.zeros(50), np.arange(50) < 10, 100)["p_bootstrap"] == 1.0


def test_family_sizes_are_enforced_and_verdict_needs_both_tests():
    import analyze_subgroups as A
    rows = [{"family": f, "metric": m, "p_bootstrap": .0002, "p_wilcoxon": 1e-9, "vs_rest_p_bootstrap": 1.0, "diff": -1.0}
            for f, n in A.FAMILY_SIZE.items() for m in A.METRICS for _ in range(n)]
    rows[0]["p_wilcoxon"] = .9
    rows[1].update(p_wilcoxon=.9, p_bootstrap=.9)
    A.correct(rows)
    assert [r["verdict"] for r in rows[:3]] == ["inconsistent", "ns", "lower"]
    with pytest.raises(AssertionError):
        A.correct(rows[1:])
