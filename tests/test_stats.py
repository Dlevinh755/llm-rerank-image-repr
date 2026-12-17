import numpy as np
from llm_rerank.stats import bootstrap_ci, paired_bootstrap, wilcoxon_p


def test_ci_contains_mean():
    x = np.random.default_rng(0).random(500)
    m, lo, hi = bootstrap_ci(x, 1000)
    assert lo < m < hi


def test_paired_identical_is_not_significant():
    x = np.random.default_rng(1).random(300)
    assert paired_bootstrap(x, x)["p_bootstrap"] == 1.0 and wilcoxon_p(x, x) == 1.0


def test_paired_detects_shift():
    x = np.random.default_rng(2).random(400)
    assert paired_bootstrap(x + 0.1, x)["p_bootstrap"] < 0.01 and wilcoxon_p(x + 0.1, x) < 0.01
