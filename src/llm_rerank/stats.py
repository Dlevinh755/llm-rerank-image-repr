"""Bootstrap CI (by user), paired bootstrap and Wilcoxon between two runs."""
from typing import Dict, Sequence

import numpy as np
from scipy import stats as sst


def bootstrap_ci(x: Sequence[float], n_boot: int = 1000, alpha: float = 0.05, seed: int = 0):
    """Percentile CI of the mean, resampling users with replacement."""
    x = np.asarray(x, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(n_boot, len(x)))
    means = x[idx].mean(axis=1)
    return float(x.mean()), float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def paired_bootstrap(a: Sequence[float], b: Sequence[float], n_boot: int = 10000, seed: int = 0) -> Dict[str, float]:
    """Compare mean(a) - mean(b) over the SAME users. Two-sided p = 2*min(P(d<=0), P(d>=0))
    from the bootstrap distribution of the mean difference."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    assert a.shape == b.shape, "paired test needs the same users in the same order"
    d = a - b
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    dm = d[idx].mean(axis=1)
    p = 2 * min((dm <= 0).mean(), (dm >= 0).mean())
    return {"diff": float(d.mean()), "ci_lo": float(np.quantile(dm, 0.025)),
            "ci_hi": float(np.quantile(dm, 0.975)), "p_bootstrap": float(min(1.0, p))}


def wilcoxon_p(a: Sequence[float], b: Sequence[float]) -> float:
    d = np.asarray(a, float) - np.asarray(b, float)
    if np.allclose(d, 0):
        return 1.0
    return float(sst.wilcoxon(d, zero_method="wilcox", alternative="two-sided").pvalue)
