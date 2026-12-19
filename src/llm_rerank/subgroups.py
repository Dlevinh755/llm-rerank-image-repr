"""Fixed user subgroups for the post hoc subgroup analysis (results/subgroups/PLAN.md).

Both variables come from the TRAIN split only; the cuts are the 1/3 and 2/3 quantiles over ALL test users of a dataset:
  popularity : number of train interactions of the user's held-out (test) item
  history    : number of train interactions of the user
Values are small integers, so whole values are kept together (low: x <= q1, mid: q1 < x <= q2, high: x > q2) and the
three groups are only roughly equal in size."""
from collections import Counter
from typing import Dict

import numpy as np

GROUPS = {"popularity": ("tail", "mid", "head"), "history": ("short", "medium", "long")}


def group_values(splits: Dict[int, dict], users) -> Dict[str, np.ndarray]:
    count = Counter(i for s in splits.values() for i in s["train"])
    return {"popularity": np.array([count[splits[u]["test"][0]] for u in users]),
            "history": np.array([len(splits[u]["train"]) for u in users])}


def cuts(x):
    """1/3 and 2/3 quantiles as observed values (inverted CDF, no interpolation)."""
    return tuple(int(q) for q in np.quantile(np.asarray(x), [1 / 3, 2 / 3], method="inverted_cdf"))


def assign(x, c) -> np.ndarray:
    """0 / 1 / 2 for x <= c[0], c[0] < x <= c[1], x > c[1]."""
    x = np.asarray(x)
    return (x > c[0]).astype(int) + (x > c[1]).astype(int)


def gain_contrast(d, mask, n_boot: int = 10000, seed: int = 42, chunk: int = 500) -> dict:
    """mean(d) inside the group minus mean(d) over all OTHER users; bootstrap resamples users separately in each part."""
    d, mask = np.round(np.asarray(d, float), 12), np.asarray(mask, bool)
    rng = np.random.default_rng(seed)
    means = []
    for part in (d[mask], d[~mask]):
        means.append(np.concatenate([part[rng.integers(0, len(part), size=(min(chunk, n_boot - s), len(part)))].mean(1)
                                     for s in range(0, n_boot, chunk)]))
    b = means[0] - means[1]
    p = min(1.0, max(2.0 / n_boot, 2 * min((b <= 0).mean(), (b >= 0).mean())))
    return {"diff": float(d[mask].mean() - d[~mask].mean()), "ci_lo": float(np.quantile(b, .025)),
            "ci_hi": float(np.quantile(b, .975)), "p_bootstrap": float(p)}
