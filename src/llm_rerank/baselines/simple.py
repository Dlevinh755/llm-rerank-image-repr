"""Zero-parameter baselines scored on the fixed candidate files."""
from collections import Counter
from typing import Dict, List

import numpy as np


def random_scores(rows: List[dict], seed: int) -> List[np.ndarray]:
    return [np.random.default_rng([seed, 7, r["user_id"]]).random(len(r["candidates"])) for r in rows]


def popularity_scores(rows: List[dict], train_seqs: Dict[int, List[int]]) -> List[np.ndarray]:
    """Item popularity = number of TRAIN interactions. Ties are broken by the (already random)
    candidate order via a stable sort in rank_of_target."""
    cnt = Counter(it for s in train_seqs.values() for it in s)
    return [np.asarray([cnt.get(c, 0) for c in r["candidates"]], dtype=float) for r in rows]
