"""Ranking metrics. recall/ndcg/hit ported from old repo evaluation/metrics.py (logic unchanged).
Torch-only batch helper dropped (not needed); `metrics_from_ranks` added for the
single-target setting used here (one ground-truth item per user, 50 candidates)."""
from math import log2
from typing import Dict, Iterable, List, Sequence

KS = (1, 5, 10, 20)


def recall_at_k(recommended: List[int], ground_truth: Iterable[int], k: int) -> float:
    if k <= 0:
        return 0.0
    gt = set(ground_truth)
    if not gt:
        return 0.0
    return len(gt.intersection(recommended[:k])) / float(len(gt))


def ndcg_at_k(recommended: List[int], ground_truth: Iterable[int], k: int) -> float:
    if k <= 0:
        return 0.0
    gt = set(ground_truth)
    if not gt:
        return 0.0
    dcg = 0.0
    for idx, item_id in enumerate(recommended[:k]):
        if item_id in gt:
            dcg += 1.0 / log2(idx + 2.0)
    idcg = sum(1.0 / log2(i + 2.0) for i in range(min(len(gt), k)))
    return dcg / idcg if idcg else 0.0


def hit_at_k(recommended: List[int], ground_truth: Iterable[int], k: int) -> float:
    if k <= 0:
        return 0.0
    gt = set(ground_truth)
    if not gt:
        return 0.0
    return 1.0 if gt.intersection(recommended[:k]) else 0.0


def per_user_metrics(ranks: Sequence[int], ks: Sequence[int] = KS) -> Dict[str, List[float]]:
    """ranks: 0-based position of the target in the ranked list (None/-1 = missed,
    i.e. target absent from the candidate list). Returns per-user metric vectors.
    With one target: Recall@k == Hit@k, NDCG@k = 1/log2(rank+2) if rank < k, MRR = 1/(rank+1) over the whole list (no cut-off)."""
    out: Dict[str, List[float]] = {"MRR": [1.0 / (r + 1.0) if (r is not None and r >= 0) else 0.0 for r in ranks]}
    for k in ks:
        hit = [1.0 if (r is not None and 0 <= r < k) else 0.0 for r in ranks]
        out[f"Recall@{k}"] = hit
        out[f"Hit@{k}"] = list(hit)
        out[f"NDCG@{k}"] = [
            (1.0 / log2(r + 2.0)) if (r is not None and 0 <= r < k) else 0.0 for r in ranks
        ]
    return out


def metrics_from_ranks(ranks: Sequence[int], ks: Sequence[int] = KS) -> Dict[str, float]:
    pu = per_user_metrics(ranks, ks)
    n = max(1, len(ranks))
    return {name: sum(v) / n for name, v in pu.items()}
