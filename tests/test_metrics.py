import math
import random
from llm_rerank.metrics import (recall_at_k, ndcg_at_k, hit_at_k, metrics_from_ranks,
                          per_user_metrics)


def test_single_target_agrees_with_ported_functions():
    rng = random.Random(0)
    for _ in range(200):
        ranked = list(range(50)); rng.shuffle(ranked)
        tgt = rng.randrange(50)
        rank = ranked.index(tgt)
        pu = per_user_metrics([rank])
        for k in (1, 5, 10, 20):
            assert pu[f"Recall@{k}"][0] == recall_at_k(ranked, [tgt], k)
            assert pu[f"Hit@{k}"][0] == hit_at_k(ranked, [tgt], k)
            assert math.isclose(pu[f"NDCG@{k}"][0], ndcg_at_k(ranked, [tgt], k))


def test_mrr():
    assert per_user_metrics([0, 1, 49, -1, None])["MRR"] == [1.0, 0.5, 1 / 50, 0.0, 0.0]


def test_miss_counts_as_zero():
    m = metrics_from_ranks([None, -1])
    assert all(v == 0.0 for v in m.values())


def test_oracle_is_one():
    m = metrics_from_ranks([0] * 10)
    assert all(v == 1.0 for v in m.values())
