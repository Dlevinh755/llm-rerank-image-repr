"""G1 + G2 checks on the real processed Beauty data (skipped if not built)."""
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from llm_rerank import candidates as C
from llm_rerank.metrics import metrics_from_ranks

D = Path(__file__).resolve().parents[1] / "data" / "processed" / "beauty"
pytestmark = pytest.mark.skipif(not (D / "candidates" / "test_random49.jsonl").exists(),
                                reason="run prepare_data + build_candidates first")


def _load():
    splits = {int(k): v for k, v in json.loads((D / "splits.json").read_text()).items()}
    return splits, json.loads((D / "items.json").read_text())


def test_g1_stats_match_table1():
    s = json.loads((D / "stats.json").read_text())
    assert (s["users"], s["items"], s["interactions"]) == (3773, 2142, 44750)
    assert s["items_without_image_url"] == 0


@pytest.mark.parametrize("name", ["train_candidates", "test_random49"])
def test_candidate_invariants(name):
    splits, items = _load()
    rows = C.read_jsonl(D / "candidates" / f"{name}.jsonl")
    assert len(rows) == len(splits) == 3773
    for r in rows:
        s = splits[r["user_id"]]
        seen = set(s["train"]) | set(s["val"]) | set(s["test"])
        c = r["candidates"]
        assert len(c) == 50 and len(set(c)) == 50
        assert c[r["target_pos"]] == r["target"]
        assert all(1 <= x <= len(items) for x in c)
        assert [x for x in c if x != r["target"]] and not (set(c) - {r["target"]}) & seen
        assert 3 <= len(r["history"]) <= 5
        assert r["target"] not in r["history"]
        if name == "test_random49":
            assert r["target"] == s["test"][0]
            assert r["history"] == (s["train"] + s["val"])[-5:]
        else:
            assert r["target"] == s["train"][-1]
            assert r["history"] == s["train"][:-1][-5:]


def test_target_position_uniform():
    rows = C.read_jsonl(D / "candidates" / "test_random49.jsonl")
    cnt = Counter(r["target_pos"] for r in rows)
    exp = len(rows) / 50
    chi2 = sum((cnt.get(p, 0) - exp) ** 2 / exp for p in range(50))
    assert chi2 < 85  # df=49, p~0.001 threshold ~85.4


def test_candidates_reproducible():
    splits, items = _load()
    a = C.build_test_random49(splits, len(items), 42)
    assert a == C.read_jsonl(D / "candidates" / "test_random49.jsonl")


def test_g2_random_and_oracle():
    rows = C.read_jsonl(D / "candidates" / "test_random49.jsonl")
    rng = np.random.default_rng(0)
    # random ranker: random permutation of the 50 candidates
    ranks = []
    for r in rows:
        perm = rng.permutation(50)
        ranks.append(int(np.where(perm == r["target_pos"])[0][0]))
    m = metrics_from_ranks(ranks)
    print("random:", m)
    assert abs(m["Recall@10"] - 0.20) < 0.02
    assert abs(m["Recall@1"] - 0.02) < 0.01
    o = metrics_from_ranks([0] * len(rows))
    assert o["Recall@1"] == o["NDCG@20"] == 1.0


@pytest.mark.skipif(not (D.parent / "sports" / "stats.json").exists(), reason="build Sports first")
def test_g1_sports_matches_table1():
    s = json.loads((D.parent / "sports" / "stats.json").read_text())
    assert (s["users"], s["items"], s["interactions"]) == (10217, 6077, 98210)
