import numpy as np
import torch

from llm_rerank.baselines.common import make_pairs, sample_negatives
from llm_rerank.baselines.mmgcn import MMGCN
from llm_rerank.baselines.simple import popularity_scores, random_scores
from llm_rerank.baselines.vbpr import VBPR
from llm_rerank.score import rank_of_target


def toy_rows():
    return [{"user_id": u, "candidates": list(range(1, 51)), "target_pos": (u * 7) % 50} for u in range(1, 41)]


def test_random_is_reproducible_and_near_chance():
    rows = toy_rows()
    a, b = random_scores(rows, 42), random_scores(rows, 42)
    assert all(np.array_equal(x, y) for x, y in zip(a, b))
    r = [rank_of_target(s, x["target_pos"]) for s, x in zip(random_scores(toy_rows() * 25, 1), toy_rows() * 25)]
    assert abs(np.mean([k < 10 for k in r]) - 0.2) < 0.06


def test_popularity_uses_train_counts_only():
    rows = [{"user_id": 1, "candidates": [1, 2, 3], "target_pos": 0}]
    sc = popularity_scores(rows, {1: [1, 1, 2], 2: [1]})
    assert list(sc[0]) == [3.0, 1.0, 0.0]


def test_negatives_never_in_user_set():
    rng = np.random.default_rng(0)
    ex = {1: {1, 2, 3}, 2: {5}}
    users = np.array([1, 2] * 200)
    neg = sample_negatives(rng, users, 6, ex)
    assert all(int(n) not in ex[int(u)] for u, n in zip(users, neg))


def test_vbpr_and_mmgcn_shapes_and_trainable_params():
    U, I, D = 6, 9, 5
    vis = torch.randn(I, D)
    v = VBPR(U, I, vis, 8, 8)
    u, p, n = torch.tensor([0, 1]), torch.tensor([2, 3]), torch.tensor([4, 5])
    assert v.all_scores(u).shape == (2, I)
    v.bpr_loss(u, p, n, 0.01).backward()
    edges = torch.tensor([[0, 1, 2, 3], [0, 1, 2, 3]])
    m = MMGCN(U, I, edges, torch.randn(I, D), torch.randn(I, D), 8)
    names = {k for k, _ in m.named_parameters()}
    assert "id_embedding" in names and "v_gcn.preference" in names and "t_gcn.preference" in names   # registered (old repo: not)
    m.bpr_loss(u, p, n, 1e-4).backward()
    assert m.id_embedding.grad is not None and m.v_gcn.preference.grad is not None
    assert m.all_scores(u).shape == (2, I)


def test_lrurec_checkpoint_roundtrip(tmp_path):
    import torch
    from llm_rerank.retrieval.lrurec import LRURecRetriever
    rng = torch.Generator().manual_seed(0)
    n_items = 30
    train = {u: torch.randint(1, n_items + 1, (6,), generator=rng).tolist() for u in range(1, 21)}
    val = {u: [int(torch.randint(1, n_items + 1, (1,), generator=rng))] for u in range(1, 21)}
    r = LRURecRetriever(num_epochs=2, patience=5, batch_size=8, hidden_units=16, num_blocks=1, device="cpu")
    r.fit(train, val, n_items)
    r.save(tmp_path / "m.pt", "fp1")
    r2 = LRURecRetriever.load(tmp_path / "m.pt", "fp1", device="cpu")
    assert r2.best_epoch == r.best_epoch and r2.hidden_units == 16
    seqs = {u: train[u] + val[u] for u in train}
    cands = {u: list(range(1, 11)) for u in train}
    a, b = r.score_candidates(seqs, cands), r2.score_candidates(seqs, cands)
    assert all((abs(a[u] - b[u]) < 1e-5).all() for u in train)
    import pytest
    with pytest.raises(ValueError):
        LRURecRetriever.load(tmp_path / "m.pt", "other", device="cpu")
