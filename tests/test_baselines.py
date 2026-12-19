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


def _tiny_mgcn(seed=0):
    import torch
    from llm_rerank.baselines.mgcn import MGCN
    g = torch.Generator().manual_seed(seed)
    U, I = 12, 20
    train = {u: sorted(set(torch.randint(1, I + 1, (5,), generator=g).tolist())) for u in range(1, U + 1)}
    e = torch.tensor([(u - 1, i - 1) for u, s in train.items() for i in s]).T
    v, t = torch.randn(I, 16, generator=g), torch.randn(I, 8, generator=g)
    return MGCN(U, I, e, v, t, dim=8, knn_k=3), train, U, I


def test_mgcn_graphs_follow_official_construction():
    import torch
    from llm_rerank.baselines.mgcn import knn_sym_graph, sym_norm_ui_adj
    x = torch.randn(10, 4)
    g = knn_sym_graph(x, k=3).to_dense()
    assert ((g != 0).sum(1) == 3).all()                         # exactly k directed edges per row (incl. self)
    assert (g.diagonal() > 0).all()                             # self-similarity is the top-1 neighbour
    adj, R = sym_norm_ui_adj(2, 3, torch.tensor([[0, 0, 1], [0, 1, 1]]))
    A = adj.to_dense()
    assert torch.allclose(A, A.t()) and (A.diagonal() == 0).all()  # symmetric, no self-loops
    assert torch.allclose(R.to_dense(), A[:2, 2:])              # R = user-item block of the normalised adjacency
    # user0 (deg 2) - item1 (deg 2): 1/sqrt(2*2)
    assert abs(float(R.to_dense()[0, 1]) - 0.5) < 1e-6


def test_mgcn_forward_loss_and_gradients():
    import torch
    m, train, U, I = _tiny_mgcn()
    us, it, side, content = m.forward()
    assert us.shape == (U, 8) and it.shape == (I, 8) and side.shape == content.shape == (U + I, 8)
    loss = m.bpr_loss(torch.tensor([0, 1, 2]), torch.tensor([3, 4, 5]), torch.tensor([6, 7, 8]))
    assert torch.isfinite(loss)
    loss.backward()
    for name in ("image_embedding.weight", "text_embedding.weight", "user_embedding.weight", "item_id_embedding.weight",
                 "query_common.0.weight", "gate_image_prefer.0.weight"):
        p = dict(m.named_parameters())[name]
        assert p.grad is not None and p.grad.abs().sum() > 0, name     # features are trainable, as in the official code
    assert m.all_scores(torch.tensor([0, 1])).shape == (2, I)


def test_mgcn_trains_with_shared_bpr_and_restores_best():
    import torch
    from llm_rerank.baselines.common import train_bpr
    m, train, U, I = _tiny_mgcn(1)
    val = {u: [next(i for i in range(1, I + 1) if i not in train[u])] for u in train}
    exclude = {u: set(train[u]) | set(val[u]) for u in train}
    info = train_bpr(m, train, val, I, exclude, 42, torch.device("cpu"), epochs=3, patience=5, batch_size=16,
                     log=lambda *_: None)
    assert 1 <= info["best_epoch"] <= 3 and len(info["log"]) == 3


def test_mgcn_loss_decreases_on_fixed_batch():
    import torch
    m, train, U, I = _tiny_mgcn(2)
    torch.manual_seed(0)
    u, p, n = torch.tensor([0, 1, 2, 3]), torch.tensor([1, 2, 3, 4]), torch.tensor([10, 11, 12, 13])
    opt = torch.optim.Adam(m.parameters(), lr=1e-2)
    first = None
    for _ in range(30):
        loss = m.bpr_loss(u, p, n)
        opt.zero_grad(); loss.backward(); opt.step()
        first = first if first is not None else loss.item()
    assert loss.item() < 0.8 * first


def test_val_recall_masks_history_items():
    import torch
    from llm_rerank.baselines.common import val_recall

    class Fixed(torch.nn.Module):          # scores item0 highest, then item1, ...
        def all_scores(self, users):
            return torch.arange(20, 0, -1, dtype=torch.float).repeat(len(users), 1)
    train = {1: list(range(1, 11))}       # items 1..10 = the 10 best-scored ones, all in the history
    assert val_recall(Fixed(), train, {1: [11]}, [1], torch.device("cpu")) == 1.0   # unmasked it would be 0
    assert val_recall(Fixed(), train, {1: [5]}, [1], torch.device("cpu")) == 0.0    # a history item never counts


def test_train_bpr_time_limit():
    import torch
    from llm_rerank.baselines.common import train_bpr
    m, train, U, I = _tiny_mgcn(3)
    val = {u: [next(i for i in range(1, I + 1) if i not in train[u])] for u in train}
    exclude = {u: set(train[u]) | set(val[u]) for u in train}
    info = train_bpr(m, train, val, I, exclude, 42, torch.device("cpu"), epochs=50, patience=50, batch_size=16,
                     log=lambda *_: None, max_seconds=0.0)
    assert info["timed_out"] and info["epochs_run"] == 1 and info["best_epoch"] == 1


def _vbpr_pair():
    import torch
    from llm_rerank.baselines.vbpr import VBPR, VBPRFull
    f = torch.randn(12, 6, generator=torch.Generator().manual_seed(0))
    out = []
    for cls in (VBPR, VBPRFull):
        torch.manual_seed(1)
        out.append(cls(5, 12, f, 4, 4))
    return out


def test_vbpr_full_starts_as_vbpr_and_adds_the_paper_biases():
    import torch
    old, full = _vbpr_pair()
    u = torch.arange(5)
    assert torch.equal(old.all_scores(u), full.all_scores(u))            # zero biases = old model, same init
    with torch.no_grad():
        full.item_bias.copy_(torch.arange(12.0))
        full.visual_bias.fill_(0.5)
    bias = torch.arange(12.0) + 0.5 * full.visual_features.sum(1)        # beta_i + beta'.f_i
    assert torch.allclose(full.all_scores(u), old.all_scores(u) + bias, atol=1e-5)
    i = torch.tensor([0, 3, 7, 11, 2])
    assert torch.allclose(full(u, i), full.all_scores(u)[u, i], atol=1e-5)


def test_vbpr_full_biases_get_gradient_and_regularisation():
    import torch
    _, full = _vbpr_pair()
    u, p, n = torch.tensor([0, 1]), torch.tensor([2, 3]), torch.tensor([4, 5])
    full.bpr_loss(u, p, n).backward()
    assert (full.item_bias.grad[[2, 3]] < 0).all() and (full.item_bias.grad[[4, 5]] > 0).all()
    assert full.visual_bias.grad.abs().sum() > 0
    with torch.no_grad():
        l0 = full.bpr_loss(u, p, n, 0.01) - full.bpr_loss(u, p, n, 0.0)
        full.item_bias[8] = 5.0                                           # item outside the batch: not regularised
        assert torch.allclose(full.bpr_loss(u, p, n, 0.01) - full.bpr_loss(u, p, n, 0.0), l0, atol=1e-5)
        full.visual_bias.fill_(1.0)
        l1 = full.bpr_loss(u, p, n, 0.01) - full.bpr_loss(u, p, n, 0.0)
        assert torch.allclose(l1 - l0, torch.tensor(0.01 * 6), atol=1e-4)
