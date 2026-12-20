"""Paper-faithful VIP5 variant: data construction (no leakage, official sampling counts), prompt encoding on the
real Beauty data, adapter placement / freezing. CPU only. Tokenizer / model tests need the VIP5 virtualenv and a
cached `t5-small` (skipped otherwise)."""
import json
import random
from pathlib import Path

import numpy as np
import pytest

from llm_rerank.baselines.vip5.paper_data import (EVAL_TEMPLATES, N_PER_GROUP, TRAIN_TEMPLATES, eval_prompt,
                                                  make_epoch_samples, render_list, seq_window)

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/processed/beauty"


def _splits():
    if not (DATA / "splits.json").exists():
        pytest.skip("processed Beauty data not present")
    return {int(k): v for k, v in json.loads((DATA / "splits.json").read_text()).items()}


def _pools(splits, n_items):
    allit = np.arange(1, n_items + 1)
    return {u: allit[~np.isin(allit, list(set(s["train"]) | set(s["val"]) | set(s["test"])))] for u, s in splits.items()}


def test_held_out_prompts_not_trained():
    assert "A-9" not in TRAIN_TEMPLATES["sequential"] and "B-8" not in TRAIN_TEMPLATES["direct"]
    assert EVAL_TEMPLATES == {"sequential": "A-3", "direct": "B-5"}


def test_seq_window_never_uses_val_or_test():
    splits = _splits()
    rng = random.Random(0)
    for u, s in splits.items():
        for _ in range(20):
            hist, tgt = seq_window(rng, s["train"], s["val"][0], s["test"][0])
            assert tgt in s["train"] and set(hist) <= set(s["train"]) and hist
            assert tgt != s["val"][0] and tgt != s["test"][0]


def test_epoch_samples_counts_negatives_and_no_leakage():
    splits = _splits()
    sub = {u: splits[u] for u in sorted(splits)[:300]}
    n_items = len(json.loads((DATA / "items.json").read_text(encoding="utf-8")))
    pools = _pools(sub, n_items)
    smp = make_epoch_samples(sub, pools, seed=1, epoch=0)
    assert len(smp) == 4 * N_PER_GROUP * len(sub)
    by_user = {}
    for text, imgs, tgt, task in smp:
        u = int(text.split("user_")[1].split()[0].rstrip(":,"))
        by_user.setdefault(u, []).append((imgs, tgt, task))
    for u, lst in by_user.items():
        s = sub[u]
        held = {s["val"][0], s["test"][0]}
        for imgs, tgt, task in lst:
            if tgt.isdigit():
                assert int(tgt) in s["train"], "open-ended targets come from training items only"
            assert not (held & set(imgs)), "validation / test item shown in a training prompt"
        lists = [imgs for imgs, tgt, task in lst if task == "direct" and len(imgs) > 1]
        assert len(lists) == N_PER_GROUP and all(len(c) == 100 and len(set(c)) == 100 for c in lists)


def test_render_list_every_item_has_placeholders():
    t = render_list([3, 14, 15], 2)
    assert t.count("<extra_id_0>") == 6 and t.startswith("3 <extra_id_0>")


tok_mod = pytest.importorskip("transformers")


@pytest.fixture(scope="module")
def tok():
    try:
        return tok_mod.T5TokenizerFast.from_pretrained("t5-small", local_files_only=True)
    except Exception:
        pytest.skip("t5-small not cached")


def test_all_prompts_fit_and_align(tok):
    """Every training sample of one epoch and every eval prompt (val + test, both tasks) encodes within 1024 tokens,
    with R placeholders per listed item and whole-word ids < 1024 (encode raises otherwise)."""
    from llm_rerank.baselines.vip5.paper_data import encode
    splits = _splits()
    n_items = len(json.loads((DATA / "items.json").read_text(encoding="utf-8")))
    lens = []
    for text, imgs, _, _ in make_epoch_samples(splits, _pools(splits, n_items), seed=2022, epoch=0):
        lens.append(len(encode(tok, text, imgs, 2, 1024)[0]))
    rows = [json.loads(l) for l in open(DATA / "candidates/test_random49.jsonl")]
    for r in rows:
        s = splits[r["user_id"]]
        for task in ("sequential", "direct"):
            t, im = eval_prompt(task, r["user_id"], s["train"] + s["val"], r["candidates"])
            lens.append(len(encode(tok, t, im, 2, 1024)[0]))
    assert max(lens) <= 1024


def test_all_prompts_fit_with_shuffled_ids(tok):
    """--shuffle-ids: same check with the permutation of the rerun (seed 42), first two epochs + every eval prompt."""
    from llm_rerank import candidates as C
    from llm_rerank.baselines.vip5.paper_data import encode, id_permutation, remap_rows, remap_splits
    n_items = len(json.loads((DATA / "items.json").read_text(encoding="utf-8")))
    perm, orig = id_permutation(n_items, 42), _splits()
    splits = remap_splits(orig, perm)
    lens = [len(encode(tok, text, imgs, 2, 1024)[0]) for e in (0, 1)
            for text, imgs, _, _ in make_epoch_samples(splits, _pools(splits, n_items), seed=2022, epoch=e)]
    rows = C.read_jsonl(DATA / "candidates/test_random49.jsonl") + C.build_val_random49(orig, n_items)
    for r in remap_rows(rows, perm):
        for task in ("sequential", "direct"):
            s = splits[r["user_id"]]
            t, im = eval_prompt(task, r["user_id"], s["train"] + s["val"], r["candidates"])
            lens.append(len(encode(tok, t, im, 2, 1024)[0]))
    print("longest prompt:", max(lens))
    assert max(lens) <= 1024


def test_adapters_and_freezing():
    pytest.importorskip("torch")
    try:
        tok_mod.T5Config.from_pretrained("t5-small", local_files_only=True)
    except Exception:
        pytest.skip("t5-small not cached")
    from llm_rerank.baselines.vip5.paper_model import build_vip5_paper
    m, info = build_vip5_paper("t5-small")
    assert info["trainable_groups"] == ["adapter", "layer_norm", "visual_embedding"]
    names = {n for n, p in m.named_parameters() if p.requires_grad}
    assert not any(n.startswith(("shared", "lm_head")) or "SelfAttention.q" in n or "whole_word" in n for n in names)
    # adapters after self-attn (enc+dec), FFN (enc+dec) and decoder cross-attention; one shared adapter per controller
    ctrl = [n for n, _ in m.named_modules() if n.endswith(("attn_adapter", "ff_adapter", "enc_attn_adapter"))]
    assert len(ctrl) == 6 * 2 + 6 * 3                # t5-small: 6 encoder blocks (2 each) + 6 decoder blocks (3 each)
    c = m.get_submodule(ctrl[0])
    assert c.adapters["sequential"] is c.adapters["direct"]
    assert c.adapters["direct"].down_sampler.out_features == 512 // 8


@pytest.mark.parametrize("patience,stop", [(None, 6), (3, 5)])
def test_early_stopping(tok, monkeypatch, patience, stop):
    """Best of both prompts peaks at epoch 2: patience 3 stops after epoch 5 and restores epoch 2; default runs all."""
    torch = pytest.importorskip("torch")
    from llm_rerank import candidates as C
    from llm_rerank.baselines.vip5 import paper_train as T
    from llm_rerank.baselines.vip5.paper_data import encode_target_texts
    from llm_rerank.baselines.vip5.paper_model import build_vip5_paper
    splits = _splits()
    splits = {u: splits[u] for u in sorted(splits)[:1]}
    n_items = len(json.loads((DATA / "items.json").read_text(encoding="utf-8")))
    torch.manual_seed(0)
    model, _ = build_vip5_paper("t5-small", 512, 2, 8, device=torch.device("cpu"))
    r10 = iter([.1, .2, .1, .5, .3, .3, .5, .4, .2, .2, .1, .1])          # (sequential, direct) per epoch
    states = []
    monkeypatch.setattr(T, "score_rows", lambda m, *a: states.append({k: v.clone() for k, v in m.state_dict().items()}))
    monkeypatch.setattr(T, "recall10", lambda *a: next(r10))
    info = T.train_vip5_paper(model, tok, splits, n_items, C.build_val_random49(splits, n_items), torch.zeros(n_items + 1, 512),
                              encode_target_texts(tok, [str(i) for i in range(n_items + 1)]), torch.device("cpu"),
                              epochs=6, batch_size=20, accum=1, patience=patience, log=lambda *_: None)
    assert len(info["log"]) == stop and (info["best_epoch"], info["best_task"]) == (2, "direct")
    assert ("stop_epoch" in info) == (patience is not None)
    if patience:
        assert info["stop_epoch"] == 5 and info["early_stopped"] is True
    assert all(torch.equal(v, states[3][k]) for k, v in model.state_dict().items())
