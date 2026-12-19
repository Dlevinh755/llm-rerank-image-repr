"""CPU tests of the convergence option (val_each_epoch): tiny random Qwen3, no download."""

import json

import numpy as np
import pytest
import torch

from llm_rerank import candidates as C, convergence
from llm_rerank.config import RunCfg, TrainCfg, dump_config, load_config
from llm_rerank.prompt import PromptCfg
from llm_rerank.ties import load_tie_run
from llm_rerank.train import train_lora

LAB = list(range(3, 53))


class Tok:
    pad_token_id, eos_token_id = 0, 1


def tiny():
    from transformers import Qwen3Config, Qwen3ForCausalLM
    torch.manual_seed(0)
    return Qwen3ForCausalLM(Qwen3Config(vocab_size=80, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                                        num_attention_heads=2, num_key_value_heads=2, head_dim=16))


def examples(n=20):
    rng = np.random.default_rng(0)
    return [{"user_id": i + 1, "ids": rng.integers(2, 80, size=int(rng.integers(5, 12))).tolist(), "n_cand": 50,
             "label_id": LAB[i % 50]} for i in range(n)]


def tcfg(epochs):
    return TrainCfg(epochs=epochs, batch_size=8, micro_batch_size=4, warmup_steps=1, gradient_checkpointing=False)


def train(epochs, **kw):
    torch.manual_seed(42)
    m, st = train_lora(tiny(), Tok(), examples(), tcfg(epochs), 42, "cpu", log=lambda *_: None, **kw)
    return {k: v.detach().clone() for k, v in m.named_parameters() if "lora_" in k}, st


def test_hooks_do_not_change_training_and_default_is_off():
    assert RunCfg().val_each_epoch is False and TrainCfg().epochs == 1
    ref, st = train(2)
    seen, steps = [], []

    def hook(ep, model):
        model.eval(); seen.append(ep)
        with torch.no_grad():
            model(input_ids=torch.tensor([[5, 6, 7]]))
    got, st2 = train(2, on_epoch_end=hook, on_step=lambda *a: steps.append(a))
    assert st["losses"] == st2["losses"] and all(torch.equal(ref[k], got[k]) for k in ref)
    assert seen == [1, 2] and [s[:2] for s in steps] == [(1, 1), (2, 1), (3, 1), (4, 2), (5, 2), (6, 2)]
    assert [s[2] for s in steps] == st["losses"]
    lrs = [s[3] for s in steps]
    assert lrs[2] > 1e-4 and lrs[-1] < 1e-12                       # cosine over ALL epochs, not per epoch


def test_config_dump_unchanged_when_off(tmp_path):
    dump_config(RunCfg(), tmp_path / "a.yaml")
    assert "val_each_epoch" not in (tmp_path / "a.yaml").read_text()
    dump_config(RunCfg(val_each_epoch=True), tmp_path / "b.yaml")
    assert load_config(tmp_path / "b.yaml").val_each_epoch is True


def test_best_epoch_uses_val_only_and_earliest_on_tie():
    r = [{"epoch": 1, "val": {"NDCG@10": .3}, "test": {"NDCG@10": .9}}, {"epoch": 2, "val": {"NDCG@10": .4}},
         {"epoch": 3, "val": {"NDCG@10": .4}}]
    assert convergence.best_epoch(r) == 2


def test_expected_metrics_handle_ties():
    # target tied with the other 49: uniform rank on 1..50
    m = convergence.expected_metrics([{"scores": [0.0] * 50, "target_pos": 7}])
    assert m["Recall@10"] == pytest.approx(0.2)


def test_continuation_starts_from_adapter_with_new_schedule_and_next_order(tmp_path):
    torch.manual_seed(42)
    m, _ = train_lora(tiny(), Tok(), examples(), tcfg(1), 42, "cpu", log=lambda *_: None)
    m.save_pretrained(str(tmp_path / "a"))
    first = {k: v.detach().clone() for k, v in m.named_parameters() if "lora_" in k}
    start, lrs = {}, []
    got, _ = train(2, init_adapter=tmp_path / "a", init_epochs=1, on_step=lambda *a: lrs.append(a[3]),
                   on_start=lambda m: start.update({k: v.detach().clone() for k, v in m.named_parameters() if "lora_" in k}))
    assert all(torch.equal(first[k], start[k]) for k in first) and any(not torch.equal(first[k], got[k]) for k in first)
    assert len(lrs) == 6 and max(lrs) > 1e-4 and lrs[-1] < 1e-12
    same, _ = train(2, init_adapter=tmp_path / "a", init_epochs=0)          # repeats epoch 1's order: a different result
    assert any(not torch.equal(same[k], got[k]) for k in got)


def test_init_adapter_needs_val_each_epoch(tmp_path):
    (tmp_path / "c.yaml").write_text("init_adapter: x\ninit_epochs: 1\n")
    with pytest.raises(ValueError):
        load_config(tmp_path / "c.yaml")


def make_data(tmp_path, monkeypatch):
    n_items = 80
    splits = {u: {"train": [u, u + 1, u + 2, u + 3], "val": [u + 4], "test": [u + 5]} for u in range(1, 13)}
    data, out = tmp_path / "d", tmp_path / "out"
    (data / "candidates").mkdir(parents=True); out.mkdir()
    (data / "splits.json").write_text(json.dumps(splits))
    C.write_jsonl(C.build_train_candidates(splits, n_items), data / "candidates" / "train_candidates.jsonl")
    C.write_jsonl(C.build_test_random49(splits, n_items), data / "candidates" / "test_random49.jsonl")

    def fake(rows, mode, store, tok, pcfg, max_len, label_ids):      # prompt = history ids (train/val/test differ)
        return [{"user_id": r["user_id"], "ids": [2 + h % 70 for h in r["history"]] + [2], "n_cand": 50,
                 "label_id": label_ids[r["target_pos"]]} for r in rows]
    monkeypatch.setattr(convergence, "build_examples", fake)

    class Store:
        def n_items(self): return n_items
    return splits, data, out, Store()


def test_end_to_end(tmp_path, monkeypatch):
    splits, data, out, store = make_data(tmp_path, monkeypatch)
    cfg = RunCfg(train=tcfg(3), val_each_epoch=True, tag="t")
    torch.manual_seed(42)
    res = convergence.run(cfg, tiny(), Tok(), store, PromptCfg(), LAB, data, out, device="cpu", log=lambda *_: None)
    assert [e["epoch"] for e in res["epochs"]] == [1, 2, 3]
    k = res["best_epoch"]
    assert k == int(np.argmax([e["val"]["NDCG@10"] for e in res["epochs"]])) + 1
    for e in res["epochs"]:
        d = out / "epochs" / f"epoch{e['epoch']}"
        assert (d / "adapter" / "adapter_model.safetensors").exists()
        for split in ("val", "test"):
            r = load_tie_run(d / f"{split}_rankings.jsonl")
            assert r["pu"]["expected"]["NDCG@10"].mean() == pytest.approx(e[split]["NDCG@10"], abs=1e-12)
            want = {u: s[split][0] for u, s in splits.items()}
            assert all(x["target"] == want[x["user_id"]] and len(x["candidates"]) == 50 for x in r["rows"])
    a = (out / "epochs" / "epoch1" / "test_rankings.jsonl").read_text()
    assert a != (out / "epochs" / "epoch3" / "test_rankings.jsonl").read_text()        # adapters really swapped
    assert (out / "rankings.jsonl").read_text() == (out / "epochs" / f"epoch{k}" / "test_rankings.jsonl").read_text()
    assert len((out / "train_steps.csv").read_text().splitlines()) == 1 + 2 * 3
    assert json.loads((out / "metrics_ties.json").read_text())["epoch"] == k


def test_end_to_end_continuation(tmp_path, monkeypatch):
    _, data, out, store = make_data(tmp_path, monkeypatch)
    kw = dict(device="cpu", log=lambda *_: None)
    one = convergence.run(RunCfg(train=tcfg(1), val_each_epoch=True), tiny(), Tok(), store, PromptCfg(), LAB, data, out, **kw)
    out2 = tmp_path / "out2"; out2.mkdir()
    cfg = RunCfg(train=tcfg(2), val_each_epoch=True, init_adapter=str(out / "adapter"), init_epochs=1)
    res = convergence.run(cfg, tiny(), Tok(), store, PromptCfg(), LAB, data, out2, **kw)
    assert [e["epoch"] for e in res["epochs"]] == [1, 2, 3]
    assert res["epochs"][0]["val"] == one["epochs"][0]["val"] and res["epochs"][0]["test"] == one["epochs"][0]["test"]
    assert "train_loss_mean" not in res["epochs"][0] and "train_loss_mean" in res["epochs"][2]
    rows = (out2 / "train_steps.csv").read_text().splitlines()[1:]
    assert [r.split(",")[1] for r in rows] == ["2", "2", "3", "3"]
    assert json.loads((out2 / "metrics_ties.json").read_text())["epoch"] == res["best_epoch"]
