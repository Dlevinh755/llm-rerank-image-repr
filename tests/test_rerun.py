"""CPU tests of the rerun (configs/rerun, protocol, zero-shot, E5 adapters, gates, shuffled VIP5 ids, HF checks)."""
import importlib.util
import json
import sys
import types
from pathlib import Path

import numpy as np
import pytest
import torch

from llm_rerank import candidates as C, convergence
from llm_rerank.baselines.vip5 import paper_data as V
from llm_rerank.config import RunCfg, dump_config, load_config
from llm_rerank.prompt import PromptCfg
from test_convergence import LAB, Tok, make_data, tcfg, tiny

ROOT = Path(__file__).resolve().parents[1]
CFG = {f.stem: load_config(f) for f in sorted((ROOT / "configs" / "rerun").glob("*.yaml"))}


def script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


# ---- configs ----

def test_configs_are_the_generated_ones():
    want = script("make_configs_rerun").all_configs()
    assert CFG.keys() == want.keys() and all(CFG[k] == want[k] for k in want)


def test_every_config_spells_out_vd_version_and_length():
    import yaml
    for n, c in CFG.items():
        raw = yaml.safe_load((ROOT / "configs" / "rerun" / f"{n}.yaml").read_text())
        assert raw["viu_version"] and raw["train"]["max_seq_length"], n
        full = n == "e3_beauty_0.6B_viu_structured"
        want = {"e3_beauty_0.6B_viu_structured": "structured", "e3_beauty_0.6B_viu_sentence_v1": "sentence_v1"}
        assert c.viu_version == want.get(n, "structured_reduced"), n
        assert c.train.max_seq_length == (6656 if full else 6144), n
        assert c.tag.startswith("rerun"), n
    for n in ("e4_beauty_0.6B_viu_fields", "e5_beauty_1.7B_viu", "e5_beauty_1.7B_viu_ep4", "sports_0.6B_viu"):
        assert CFG[n].mode == "viu" and CFG[n].viu_version == "structured_reduced"


def test_common_training_protocol_and_ceilings():
    cap = {("beauty", "0.6B"): 4, ("beauty", "1.7B"): 3, ("beauty", "4B"): 3, ("sports", "0.6B"): 3, ("sports", "4B"): 3}
    for n, c in CFG.items():
        t = c.train
        assert c.init_adapter is None and (t.lr, t.batch_size, t.warmup_steps, t.lora_r) == (5e-4, 16, 10, 8), n
        if c.zero_shot or c.candidates == "lrurec50":
            assert not c.val_each_epoch
            continue
        assert c.val_each_epoch and c.test_selected_only, n
        want = 2 if "smoke" in n else 4 if n.endswith("_ep4") else cap[c.dataset, c.size]
        assert t.epochs == want, n
        assert c.limit_users == (200 if "smoke" in n else None) and c.train_limit_users is None, n


def test_run_directories_are_unique():
    d = [c.out_dir().as_posix() for c in CFG.values()]
    assert len(set(d)) == len(d)


def test_e5_points_to_the_selected_adapter_of_the_matching_rerun_run(tmp_path):
    for n, c in CFG.items():
        if c.candidates == "lrurec50":
            src = CFG[n.replace("e5_", "")]
            assert c.adapter_from == (src.out_dir() / "adapter").as_posix()
            assert (src.size, src.mode, src.seed, src.viu_version, src.train.epochs) == (
                "1.7B", c.mode, 42, c.viu_version, 4 if n.endswith("_ep4") else 3)
    dump_config(RunCfg(candidates="lrurec50", tag="rerun"), tmp_path / "c.yaml")
    with pytest.raises(ValueError, match="adapter_from"):
        load_config(tmp_path / "c.yaml")


def test_zero_shot_configs(tmp_path):
    z = {(c.size, c.mode) for c in CFG.values() if c.zero_shot}
    assert z == {(s, m) for s in ("0.6B", "1.7B", "4B") for m in ("text", "caption")}
    dump_config(RunCfg(zero_shot=True, adapter_from="x"), tmp_path / "c.yaml")
    with pytest.raises(ValueError, match="zero_shot"):
        load_config(tmp_path / "c.yaml")


# ---- protocol ----

def test_test_set_is_scored_once_with_the_selected_epoch(tmp_path, monkeypatch):
    _, data, out, store = make_data(tmp_path, monkeypatch)
    seen, real = [], convergence.score_examples

    def spy(model, tok, ex, *a, **k):
        seen.append(len(ex)); return real(model, tok, ex, *a, **k)
    monkeypatch.setattr(convergence, "score_examples", spy)
    cfg = RunCfg(train=tcfg(3), val_each_epoch=True, test_selected_only=True, tag="rerun")
    res = convergence.run(cfg, tiny(), Tok(), store, PromptCfg(), LAB, data, out, device="cpu", log=lambda *_: None)
    k = res["best_epoch"]
    assert len(seen) == 4                                                   # 3 x val + 1 x test
    assert [p.parent.name for p in out.glob("epochs/*/test_rankings.jsonl")] == [f"epoch{k}"]
    assert [e["epoch"] for e in res["epochs"] if "test" in e] == [k]
    assert all("train_loss_mean" in e for e in res["epochs"])
    assert (res["ceiling"], res["at_ceiling"]) == (3, k == 3)
    assert (out / "adapter/adapter_model.safetensors").read_bytes() == (out / f"epochs/epoch{k}/adapter/adapter_model.safetensors").read_bytes()
    curve = (out / "val_curve.csv").read_text().splitlines()
    assert len(curve) == 4 and curve[0].startswith("epoch,")
    assert json.loads((out / "metrics_ties.json").read_text())["NDCG@10"] == res["epochs"][k - 1]["test"]["NDCG@10"]


def test_smoke_run_passes_the_smoke_check_and_detects_damage(tmp_path, monkeypatch):
    _, data, out, store = make_data(tmp_path, monkeypatch)
    g = script("rerun_gate")
    cfg = RunCfg(train=tcfg(2), val_each_epoch=True, test_selected_only=True, limit_users=6, tag="rerun_smoke")
    dump_config(cfg, out / "config.yaml")
    res = convergence.run(cfg, tiny(), Tok(), store, PromptCfg(), LAB, data, out, device="cpu", log=lambda *_: None)
    assert json.loads((out / "efficiency.json").read_text())["train_n"] == 6
    assert g.smoke_problems(out, n_users=6) == []
    assert "selected epoch" in g.summary(out)
    other = 3 - res["best_epoch"]
    (out / f"epochs/epoch{other}/test_rankings.jsonl").write_text("{}\n")
    assert any("test must be scored once" in b for b in g.smoke_problems(out, n_users=6))


def run_main(monkeypatch, tmp_path, cfg):
    """scripts/run.py main() on CPU with a tiny model; returns (run module, output dir)."""
    _, data, _, store = make_data(tmp_path, monkeypatch)
    cfg.data_dir = str(data)
    dump_config(cfg, tmp_path / "c.yaml")
    r = script("run")
    real = r.score_examples
    monkeypatch.setattr(r, "load_base", lambda mid: (tiny(), Tok()))
    monkeypatch.setattr(r, "label_token_ids", lambda tok: LAB)
    monkeypatch.setattr(r.ItemStore, "load", classmethod(lambda cls, *a: store))
    monkeypatch.setattr(r, "build_examples", convergence.build_examples)
    monkeypatch.setattr(r, "score_examples", lambda m, t, e, l, b: real(m, t, e, l, b, "cpu", lambda *_: None))
    monkeypatch.setattr(r, "train_lora", lambda *a, **k: pytest.fail("trained"))
    monkeypatch.setattr(sys, "argv", ["run.py", "--config", str(tmp_path / "c.yaml"), "--tuned", "none", "--out-root", str(tmp_path / "o")])
    r.main()
    return r, cfg.out_dir(tmp_path / "o")


def test_zero_shot_scores_the_base_model_without_adapter(monkeypatch, tmp_path):
    import peft
    monkeypatch.setattr(peft.PeftModel, "from_pretrained", lambda *a, **k: pytest.fail("adapter loaded"))
    _, out = run_main(monkeypatch, tmp_path, RunCfg(zero_shot=True, tag="rerun_zeroshot"))
    rows = [json.loads(l) for l in (out / "rankings.jsonl").read_text().splitlines()]
    data = tmp_path / "d" / "candidates" / "test_random49.jsonl"
    ex = convergence.build_examples(C.read_jsonl(data), "text", None, None, None, 0, LAB)
    want, _ = convergence.score_examples(tiny(), Tok(), ex, LAB, 65536, "cpu")
    assert np.allclose([r["scores"] for r in rows], np.array(want), atol=1e-4)
    assert not (out / "adapter").exists()
    m = json.loads((out / "metrics_ties.json").read_text())
    assert m["zero_shot"] is True and m["n_users"] == 12 and "NDCG@10" in m


def test_e5_loads_exactly_adapter_from(monkeypatch, tmp_path):
    from llm_rerank.train import add_lora
    src = tmp_path / "run17" / "adapter"
    m = add_lora(tiny(), tcfg(1))
    for n, p in m.named_parameters():
        if "lora_B" in n:
            torch.nn.init.normal_(p)
    m.save_pretrained(str(src))
    c = json.loads((src / "adapter_config.json").read_text()); c["base_model_name_or_path"] = "Qwen/Qwen3-1.7B"
    (src / "adapter_config.json").write_text(json.dumps(c))
    (src.parent / "epochs.json").write_text(json.dumps({"best_epoch": 2, "ceiling": 3}))
    cfg = RunCfg(size="1.7B", candidates="lrurec50", tag="rerun", adapter_from=src.as_posix())
    d = tmp_path / "d" / "candidates"
    d.mkdir(parents=True)
    real = make_data

    def with_lrurec(tp, mp):                                                # same rows as random49, only the file name differs
        import shutil
        shutil.rmtree(tp / "d")
        r = real(tp, mp); shutil.copy(d / "test_random49.jsonl", d / "test_lrurec50.jsonl"); return r
    monkeypatch.setitem(globals(), "make_data", with_lrurec)
    r, out = run_main(monkeypatch, tmp_path, cfg)
    rec = json.loads((out / "adapter_source.json").read_text())
    assert rec["adapter"] == src.as_posix() and rec["selected_epoch"] == 2
    ex = convergence.build_examples(C.read_jsonl(d / "test_lrurec50.jsonl"), "text", None, None, None, 0, LAB)
    want, _ = convergence.score_examples(m, Tok(), ex, LAB, 65536, "cpu")
    rows = [json.loads(l) for l in (out / "rankings.jsonl").read_text().splitlines()]
    assert np.allclose([x["scores"] for x in rows], np.array(want), atol=1e-4)
    with pytest.raises(SystemExit, match="trained on"):
        r.check_adapter(src, "Qwen/Qwen3-0.6B")
    with pytest.raises(SystemExit, match="not found"):
        r.check_adapter(tmp_path / "nope", "Qwen/Qwen3-1.7B")


# ---- gates ----

def ep(vals, loss=None):
    loss = loss or [3.0 - i for i in range(len(vals))]
    best = vals.index(max(vals)) + 1
    return {"best_epoch": best, "ceiling": len(vals), "at_ceiling": best == len(vals),
            "epochs": [{"epoch": i + 1, "val": {"NDCG@10": v}, "train_loss_mean": l} for i, (v, l) in enumerate(zip(vals, loss))]}


def test_gates():
    g = script("rerun_gate")
    assert g.decide06(ep([.3, .4, .45, .44]))["status"] == "valid"
    at = g.decide06(ep([.3, .4, .45, .46]))
    assert at["status"] == "valid" and at["at_ceiling"]
    assert g.decide06(ep([.3, .4, .45, .44], [2, 2, 2, 2.1]))["status"] == "invalid"
    assert g.decide06(ep([.3, .4, .45, .44], [2, 2, 2, float("nan")]))["status"] == "invalid"
    assert g.decide17(ep([.3, .40, .41]))["ceiling"] == 4
    assert g.decide17(ep([.3, .40, .404]))["ceiling"] == 3
    assert g.decide17(ep([.3, .42, .41]))["ceiling"] == 3


def test_gate_reader(monkeypatch, tmp_path):
    g = script("rerun_gate"); monkeypatch.setenv("HF_SYNC_REPO", "u/r")
    f = tmp_path / "g.json"
    for status, rc in (("valid", 0), ("invalid", 1), ("failed", 1), ("running", 2)):
        f.write_text(json.dumps({"status": status}))
        assert g.read06(lambda *a, **k: f) == rc
    assert g.read06(lambda *a, **k: (_ for _ in ()).throw(OSError("404"))) == 2


# ---- HF checks ----

def test_newest_manifest_wins_and_remote_hashes_are_checked(monkeypatch, tmp_path):
    h = script("hf_sync"); monkeypatch.setattr(h, "ROOT", tmp_path)
    (tmp_path / "manifests").mkdir(); (tmp_path / "data").mkdir()
    f, big = tmp_path / "data/a.json", tmp_path / "data/b.npz"
    f.write_text("old"); big.write_text("big")
    old = {**h.build_manifest(["data/a.json"]), "created": "2026-12-18 10:00:00"}
    f.write_text("new")
    new = {**h.build_manifest(["data/a.json", "data/b.npz"]), "created": "2026-12-20 10:00:00"}
    (tmp_path / "manifests/all.json").write_text(json.dumps(old)); (tmp_path / "manifests/features__x.json").write_text(json.dumps(new))
    assert h.check() == 0
    f.write_text("bad"); assert h.check() == 1
    f.write_text("new")
    P = types.SimpleNamespace

    def api(sha):
        return P(get_paths_info=lambda repo, paths, repo_type: [P(path="data/a.json", lfs=None, blob_id=h.git_blob_sha1(f)),
                                                                P(path="data/b.npz", lfs=P(sha256=sha), blob_id="x")])
    a = P(stage="features", dataset="x", path=None, name=None, repo="u/r")
    assert h.verify_remote(a, api(h.sha256(big)), lambda *x, **k: None) == 0
    assert h.verify_remote(a, api("0" * 64), lambda *x, **k: None) == 1


# ---- VIP5 shuffled ids ----

def test_shuffled_ids_are_a_fixed_bijection_and_keep_the_task():
    n = 200
    p = V.id_permutation(n, 42)
    assert p[0] == 0 and sorted(p.tolist()) == list(range(n + 1)) and (p == V.id_permutation(n, 42)).all()
    assert (p != V.id_permutation(n, 43)).any() and np.corrcoef(np.arange(1, n + 1), p[1:])[0, 1] < 0.3
    splits = {u: {"train": [u, u + 1, u + 2, u + 3], "val": [u + 4], "test": [u + 5]} for u in range(1, 13)}
    rows = C.build_test_random49(splits, n)
    new, inv = V.remap_rows(rows, p), np.argsort(p)
    for a, b in zip(rows, new):
        assert b["candidates"][b["target_pos"]] == b["target"] == p[a["target"]] and a["target_pos"] == b["target_pos"]
        assert [int(inv[i]) for i in b["candidates"]] == a["candidates"] and a["user_id"] == b["user_id"]
        text, imgs = V.eval_prompt("direct", b["user_id"], b["history"], b["candidates"])
        assert imgs == b["candidates"] and all(f" {i} <extra_id_0>" in " " + text.replace("\n", " ") for i in imgs)
    s2 = V.remap_splits(splits, p)
    assert s2[3]["test"] == [int(p[8])] and splits[3]["test"] == [8]


def test_vip5_script_uses_shuffled_ids_everywhere(monkeypatch, tmp_path):
    """run_vip5_paper.py --shuffle-ids: prompts and training data see new ids, image rows follow, rankings keep the old ids."""
    n = 80
    splits = {u: {"train": [u, u + 1, u + 2, u + 3], "val": [u + 4], "test": [u + 5]} for u in range(1, 13)}
    d = tmp_path / "beauty"; (d / "features").mkdir(parents=True)
    (d / "items.json").write_text(json.dumps({i: {"asin": f"A{i}", "text": "t"} for i in range(1, n + 1)}))
    (d / "splits.json").write_text(json.dumps(splits))
    C.write_jsonl(C.build_test_random49(splits, n), d / "candidates" / "test_random49.jsonl")
    np.savez(d / "features/clip_vitb32.npz", asins=[f"A{i}" for i in range(1, n + 1)],
             image=np.arange(1, n + 1, dtype=np.float32)[:, None].repeat(4, 1))
    r = script("run_vip5_paper"); seen = {}
    import transformers
    monkeypatch.setattr(transformers, "T5TokenizerFast", types.SimpleNamespace(from_pretrained=lambda b: None), raising=False)
    monkeypatch.setattr(r, "encode_target_texts", lambda tok, t: torch.zeros(len(t), 1))
    monkeypatch.setattr(r, "build_vip5_paper", lambda *a, **k: (None, {}))

    def train(model, tok, sp, n_items, val, vis, *a, **k):
        seen.update(splits=sp, val=val, vis=vis, patience=k["patience"]); return {"best_task": "direct", "log": []}
    monkeypatch.setattr(r, "train_vip5_paper", train)

    def score(model, tok, rows, *a):
        seen["rows"] = rows; return [np.arange(50, dtype=float) for _ in rows]
    monkeypatch.setattr(r, "score_rows", score)
    monkeypatch.setattr(sys, "argv", ["x", "--data", str(d), "--shuffle-ids", "--patience", "3", "--tag", "rerun", "--out-root", str(tmp_path / "o")])
    r.main()
    p = V.id_permutation(n, 42)
    assert seen["patience"] == 3 and seen["splits"] == V.remap_splits(splits, p)
    assert all(float(seen["vis"][int(p[i])][0]) == i for i in range(1, n + 1)) and float(seen["vis"][0].abs().sum()) == 0
    old = C.read_jsonl(d / "candidates/test_random49.jsonl")
    out = tmp_path / "o/beauty/base-vip5paper_s42_random49_rerun"
    got = C.read_jsonl(out / "rankings.jsonl")
    for a, b, g in zip(old, seen["rows"], got):
        assert b["candidates"] == [int(p[i]) for i in a["candidates"]] and b["target"] == int(p[a["target"]])
        assert g["candidates"] == a["candidates"] and g["target"] == a["target"]
    assert json.loads((out / "metrics.json").read_text())["shuffle_ids_seed"] == 42
    assert json.loads((out / "id_permutation.json").read_text()) == p.tolist()
