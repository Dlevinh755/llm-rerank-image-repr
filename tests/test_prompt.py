"""G4 (and G5 logic with a stub tokenizer). No GPU / model download needed."""
import inspect
import re
from pathlib import Path

import pytest

from llm_rerank import examples as ex_mod, prompt as P, score as score_mod, train as train_mod
from llm_rerank.config import load_config
from llm_rerank.prompt import LABELS, PromptCfg, build_prompt, encode_example, label_token_ids
from llm_rerank.store import ItemStore

ROOT = Path(__file__).resolve().parents[1]


def toy_store(n=60):
    items = {i: {"asin": f"A{i}", "text": f"item {i} soft gentle cream for dry skin", "image_url": "u"}
             for i in range(1, n + 1)}
    cap = {f"A{i}": f"a white jar number {i}" for i in range(1, n + 1)}
    viu = {f"A{i}": f"pink tube with gold cap {i}" for i in range(1, n + 1)}
    return ItemStore(Path("."), items, cap, viu, "toy")


def rec():
    return {"user_id": 1, "history": [3, 4, 5, 6, 7], "candidates": list(range(10, 60)), "target_pos": 7, "target": 17}


class StubTok:
    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False, enable_thinking=None):
        assert tokenize is False and add_generation_prompt is True and enable_thinking is False
        assert [m["role"] for m in messages] == ["user"], "no system role"
        return "<u>" + messages[0]["content"] + "<a>"

    def encode(self, text, add_special_tokens=False):
        return [ord(c) for c in text]


def test_50_labels_distinct():
    assert len(LABELS) == 50 and len(set(LABELS)) == 50
    assert LABELS[0] == "A" and LABELS[25] == "Z" and LABELS[26] == "a" and LABELS[-1] == "x"
    assert len(set(label_token_ids(StubTok()))) == 50


def test_answer_format_50():
    assert "(A-Z, a-x)" in build_prompt(rec(), "text", toy_store())


def test_text_part_identical_across_modes():
    s = toy_store()
    base = build_prompt(rec(), "text", s)
    for mode, tag in (("caption", "Image"), ("viu", "VIU")):
        stripped = re.sub(rf" \({tag}: [^)]*\)", "", build_prompt(rec(), mode, s))
        assert stripped == base


def test_history_has_image_part_in_image_modes():
    s = toy_store()
    for mode, tag in (("caption", "Image"), ("viu", "VIU")):
        p = build_prompt(rec(), mode, s)
        hist = p.split("User history:\n")[1].split("\n\nCandidate items:")[0].splitlines()
        assert len(hist) == 5 and all(f"({tag}: " in h for h in hist)       # bug C1
        cands = p.split("Candidate items:\n")[1].splitlines()[:50]
        assert all(f"({tag}: " in c for c in cands)
    assert "(Image:" not in build_prompt(rec(), "text", s) and "(VIU:" not in build_prompt(rec(), "text", s)


def test_missing_feature_raises_not_silent():
    s = toy_store(); del s.caption["A3"]
    with pytest.raises(KeyError):
        build_prompt(rec(), "caption", s)


def test_overlong_prompt_raises():
    with pytest.raises(ValueError):
        encode_example(StubTok(), build_prompt(rec(), "viu", toy_store()), max_len=100)


def test_train_and_score_share_one_builder():
    # one function builds examples for both paths; neither train.py nor score.py builds prompts
    for mod in (train_mod, score_mod):
        assert "build_prompt" not in inspect.getsource(mod)
    run_src = (ROOT / "scripts" / "run.py").read_text()
    assert run_src.count("build_examples(") == 2 and "build_prompt(" not in run_src
    assert "build_prompt(" in inspect.getsource(ex_mod) and "encode_example(" in inspect.getsource(ex_mod)


def test_all_modes_read_same_candidate_file():
    cfgs = {m: load_config(ROOT / "configs" / f"beauty_0.6B_{m}_random49.yaml") for m in ("text", "caption", "viu")}
    assert len({c.candidate_file() for c in cfgs.values()}) == 1
    assert len({(c.data_dir, c.seed, c.candidates) for c in cfgs.values()}) == 1
    assert len({str(c.train) for c in cfgs.values()}) == 1       # same training recipe in every mode (C2)


def test_config_candidate_protocol_comes_from_config():
    c = load_config(ROOT / "configs" / "beauty_1.7B_viu_lrurec50.yaml")
    assert c.candidate_file() == "test_lrurec50.jsonl" and c.run_name.endswith("lrurec50")   # C5


def test_fields_format_in_text_mode_and_inline_unchanged():
    from llm_rerank.prompt import PromptCfg, render_item

    class S:
        def text(self, i): return "Rose oil"
        def image_part(self, i, mode): return None if mode == "text" else "pink bottle"
    assert render_item(S(), 1, "text", PromptCfg()) == "Rose oil"                               # E1 inline: unchanged
    assert render_item(S(), 1, "text", PromptCfg(item_format="fields")) == "Description: Rose oil"
    assert render_item(S(), 1, "viu", PromptCfg(item_format="fields")) == "Description: Rose oil | VIU: pink bottle"
    assert render_item(S(), 1, "viu", PromptCfg()) == "Rose oil (VIU: pink bottle)"
