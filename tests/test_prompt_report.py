import importlib.util
import json
import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed" / "beauty"


def load_report(monkeypatch):
    fake = types.ModuleType("transformers")

    class Tok:                                    # 1 token per character: deterministic, no download
        @staticmethod
        def from_pretrained(_):
            return Tok()
    fake.AutoTokenizer = Tok
    monkeypatch.setitem(sys.modules, "transformers", fake)
    spec = importlib.util.spec_from_file_location("prompt_report", ROOT / "scripts" / "prompt_report.py")
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    monkeypatch.setattr(m, "encode_example", lambda tok, prompt, max_len: list(range(len(prompt) // 4)))
    return m


@pytest.mark.skipif(not (DATA / "candidates" / "test_random49.jsonl").exists(), reason="processed data not built")
def test_missing_viu_file_is_fail(monkeypatch, tmp_path, capsys):
    m = load_report(monkeypatch)
    out = tmp_path / "g3.json"
    monkeypatch.setattr(sys, "argv", ["x", "--data", str(DATA), "--viu-versions", "does_not_exist",
                                      "--limit", "3", "--samples", "0", "--out", str(out)])
    with pytest.raises(SystemExit) as e:
        m.main()
    assert e.value.code != 0
    assert "G3: FAIL" in capsys.readouterr().out
    rep = json.loads(out.read_text())
    assert rep["pass"] is False and any("viu:does_not_exist" in f for f in rep["failures"])


def test_main_vd_rule(monkeypatch):
    m = load_report(monkeypatch)
    short = {"viu:structured": {"train_candidates": {"max": 6000}, "test_random49": {"max": 5000}}}
    long_ = {"viu:structured": {"train_candidates": {"max": 5000}, "test_random49": {"max": 6144}}}
    assert m.main_vd(short)[0] == "structured"
    assert m.main_vd(long_)[0] == "structured_reduced"                       # >= 6144 on either split
    assert m.main_vd({"viu:structured": {"train_candidates": {"max": 10}}})[0] is None   # one split missing
    assert m.needed_len(6144) == 6656 and m.needed_len(7000) == 7168
