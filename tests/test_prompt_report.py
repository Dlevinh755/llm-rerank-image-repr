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
