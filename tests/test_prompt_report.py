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


def test_e2_e4_configs_generated(tmp_path):
    import subprocess
    caps = tmp_path / "caps.json"
    caps.write_text(json.dumps({"a": "x" * 10, "b": "y" * 21}))                      # mean 15.5 -> 16
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "make_configs.py"), "--main-viu", "structured",
                        "--g3", str(tmp_path / "none.json"), "--captions", str(caps)],
                       cwd=tmp_path, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    import yaml
    e2 = yaml.safe_load((tmp_path / "configs" / "e2_beauty_0.6B_viu_random49_len-matched.yaml").read_text())
    e4 = yaml.safe_load((tmp_path / "configs" / "e4_beauty_0.6B_viu_random49_fields.yaml").read_text())
    assert (e2["image_max_chars"], e2["tag"], e2["mode"], e2["size"]) == (16, "viu-len-matched", "viu", "0.6B")
    assert (e4["item_format"], e4["tag"]) == ("fields", "viu-fields")
    assert e2["viu_version"] == e4["viu_version"] == "structured"                 # = main VD


@pytest.mark.skipif(not (DATA / "candidates" / "test_random49.jsonl").exists(), reason="processed data not built")
def test_g3_on_run_configs(monkeypatch, tmp_path, capsys):
    m = load_report(monkeypatch)
    ok = tmp_path / "ok.yaml"
    ok.write_text(f"data_dir: {DATA.as_posix()}\nmode: text\nitem_format: fields\n")
    viu = tmp_path / "viu.yaml"
    viu.write_text(f"data_dir: {DATA.as_posix()}\nmode: viu\nviu_version: does_not_exist\nitem_format: fields\n")
    assert m.config_report(None, [str(ok)], 3, 0) == []
    fails = m.config_report(None, [str(viu)], 3, 0)
    assert fails and "missing features" in fails[0]


def test_truncate_words():
    from llm_rerank.prompt import truncate_words
    assert truncate_words("pink tube with gold cap", 12) == "pink tube"
    assert truncate_words("pink tube", 20) == "pink tube"
    assert truncate_words("pink, tube", 5) == "pink"
