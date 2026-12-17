import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load(monkeypatch, root):
    spec = importlib.util.spec_from_file_location("hf_sync", ROOT / "scripts" / "hf_sync.py")
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    monkeypatch.setattr(m, "ROOT", root)
    return m


def make_tree(root):
    for rel, txt in {"outputs/beauty/run1/metrics.json": "{}", "outputs/beauty/run1/adapter/w.bin": "w",
                     "outputs/beauty/run1/__pycache__/x.pyc": "c", "data/processed/beauty/features/viu.json": "v",
                     "data/processed/beauty/images/A1.jpg": "i", "data/processed/beauty/items.json": "[]",
                     "data/processed/beauty/candidates/lrurec_model.pt": "m"}.items():
        p = root / rel; p.parent.mkdir(parents=True, exist_ok=True); p.write_text(txt)


def test_stage_selection_and_excludes(monkeypatch, tmp_path):
    m = load(monkeypatch, tmp_path); make_tree(tmp_path)
    assert m.local_files(m.stage_patterns("outputs", "beauty")) == [
        "outputs/beauty/run1/adapter/w.bin", "outputs/beauty/run1/metrics.json"]          # pycache excluded
    assert m.local_files(m.stage_patterns("candidates", "beauty")) == ["data/processed/beauty/candidates/lrurec_model.pt"]
    assert m.local_files(m.stage_patterns("processed", "beauty")) == ["data/processed/beauty/items.json"]
    assert len(m.local_files(m.stage_patterns("all", "beauty"))) == 6
    assert m.manifest_name("features", "beauty", None) == "features__beauty"
    assert m.manifest_name("all", "beauty", "outputs/beauty/run1") == "path__outputs__beauty__run1"


def test_manifest_detects_missing_and_corrupted(monkeypatch, tmp_path):
    m = load(monkeypatch, tmp_path); make_tree(tmp_path)
    man = m.build_manifest(m.local_files(m.stage_patterns("outputs", "beauty")))
    assert m.verify(man, tmp_path)[0]
    (tmp_path / "outputs/beauty/run1/metrics.json").write_text("{\"x\": 1}")
    (tmp_path / "outputs/beauty/run1/adapter/w.bin").unlink()
    ok, missing, bad = m.verify(man, tmp_path)
    assert not ok and missing == ["outputs/beauty/run1/adapter/w.bin"] and bad == ["outputs/beauty/run1/metrics.json"]


def test_dry_run_push_needs_no_network(monkeypatch, tmp_path, capsys):
    m = load(monkeypatch, tmp_path); make_tree(tmp_path)
    monkeypatch.setattr(m, "_api", lambda: (_ for _ in ()).throw(AssertionError("network used")))
    import types
    a = types.SimpleNamespace(path=str(tmp_path / "outputs/beauty/run1"), stage="all", dataset="beauty",
                              repo="u/r", dry_run=True)
    assert m.push(a) == 0
    assert "2 files" in capsys.readouterr().out and not (tmp_path / "manifests").exists()


def test_hf_revision_from_cache(monkeypatch, tmp_path):
    from llm_rerank.bench import env_info, hf_revision
    ref = tmp_path / "models--Qwen--Qwen3-0.6B" / "refs"; ref.mkdir(parents=True)
    (ref / "main").write_text("abc123\n")
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path))
    assert hf_revision("Qwen/Qwen3-0.6B") == "abc123" and hf_revision("Qwen/Qwen3-4B") is None
    assert env_info(None, ["Qwen/Qwen3-0.6B"])["hf_models"] == {"Qwen/Qwen3-0.6B": "abc123"}
