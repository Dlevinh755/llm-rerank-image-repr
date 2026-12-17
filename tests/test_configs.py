from pathlib import Path

from llm_rerank.config import load_config

ROOT = Path(__file__).resolve().parents[1]


def test_smoke_configs_train_on_1000_and_score_200():
    for f in sorted((ROOT / "configs").glob("smoke_*.yaml")):
        c = load_config(f)
        assert (c.train_limit_users, c.limit_users, c.tag) == (1000, 200, "smoke")
        assert -(-c.train_limit_users // c.train.batch_size) >= 60          # ~63 optimizer steps


def test_main_runs_have_no_limits():
    for f in (ROOT / "configs").glob("*.yaml"):
        if not f.name.startswith("smoke_"):
            c = load_config(f)
            assert c.limit_users is None and c.train_limit_users is None, f.name


def test_opt_configs_not_matched_by_main_globs():
    names = {f.name for f in (ROOT / "configs").glob("*.yaml")}
    opt = {n for n in names if n.startswith("opt_")}
    assert opt
    import fnmatch
    for g in ("beauty_*_random49.yaml", "beauty_0.6B_viu_random49_*.yaml", "e2_*.yaml", "e4_*.yaml",
              "beauty_*_lrurec50.yaml", "sports_*_random49.yaml"):
        assert not any(fnmatch.fnmatch(n, g) for n in opt), g


def test_variant_presets_group_by_size_and_mode():
    import importlib.util, sys
    sys.path.insert(0, str(ROOT / "scripts"))
    spec = importlib.util.spec_from_file_location("aggregate_variants", ROOT / "scripts" / "aggregate_variants.py")
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    g = m.preset_groups("r3x1", ROOT / "configs")
    assert g == {("0.6B", "caption"): ["caption-fields"], ("0.6B", "text"): ["text-fields"]}
    assert all(k[0] == "4B" and k[1] == "viu" for k in m.preset_groups("r3x2", ROOT / "configs"))
