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
