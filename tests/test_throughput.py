import importlib.util
import json
import types
from pathlib import Path

from llm_rerank import gpumon
from llm_rerank.config import RunCfg
from llm_rerank.tuning import apply_tuned

ROOT = Path(__file__).resolve().parents[1]


def load_queue():
    spec = importlib.util.spec_from_file_location("queue_runs", ROOT / "scripts" / "queue_runs.py")
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


def test_apply_tuned_changes_only_throughput_knobs(tmp_path):
    f = tmp_path / "t.json"
    f.write_text(json.dumps({"recommended": {"micro_batch_size": 8, "gradient_checkpointing": False,
                                             "score_batch_tokens": 262144, "est_vram_gb": 30}}))
    cfg = RunCfg(); lr, bs, ep = cfg.train.lr, cfg.train.batch_size, cfg.train.epochs
    out = apply_tuned(cfg, str(f))
    assert (cfg.train.micro_batch_size, cfg.train.gradient_checkpointing, cfg.score.batch_tokens) == (8, False, 262144)
    assert (cfg.train.lr, cfg.train.batch_size, cfg.train.epochs) == (lr, bs, ep)     # maths untouched
    assert "est_vram_gb" not in out


def test_apply_tuned_none_and_missing_auto(tmp_path):
    cfg = RunCfg()
    assert apply_tuned(cfg, "none") is None
    assert apply_tuned(cfg, "auto", out_root=str(tmp_path)) is None


def test_gpumon_summary_per_phase():
    s = [{"phase": "train", "util": u, "mem_mb": 1024 * 10, "cpu": 50.0} for u in (40, 60, 80)] + \
        [{"phase": "score", "util": 90, "mem_mb": 2048 * 10, "cpu": None}]
    r = gpumon.summarize(s)
    assert r["gpu_util_mean_train"] == 60 and r["gpu_mem_max_gb_score"] == 20 and r["cpu_util_mean_train"] == 50
    assert "cpu_util_mean_score" not in r


def _args(**kw):
    d = dict(python="python", vip5_python="python", data="data/processed/beauty", out_root="outputs", workers=2,
             cpu_workers=2, safety_gb=4.0)
    d.update(kw)
    return types.SimpleNamespace(**d)


def test_plan_orders_sizes_and_e5_depends_on_adapter():
    q = load_queue()
    e1 = q.build_plan(["e1"], _args())
    assert len(e1) == 9 and [j.name.split("_")[0] for j in e1][:3] == ["0.6B"] * 3 and e1[-1].name.startswith("4B_viu")
    e5 = q.build_plan(["e5"], _args())
    assert len(e5) == 3 and all(j.depends and "random49/adapter" in str(j.depends[0]).replace("\\", "/") for j in e5)
    assert len(q.build_plan(["e3"], _args())) == 2
    assert len(q.build_plan(["e1", "e3", "e1"], _args())) == 11                    # no duplicates


def test_can_launch_rules(monkeypatch):
    q = load_queue()
    big = q.Job("big", [], "gpu", 70.0)
    small = q.Job("small", [], "gpu", 20.0)
    assert q.can_launch(big, [], _args())                                           # nothing running: always allowed
    monkeypatch.setattr(q, "read_gpu", lambda: (50.0, 30 * 1024.0, 80 * 1024.0))     # 30 of 80 GB used
    running = [q.Job("r", [], "gpu", 24.0)]
    assert q.can_launch(small, running, _args())                                    # 80-24=56 and 80-30=50, minus 4 safety >= 20
    assert not q.can_launch(big, running, _args())
    assert not q.can_launch(small, [q.Job("a", [], "gpu", 1.0), q.Job("b", [], "gpu", 1.0)], _args())   # worker cap
    monkeypatch.setattr(q, "read_gpu", lambda: None)
    assert not q.can_launch(small, running, _args())                                # blind -> stay sequential
    cpu = q.Job("c", [], "cpu", 0.0)
    assert q.can_launch(cpu, running, _args())


def test_backup_runs_after_failed_job_and_errors_do_not_raise(tmp_path):
    q = load_queue()
    log = q.Progress(tmp_path / "logs" / "queue_progress.log")
    run = tmp_path / "outputs" / "beauty" / "0.6B_text_s42_random49"
    run.mkdir(parents=True)
    job = q.Job("j", [], "gpu", 1.0, done=run / "metrics.json")            # metrics.json absent = failed job
    dest = tmp_path / "bk"
    ok = f'python -c "import shutil,sys; shutil.copytree(sys.argv[1], sys.argv[2])" {{run_dir}} {dest.as_posix()}'
    assert q.backup_command(ok, job).endswith(dest.as_posix()) and run.as_posix() in q.backup_command(ok, job)
    assert q.run_backup(ok, job, log) == 0 and dest.exists()
    assert q.run_backup('python -c "import sys; sys.exit(3)"', job, log) == 3   # logged, not raised
    text = (tmp_path / "logs" / "queue_progress.log").read_text()
    assert "BACKUP FAILED j rc=3" in text and "backup j rc=0" in text
    assert q.run_backup(None, job, log) is None


def test_llm_jobs_are_exclusive_by_default():
    q = load_queue()
    e1 = q.build_plan(["e1", "e5", "sports"], _args())
    assert e1 and all(j.exclusive for j in e1)
    assert not any(j.exclusive for j in q.build_plan(["e1"], _args(parallel_llm=True)))
    base = q.build_plan(["baselines"], _args())
    assert not any(j.exclusive for j in base)
    llm, gbase, cpu = e1[0], next(j for j in base if j.lane == "gpu"), next(j for j in base if j.lane == "cpu")
    assert not q.can_launch(gbase, [llm], _args())                   # nothing joins an LLM run on the GPU
    assert not q.can_launch(llm, [gbase], _args())                   # an LLM run waits for an empty GPU
    assert q.can_launch(cpu, [llm], _args())                         # CPU lane is independent


def test_concurrency_recorded_from_queue_state(tmp_path, monkeypatch):
    st = tmp_path / "running.json"
    st.write_text(json.dumps(["a@beauty"]))
    monkeypatch.setenv("LLMRR_QUEUE_STATE", str(st))
    assert gpumon.count_gpu_jobs() == (1, "queue")
    st.write_text(json.dumps(["a@beauty", "b@beauty"]))
    mon = gpumon.GpuMonitor(tmp_path / "u.csv")                     # no thread when nvidia-smi is absent
    mon.mark("train")
    st.write_text(json.dumps(["a@beauty"]))
    assert mon.stop()["concurrent_gpu_jobs"] == 2                     # max over the run, not the last value


def test_optional_tiers_mgcn_then_vip5(tmp_path):
    q = load_queue()
    jobs = q.build_plan(["baselines", "mgcn", "vip5"], _args(mgcn_deadline="2026-12-21T23:59:59+07:00"))
    tiers = {j.name.split("@")[0]: j.tier for j in jobs}
    assert tiers["base-mgcn"] == 1 and tiers["base-vip5"] == 4 and tiers["base-mmgcn"] == 0
    mg = next(j for j in jobs if j.name.startswith("base-mgcn"))
    vp = next(j for j in jobs if j.name.startswith("base-vip5"))
    core = next(j for j in jobs if j.name.startswith("base-random"))          # no deps -> runnable
    assert q.lower_tier_busy(mg, [], [core, vp])                               # core job still runnable
    assert not q.lower_tier_busy(mg, [], [vp])                                 # only higher tier left
    assert q.lower_tier_busy(vp, [mg], [])                                     # VIP5 waits for MGCN to finish
    blocked = q.Job("e5", [], "gpu", 1.0, [tmp_path / "never"])
    assert not q.lower_tier_busy(mg, [], [blocked])                            # blocked core job does not hold MGCN


def test_mgcn_deadline():
    from datetime import datetime, timezone
    q = load_queue()
    d = q.parse_deadline("2026-12-21T23:59:59+07:00")
    assert d.astimezone(timezone.utc).isoformat().startswith("2026-12-21T16:59:59")
    assert not q.past(d, datetime(2026, 12, 21, 16, 0, tzinfo=timezone.utc))
    assert q.past(d, datetime(2026, 12, 21, 17, 0, tzinfo=timezone.utc))
    assert q.parse_deadline("none") is None and not q.past(None)
    import pytest
    with pytest.raises(ValueError):
        q.parse_deadline("2026-12-21T23:59:59")                               # offset required


def test_r3_plans_optional_ordered_and_estimated(tmp_path):
    q = load_queue()
    default = q.build_plan(["e1", "e2", "e3", "e4", "e5", "sports", "baselines"], _args())
    assert not any("fields@" in j.name and ("text-fields" in j.name or "caption-fields" in j.name) for j in default)
    assert not any(j.tier in (2, 3) for j in default)                          # r3 never in a default plan
    r3 = q.build_plan(["r3x1", "r3x2"], _args())
    x1 = [j for j in r3 if j.tier == 2]; x2 = [j for j in r3 if j.tier == 3]
    assert {j.name.split("@")[0] for j in x1} == {"0.6B_text_s42_random49_text-fields", "0.6B_caption_s42_random49_caption-fields"}
    assert x2 and all(j.name.startswith("4B_viu") and j.exclusive for j in x2)
    assert q.TIER["mgcn"] < q.TIER["r3x1"] < q.TIER["r3x2"] < q.TIER["vip5"]
    # GPU-hour estimate from a pilot file: 3773 train examples at 10/s + test users at 20/s
    tune = tmp_path / "tuning"; tune.mkdir()
    (tune / "0.6B.json").write_text(json.dumps({
        "recommended": {"micro_batch_size": 8, "gradient_checkpointing": False, "score_batch_tokens": 65536, "est_vram_gb": 20},
        "train_probes": [{"ok": True, "micro_batch_size": 8, "gradient_checkpointing": False, "samples_per_s": 10.0}],
        "score_probes": [{"ok": True, "score_batch_tokens": 65536, "users_per_s": 20.0}]}))
    from llm_rerank.config import load_config
    cfg = load_config(ROOT / "configs" / "opt_e4_beauty_0.6B_text_random49_fields.yaml")
    cfg.data_dir = str(ROOT / cfg.data_dir)
    h = q.estimate_hours(cfg, str(tmp_path))
    if (ROOT / cfg.data_dir / "candidates" / "train_candidates.jsonl").exists():
        assert abs(h - (3773 / 10 + 3773 / 20) / 3600) < 1e-6
    assert q.estimate_hours(load_config(ROOT / "configs" / "opt_e3_beauty_4B_viu_random49_sentence_v1.yaml"), str(tmp_path)) is None
