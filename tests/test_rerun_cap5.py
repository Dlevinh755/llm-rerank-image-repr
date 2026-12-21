"""Sports 0.6B Text / CAP with ceiling 5 (machine E): configs differ from the rerun ones only in epochs and tag; the queue runs 2 jobs."""
import re

import yaml

from test_rerun_queues import ROOT, check_dirs, names, simulate

CAP5 = ["sports_0.6B_text_cap5", "sports_0.6B_caption_cap5"]


def flat(d, p=""):
    return {k2: v2 for k, v in d.items() for k2, v2 in (flat(v, f"{p}{k}.").items() if isinstance(v, dict) else [(p + k, v)])}


def test_cap5_configs_differ_only_in_epochs_and_tag():
    for n in CAP5:
        new = flat(yaml.safe_load((ROOT / "configs/rerun" / f"{n}.yaml").read_text()))
        old = flat(yaml.safe_load((ROOT / "configs/rerun" / f"{n[:-5]}.yaml").read_text()))
        assert new.keys() == old.keys()
        assert {k for k in new if new[k] != old[k]} == {"tag", "train.epochs"}, n
        assert (new["tag"], new["train.epochs"], old["tag"], old["train.epochs"]) == ("rerun_cap5", 5, "rerun", 3)


def test_cap5_queue_runs_exactly_the_two_jobs(tmp_path):
    jobs, log, calls = simulate(tmp_path, "E", script="session_rerun_cap5.sh", M="E")
    assert names(jobs) == CAP5 and "QUEUE E SPORTS 0.6B CAP5 DONE" in log
    assert [j[1] for j in jobs] == [f"outputs/sports/0.6B_{m}_s42_random49_rerun_cap5" for m in ("text", "caption")]
    check_dirs(jobs)
    assert all(f"--config configs/rerun/{n}.yaml --tuned none" in "\n".join(calls) for n in CAP5)


def test_cap5_budget_is_4_usd(tmp_path):
    jobs, log, _ = simulate(tmp_path, "E", script="session_rerun_cap5.sh", M="E", used=int(4 / 0.54 * 3600) - 700)
    assert jobs == [] and "budget of 4 USD reached" in log
    assert re.search(r"machine cost so far: 3\.(89|9)", log)
