"""Simulation of the four rerun queues with stub python / git / vastai / sleep (no GPU, no network, no real credential)."""
import os
import re
import shutil
import subprocess
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
BASH = shutil.which("bash") if os.name != "nt" else next(
    (p for p in (r"C:\Program Files\Git\bin\bash.exe", r"C:\Program Files\Git\usr\bin\bash.exe") if Path(p).exists()), None)
pytestmark = pytest.mark.skipif(BASH is None, reason="bash not found")

STUBS = {
    "python": r'''echo "python $*" >> "$CALLS"
case "$*" in
  *run_logged.py*) n=$(echo "$*" | sed 's/.*--name \([^ ]*\) .*/\1/'); out=$(echo "$*" | sed 's/.*--push \([^ ]*\) .*/\1/')
     echo "$n $out" >> "$JOBS"; [ "$n" = "$FAIL_JOB" ] && exit 1; mkdir -p "$out"; exit 0;;
  *"rerun_gate.py read06"*) c=$(cat "$POLLS" 2> /dev/null || echo 0); echo $((c + 1)) > "$POLLS"
     [ "$c" -lt 2 ] && { echo "no gate file yet"; exit 2; }; echo "{gate}"; exit "$GATE_RC";;
  *"rerun_gate.py ceiling17"*) echo "$CEIL17"; exit 0;;
  *"rerun_gate.py gate06"*) exit "$GATE_RC";;
esac
exit 0''',
    "git": 'echo "git $*" >> "$CALLS"; exit 0',
    "vastai": 'echo "vastai $*" >> "$CALLS"; exit 0',
    "huggingface-cli": "exit 1",
    "sleep": '[ "$1" -gt 650 ] && exec /usr/bin/sleep 25; exit 0',
}


def simulate(tmp_path, machine, used=0, **env):
    root, stub, home = tmp_path / "repo", tmp_path / "stub", tmp_path / "home"
    (root / "scripts").mkdir(parents=True); stub.mkdir(); home.mkdir()
    for f in ("rerun_lib.sh", f"session_rerun_{machine}.sh"):
        (root / "scripts" / f).write_bytes((ROOT / "scripts" / f).read_bytes().replace(b"\r\n", b"\n"))
    for n, body in STUBS.items():
        (stub / n).write_bytes(("#!/bin/bash\n" + body + "\n").encode()); (stub / n).chmod(0o755)
    (home / ".git-credentials").write_text("secret")
    files = {k: (tmp_path / v).as_posix() for k, v in {"CALLS": "calls", "JOBS": "jobs", "POLLS": "polls"}.items()}
    e = {**os.environ, "HOME": home.as_posix(), "HF_HOME": (home / "hf").as_posix(), "STUB": stub.as_posix(), "FAIL_JOB": "-",
         "GATE_RC": "0", "CEIL17": "3", "CONTAINER_ID": "1", "CONTAINER_API_KEY": "k", "RERUN_T0": str(int(time.time()) - used), **files, **env}
    cmd = ('S=$(cd "$STUB" && pwd); export PATH="$S:$PATH"; for c in python git vastai sleep; do '
           '[ "$(command -v $c)" = "$S/$c" ] || exit 99; done; exec bash scripts/session_rerun_%s.sh' % machine)
    with open(tmp_path / "out.txt", "w") as f:              # a file, not a pipe: the watchdog outlives the queue
        rc = subprocess.run([BASH, "-c", cmd], cwd=root, env=e, stdout=f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, timeout=300).returncode
    assert rc == 0, (tmp_path / "out.txt").read_text()
    read = lambda p: Path(p).read_text().splitlines() if Path(p).exists() else []
    log = (root / f"outputs/logs_rerun/{machine}_progress.log").read_text()
    calls = read(files["CALLS"])
    # every ending pushes all outputs, checks the Hub, pushes git, removes the credentials and stops the instance
    text = "\n".join(calls)
    assert f"hf_sync.py push --stage outputs --name outputs__rerun_{machine}" in text
    assert f"hf_sync.py verify-remote --stage outputs --name outputs__rerun_{machine}" in text
    assert "git push -q origin HEAD:claude/rerun" in text and "from huggingface_hub import logout" in text
    assert "vastai stop instance 1 --api-key k" in text and not (home / ".git-credentials").exists()
    assert text.index("push --stage outputs") < text.index("logout") < text.index("vastai stop")
    return [j.split() for j in read(files["JOBS"])], log, calls


def names(jobs):
    return [j[0] for j in jobs]


E24_A = ["e3_beauty_0.6B_viu_sentence_v1", "e2_beauty_0.6B_viu_len-matched"]
E24_D = ["e3_beauty_0.6B_viu_structured", "e4_beauty_0.6B_viu_fields"]
D_JOBS = ["smoke_beauty_0.6B_text", "beauty_0.6B_text", "beauty_0.6B_caption", "beauty_0.6B_viu", "beauty_0.6B_text_s43",
          "beauty_0.6B_caption_s43", "beauty_0.6B_text_s44", "beauty_0.6B_caption_s44"] + [
    f"zeroshot_beauty_{s}_{m}" for s in ("0.6B", "1.7B", "4B") for m in ("text", "caption")] + E24_D


def check_dirs(jobs):
    """The run directory given to each job is the one its config writes to."""
    from llm_rerank.config import load_config
    for n, out in jobs:
        f = ROOT / "configs/rerun" / f"{n}.yaml"
        if f.exists():
            assert load_config(f).out_dir().as_posix() == out, n
        else:
            assert n == "vip5_shuffle_ids"


def test_a_waits_for_the_gate(tmp_path):
    jobs, log, _ = simulate(tmp_path, "A")
    assert names(jobs) == ["sports_4B_caption"] + E24_A and log.count("no gate file yet") == 2 and "QUEUE A ALL DONE" in log
    check_dirs(jobs)


def test_a_skips_e2_e4_when_the_gate_is_invalid(tmp_path):
    jobs, log, _ = simulate(tmp_path, "A", GATE_RC="1")
    assert names(jobs) == ["sports_4B_caption"] and "E2/E3 variants not run" in log


def test_b(tmp_path):
    jobs, log, calls = simulate(tmp_path, "B")
    assert names(jobs) == ["beauty_4B_text", "beauty_4B_caption", "beauty_4B_viu", "vip5_shuffle_ids"]
    v = next(c for c in calls if "--name vip5_shuffle_ids" in c)
    assert "--patience 3" in v and "--shuffle-ids" in v
    check_dirs(jobs)


@pytest.mark.parametrize("ceiling,x", [("3", ""), ("4", "_ep4")])
def test_c_ceiling_applies_to_all_modes_and_e5(tmp_path, ceiling, x):
    jobs, _, _ = simulate(tmp_path, "C", CEIL17=ceiling)
    want = ["beauty_1.7B_text"] + (["beauty_1.7B_text_ep4"] if x else []) + [f"beauty_1.7B_{m}{x}" for m in ("caption", "viu")]
    want += [f"e5_beauty_1.7B_{m}{x}" for m in ("text", "caption", "viu")] + ["sports_0.6B_text", "sports_0.6B_caption"]
    assert names(jobs) == want
    check_dirs(jobs)


def test_d(tmp_path):
    jobs, log, calls = simulate(tmp_path, "D")
    assert names(jobs) == D_JOBS and "QUEUE D ALL DONE" in log
    assert not any("status failed" in c for c in calls)
    check_dirs(jobs)


def test_d_stops_at_the_gate(tmp_path):
    jobs, log, _ = simulate(tmp_path, "D", GATE_RC="1")
    assert names(jobs) == D_JOBS[:2] and "STOPPED at the first error: 0.6B ceiling gate" in log


def test_first_error_stops_the_queue_and_tells_a(tmp_path):
    jobs, log, calls = simulate(tmp_path, "D", FAIL_JOB="smoke_beauty_0.6B_text")
    assert names(jobs) == D_JOBS[:1] and "STOPPED at the first error" in log
    assert any("rerun_gate.py status failed" in c for c in calls)


def test_budget_is_7_usd_at_054_per_hour(tmp_path):
    jobs, log, _ = simulate(tmp_path, "B", used=int(7 / 0.54 * 3600) - 700)      # inside the 900 s reserved for the final push
    assert jobs == [] and "budget of 7 USD reached" in log
    assert re.search(r"machine cost so far: 6\.(89|9)", log)
