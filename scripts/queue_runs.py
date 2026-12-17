"""Run many jobs concurrently under a VRAM budget (and a separate CPU lane), skipping finished runs.
Why: a small model does not saturate an H100, and baselines/CPU work can overlap with LLM training.
Safety: seeds are fixed per process; concurrency does not change what a run computes (bf16 kernels may differ
in the last bits). Checkpointing: run.py skips training when the adapter exists, finished runs have metrics.json.

Plans (combine freely):  e1  e2  e3  e4  e5  sports  baselines  mgcn  vip5   + optional r3x1  r3x2
  python scripts/queue_runs.py --plan e1 --workers 2 --dry-run
  python scripts/queue_runs.py --plan e1 e5 baselines --workers 3 --cpu-workers 2
VRAM estimates come from outputs/tuning/<size>.json (scripts/pilot_tune.py); without it conservative guesses are used
(0.6B 24 GB, 1.7B 40 GB, 4B 70 GB) so at most one big job runs at a time. A job is launched when
    est <= min(total - sum(est of running jobs), total - used_now) - safety,
or when no GPU job is running (so an over-estimated job can never block the queue forever).
E5 (lrurec50) jobs wait until the matching random49 adapter exists.
Optional R3 runs (configs opt_*, never in a default plan): r3x1 (0.6B text/caption with the "fields" format, ~1 h) and
r3x2 (4B E2 + E3 variants, ~3-4 h). Tiers: core jobs -> MGCN -> r3x1 -> r3x2 -> VIP5 (always last). The GPU-hour
estimate of each optional plan (from outputs/tuning/<size>.json of pilot_tune.py) is printed before the queue starts.
Optional baselines run in tiers after everything else: MGCN (tier 1, part of plan "baselines"; also plan "mgcn" alone)
once no core job is running or runnable (so never next to an LLM run), then VIP5
(tier 2). MGCN has a deadline (--mgcn-deadline, default 2026-12-21 23:59 Vietnam time): not started after it, and
killed if still running at it; it is then reported as "dropped (deadline)" and left out of Table 5.
Efficiency (R7): LLM runs are EXCLUSIVE by default - an LLM job only starts on an empty GPU and nothing else is put
on the GPU while it runs, so its timings/VRAM are clean. GPU baselines may share the GPU with each other; CPU jobs
(Random, Popularity) run alongside anything. --parallel-llm lifts this (faster, but efficiency numbers become shared:
every run records concurrent_gpu_jobs in efficiency.json and aggregate.py warns about runs with a value > 1).
Backup: --backup-cmd "rclone copy {run_dir} remote:llm-rerank/{run_dir}" runs after EVERY finished job (also failed
ones); a failing backup is logged and never stops the queue. Progress (launch / finish / rc / minutes / backup rc) is
appended live to outputs/logs/queue_progress.log. Jobs whose dependency can never appear
(e.g. its training job failed) are reported and skipped when nothing else can progress."""
import argparse, json, os, shlex, subprocess, sys, time
from datetime import datetime, timezone
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from llm_rerank.config import load_config
from llm_rerank.gpumon import read_gpu
from llm_rerank.tuning import tuning_path

DEFAULT_EST = {"0.6B": 24.0, "1.7B": 40.0, "4B": 70.0}
SIZE_ORDER = {"0.6B": 0, "1.7B": 1, "4B": 2}
MODE_ORDER = {"text": 0, "caption": 1, "viu": 2}


@dataclass
class Job:
    name: str
    cmd: List[str]
    lane: str = "gpu"                    # gpu | cpu
    est_gb: float = 0.0
    depends: List[Path] = field(default_factory=list)
    done: Optional[Path] = None          # <run_dir>/metrics.json
    log: Optional[Path] = None
    exclusive: bool = False              # GPU job that must be alone on the GPU (LLM runs, for clean efficiency)
    tier: int = 0                        # 1 MGCN, 2 r3x1, 3 r3x2, 4 VIP5; a tier starts only when no lower tier can run
    deadline: Optional[datetime] = None  # optional job not started after it, killed if still running at it
    proc: Optional[subprocess.Popen] = None
    t0: float = 0.0


def est_vram(size: str, out_root: str) -> float:
    p = tuning_path(size, out_root)
    if p.exists():
        return float(json.loads(p.read_text())["recommended"]["est_vram_gb"])
    return DEFAULT_EST[size]


TIER = {"mgcn": 1, "r3x1": 2, "r3x2": 3, "vip5": 4}
R3_GLOBS = {"r3x1": ["opt_e4_*.yaml"], "r3x2": ["opt_e2_*.yaml", "opt_e3_*.yaml"]}


def _count_lines(path: Path) -> Optional[int]:
    try:
        with open(path) as f:
            return sum(1 for _ in f)
    except OSError:
        return None


def estimate_hours(cfg, out_root) -> Optional[float]:
    """GPU hours of one LLM run from the pilot (pilot_tune.py) throughput: train examples / samples-per-s at the
    recommended micro-batch + scored users / users-per-s. Probes used the LONGEST prompts, so this is pessimistic.
    None when no pilot file or no candidate files."""
    p = tuning_path(cfg.size, out_root)
    if not p.exists():
        return None
    t = json.loads(p.read_text()); rec = t["recommended"]
    tr = next((r for r in t["train_probes"] if r.get("ok") and r["micro_batch_size"] == rec["micro_batch_size"]
               and r["gradient_checkpointing"] == rec["gradient_checkpointing"]), None)
    sc = next((r for r in t["score_probes"] if r.get("ok") and r["score_batch_tokens"] == rec["score_batch_tokens"]), None)
    d = Path(cfg.data_dir) / "candidates"
    n_tr, n_sc = _count_lines(d / "train_candidates.jsonl"), _count_lines(d / cfg.candidate_file())
    if tr is None or sc is None or n_tr is None or n_sc is None:
        return None
    train = 0 if cfg.candidates == "lrurec50" else n_tr / tr["samples_per_s"]
    return (train + n_sc / sc["users_per_s"]) / 3600


def plan_estimate(plan, out_root) -> str:
    cfgs = [load_config(f) for g in R3_GLOBS[plan] for f in sorted((ROOT / "configs").glob(g))]
    if not cfgs:
        return f"{plan}: no configs (run make_configs.py)"
    hs = [estimate_hours(c, out_root) for c in cfgs]
    known = [h for h in hs if h is not None]
    txt = (f"{plan}: {len(cfgs)} runs, estimated {sum(known):.1f} GPU h" if known
           else f"{plan}: {len(cfgs)} runs, no estimate yet")
    if len(known) < len(hs):
        txt += f" (+{len(hs) - len(known)} run(s) without a pilot estimate: run pilot_tune.py for their size)"
    return txt


def llm_jobs(patterns, out_root, py, exclusive=True, tier=0) -> List[Job]:
    cfgs = []
    for pat in patterns:
        for f in sorted((ROOT / "configs").glob(pat)):
            if f.name.startswith("smoke_"):
                continue
            cfgs.append((f, load_config(f)))
    cfgs.sort(key=lambda fc: (fc[1].candidates == "lrurec50", fc[1].dataset, SIZE_ORDER[fc[1].size],
                              MODE_ORDER[fc[1].mode], fc[0].name))
    jobs = []
    for f, c in cfgs:
        out = c.out_dir(out_root)
        dep = []
        if c.candidates == "lrurec50":
            src = Path(c.adapter_from) if c.adapter_from else out.parent / f"{c.size}_{c.mode}_s{c.seed}_random49" / "adapter"
            dep = [src / "adapter_config.json"]
        jobs.append(Job(c.run_name + f"@{c.dataset}", [py, "scripts/run.py", "--config", str(f), "--out-root", out_root],
                        "gpu", est_vram(c.size, out_root), dep, out / "metrics.json", Path(out_root) / "logs" / f"{c.dataset}_{c.run_name}.log",
                        exclusive=exclusive, tier=tier))
    return jobs


def baseline_jobs(data, out_root, py, vip5_py, dataset) -> List[Job]:
    base = Path(out_root) / dataset
    clip = Path(data) / "features" / "clip_vitb32.npz"
    def j(method, lane, est, dep=()):
        return Job(f"base-{method}@{dataset}", [py, "scripts/run_baseline.py", "--method", method, "--data", data, "--out-root", out_root]
                   + (["--device", "cpu"] if lane == "cpu" else []), lane, est, list(dep),
                   base / f"base-{method}_s42_random49" / "metrics.json", Path(out_root) / "logs" / f"{dataset}_base-{method}.log")
    return [j("random", "cpu", 0), j("popularity", "cpu", 0), j("lrurec", "gpu", 3, [Path(data) / "candidates" / "lrurec_model.pt"]),
            j("vbpr", "gpu", 4, [clip]), j("mmgcn", "gpu", 6, [clip])]


def mgcn_job(data, out_root, py, dataset, deadline) -> Job:
    """MGCN (Yu et al. 2023): optional, after the core baselines and before VIP5, with a deadline."""
    clip = Path(data) / "features" / "clip_vitb32.npz"
    return Job(f"base-mgcn@{dataset}", [py, "scripts/run_baseline.py", "--method", "mgcn", "--data", data, "--out-root", out_root],
               "gpu", 6.0, [clip, Path(data) / "features" / "text_minilm.npz"],
               Path(out_root) / dataset / "base-mgcn_s42_random49" / "metrics.json",
               Path(out_root) / "logs" / f"{dataset}_base-mgcn.log", tier=TIER["mgcn"], deadline=deadline)


def parse_deadline(s: str) -> Optional[datetime]:
    if not s or s.lower() == "none":
        return None
    d = datetime.fromisoformat(s)
    if d.tzinfo is None:
        raise ValueError("deadline needs a UTC offset, e.g. 2026-12-21T23:59:59+07:00")
    return d


def vip5_job(data, out_root, vip5_py, dataset) -> Job:
    clip = Path(data) / "features" / "clip_vitb32.npz"
    return Job(f"base-vip5@{dataset}", [vip5_py, "scripts/run_vip5.py", "--data", data, "--out-root", out_root], "gpu", 30.0,
               [clip], Path(out_root) / dataset / "base-vip5_s42_random49" / "metrics.json",
               Path(out_root) / "logs" / f"{dataset}_base-vip5.log", tier=TIER["vip5"])


def build_plan(plans, a) -> List[Job]:
    py = a.python
    ex = not getattr(a, "parallel_llm", False)
    jobs: List[Job] = []
    if "e1" in plans: jobs += llm_jobs(["beauty_*_random49.yaml"], a.out_root, py, ex)
    if "e3" in plans: jobs += llm_jobs(["beauty_0.6B_viu_random49_*.yaml"], a.out_root, py, ex)
    if "e2" in plans: jobs += llm_jobs(["e2_*.yaml"], a.out_root, py, ex)
    if "e4" in plans: jobs += llm_jobs(["e4_*.yaml"], a.out_root, py, ex)
    if "sports" in plans: jobs += llm_jobs(["sports_*_random49.yaml"], a.out_root, py, ex)
    if "e5" in plans: jobs += llm_jobs(["beauty_*_lrurec50.yaml"], a.out_root, py, ex)
    if "baselines" in plans: jobs += baseline_jobs(a.data, a.out_root, py, a.vip5_python, "beauty")
    if "baselines" in plans or "mgcn" in plans: jobs.append(mgcn_job(a.data, a.out_root, py, "beauty", parse_deadline(getattr(a, "mgcn_deadline", "none"))))
    for r3 in ("r3x1", "r3x2"):                   # optional, only when asked for explicitly
        if r3 in plans: jobs += llm_jobs(R3_GLOBS[r3], a.out_root, py, ex, TIER[r3])
    if "vip5" in plans: jobs.append(vip5_job(a.data, a.out_root, a.vip5_python, "beauty"))
    seen, uniq = set(), []
    for j in jobs:                                   # drop duplicates if plans overlap (keep first occurrence)
        if j.name not in seen:
            seen.add(j.name); uniq.append(j)
    return uniq


def runnable(j: Job) -> bool:
    return all(d.exists() for d in j.depends)


def lower_tier_busy(j: Job, running: List[Job], pending: List[Job]) -> bool:
    """True while any job of a lower tier is running or could start now."""
    return any(r.tier < j.tier for r in running) or any(p.tier < j.tier and runnable(p) for p in pending)


def past(deadline: Optional[datetime], now: Optional[datetime] = None) -> bool:
    return deadline is not None and (now or datetime.now(timezone.utc)) >= deadline


def write_state(path: Path, running: List[Job]):
    """Names of the GPU jobs running now; children read it (LLMRR_QUEUE_STATE) to record concurrent_gpu_jobs."""
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps([r.name for r in running if r.lane == "gpu"]))
    os.replace(tmp, path)


def run_dir(job: Job) -> Optional[Path]:
    return job.done.parent if job.done else None


def backup_command(template: Optional[str], job: Job) -> Optional[str]:
    if not template or run_dir(job) is None:
        return None
    return template.replace("{run_dir}", shlex.quote(run_dir(job).as_posix()))


class Progress:
    """Append-only, flushed after every line, so the log survives a crash or a killed instance."""

    def __init__(self, path: Path):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)

    def __call__(self, msg: str):
        line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
        print(line, flush=True)
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(line + "\n")


def run_backup(template: Optional[str], job: Job, log: Progress, timeout: float = 3600) -> Optional[int]:
    cmd = backup_command(template, job)
    if cmd is None:
        return None
    try:
        r = subprocess.run(cmd, shell=True, cwd=ROOT, capture_output=True, text=True, timeout=timeout)
        rc = r.returncode
        if rc != 0:
            log(f"BACKUP FAILED {job.name} rc={rc}: {(r.stderr or r.stdout).strip()[-300:]}")
    except Exception as e:                       # timeout, missing binary...: log and carry on
        rc = -1
        log(f"BACKUP FAILED {job.name}: {e!r}")
    log(f"backup {job.name} rc={rc}")
    return rc


def can_launch(job: Job, running: List[Job], a) -> bool:
    gpu_run = [r for r in running if r.lane == "gpu"]
    if job.lane == "cpu":
        return len([r for r in running if r.lane == "cpu"]) < a.cpu_workers
    if len(gpu_run) >= a.workers:
        return False
    if not gpu_run:
        return True                                  # never starve the queue because of an estimate
    if job.exclusive or any(r.exclusive for r in gpu_run):
        return False                                 # LLM runs never share the GPU (clean efficiency numbers)
    g = read_gpu()
    if g is None:
        return False                                 # cannot see memory: stay sequential
    total_gb, used_gb = g[2] / 1024, g[1] / 1024
    avail = min(total_gb - sum(r.est_gb for r in gpu_run), total_gb - used_gb) - a.safety_gb
    return job.est_gb <= avail


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", nargs="+", required=True, choices=["e1", "e2", "e3", "e4", "e5", "sports", "baselines", "mgcn", "vip5", "r3x1", "r3x2"])
    ap.add_argument("--workers", type=int, default=2, help="max concurrent GPU jobs")
    ap.add_argument("--cpu-workers", type=int, default=2)
    ap.add_argument("--safety-gb", type=float, default=4.0)
    ap.add_argument("--stagger", type=float, default=120.0, help="seconds between GPU launches (model load + first steps)")
    ap.add_argument("--poll", type=float, default=10.0)
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--vip5-python", default=sys.executable, help="python of the VIP5 virtualenv")
    ap.add_argument("--data", default="data/processed/beauty")
    ap.add_argument("--out-root", default="outputs")
    ap.add_argument("--force", action="store_true", help="rerun jobs that already have metrics.json")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--mgcn-deadline", default="2026-12-21T23:59:59+07:00",
                    help='ISO time with offset after which MGCN is dropped; "none" = no deadline')
    ap.add_argument("--parallel-llm", action="store_true",
                    help="let LLM runs share the GPU (faster; efficiency numbers are then NOT clean)")
    ap.add_argument("--backup-cmd", default=None,
                    help='shell command run after each job, {run_dir} is replaced, e.g. "rclone copy {run_dir} r:bk/{run_dir}"')
    a = ap.parse_args()
    jobs = build_plan(a.plan, a)
    for r3 in ("r3x1", "r3x2"):
        if r3 in a.plan:
            print("ESTIMATE", plan_estimate(r3, a.out_root))
    if a.dry_run:
        for j in jobs:
            state = "DONE" if (j.done and j.done.exists() and not a.force) else "todo"
            extra = (f" tier={j.tier}" if j.tier else "") + (f" deadline={j.deadline.isoformat()}" if j.deadline else "")
            print(f"[{state}] {j.lane:3}{' excl' if j.exclusive else '     '} est {j.est_gb:5.1f} GB  {j.name}{extra}  deps={[str(d) for d in j.depends]}")
            if a.backup_cmd:
                print(f"        backup after: {backup_command(a.backup_cmd, j)}")
        return
    (Path(a.out_root) / "logs").mkdir(parents=True, exist_ok=True)
    log = Progress(Path(a.out_root) / "logs" / "queue_progress.log")
    state = (Path(a.out_root) / "logs" / "running_gpu_jobs.json").resolve()
    write_state(state, [])
    log(f"queue start: plans={a.plan} jobs={len(jobs)} workers={a.workers} cpu_workers={a.cpu_workers} backup={a.backup_cmd!r}")
    pending, running, results = list(jobs), [], {}
    last_gpu = 0.0
    try:
        while pending or running:
            for j in list(running):
                if past(j.deadline) and j.proc.poll() is None:
                    j.proc.terminate()
                    try:
                        j.proc.wait(timeout=60)
                    except subprocess.TimeoutExpired:
                        j.proc.kill()
                    running.remove(j); write_state(state, running)
                    results[j.name] = {"rc": "dropped (deadline, killed)", "minutes": round((time.time() - j.t0) / 60, 1)}
                    log(f"DROPPED {j.name}: still running at its deadline {j.deadline.isoformat()} -> killed, not in Table 5")
                    continue
                rc = j.proc.poll()
                if rc is not None:
                    running.remove(j); write_state(state, running)
                    results[j.name] = {"rc": rc, "minutes": round((time.time() - j.t0) / 60, 1)}
                    log(f"finished {j.name} rc={rc} ({results[j.name]['minutes']} min)")
                    results[j.name]["backup_rc"] = run_backup(a.backup_cmd, j, log)
            launched = False
            for j in list(pending):
                if j.done and j.done.exists() and not a.force:
                    pending.remove(j); results[j.name] = {"rc": "skipped (already done)", "minutes": 0}
                    log(f"skip {j.name} (metrics.json exists)"); continue
                if past(j.deadline):
                    pending.remove(j); results[j.name] = {"rc": "dropped (deadline)", "minutes": 0}
                    log(f"DROPPED {j.name}: deadline {j.deadline.isoformat()} passed before it could start"); continue
                if not runnable(j):
                    continue
                if j.tier and lower_tier_busy(j, running, pending):
                    continue                         # optional tiers wait: core jobs first, then MGCN, then VIP5
                if j.lane == "gpu" and time.time() - last_gpu < a.stagger and any(r.lane == "gpu" for r in running):
                    continue
                if can_launch(j, running, a):
                    j.log.parent.mkdir(parents=True, exist_ok=True)
                    running.append(j); write_state(state, running)            # visible to the child from its start
                    j.proc = subprocess.Popen(j.cmd, cwd=ROOT, stdout=open(j.log, "w"), stderr=subprocess.STDOUT,
                                              env={**os.environ, "PYTHONUNBUFFERED": "1", "LLMRR_QUEUE_STATE": str(state)})
                    j.t0 = time.time(); pending.remove(j); launched = True
                    if j.lane == "gpu": last_gpu = time.time()
                    log(f"launched {j.name} (est {j.est_gb} GB) -> {j.log}")
            if not running and pending and not launched:
                blocked = [j.name for j in pending]
                log(f"NOTHING can progress (missing dependencies?): {blocked}")
                for n in blocked:
                    results[n] = {"rc": "blocked", "minutes": 0}
                break
            time.sleep(a.poll)
    except KeyboardInterrupt:
        log("interrupted: terminating children")
        for j in running:
            j.proc.terminate()
    (Path(a.out_root) / "logs" / "queue_summary.json").write_text(json.dumps(results, indent=1))
    ok_rc = (0, "skipped (already done)", "dropped (deadline)", "dropped (deadline, killed)")   # dropping is planned
    bad = {k: v for k, v in results.items() if v["rc"] not in ok_rc}
    log(f"queue done: {len(results) - len(bad)} ok/skipped, {len(bad)} problem(s): {list(bad)}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
