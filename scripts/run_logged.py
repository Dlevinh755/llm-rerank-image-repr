"""Run ONE GPU/CPU job and record GPU name, wall time, return code and peak VRAM (whole GPU, nvidia-smi, 1 s sampling).
A lock file refuses a second job at the same time. Appends one line to <log-dir>/runs.jsonl, writes <log-dir>/<name>.log and,
on success, pushes --push paths with hf_sync.py. Returns the job's return code (non-zero push -> 90).
Usage: python scripts/run_logged.py --name X [--push outputs/...] -- python scripts/run.py --config ..."""
import argparse, fcntl, json, os, subprocess, sys, threading, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from llm_rerank.gpumon import read_gpu


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--push", nargs="*", default=[])
    ap.add_argument("--log-dir", default="outputs/logs_5090")
    ap.add_argument("cmd", nargs=argparse.REMAINDER)
    a = ap.parse_args()
    cmd = a.cmd[1:] if a.cmd and a.cmd[0] == "--" else a.cmd
    assert cmd, "no command"
    ld = ROOT / a.log_dir; ld.mkdir(parents=True, exist_ok=True)
    lock = open(ld / ".lock", "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        sys.exit("another run_logged job is running (one GPU job at a time)")
    gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
    base = read_gpu()
    if base and base[1] > 1000:
        sys.exit(f"GPU already in use ({base[1]:.0f} MB): not starting")
    peak, stop = [0.0], threading.Event()

    def watch():
        while not stop.wait(1.0):
            g = read_gpu()
            if g:
                peak[0] = max(peak[0], g[1])
    th = threading.Thread(target=watch, daemon=True); th.start()
    t0 = time.time()
    with open(ld / f"{a.name}.log", "w") as f:
        f.write("$ " + " ".join(cmd) + "\n"); f.flush()
        rc = subprocess.run(cmd, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT, env={**os.environ, "PYTHONUNBUFFERED": "1"}).returncode
    sec = time.time() - t0
    stop.set(); th.join()
    rec = {"name": a.name, "gpu": gpu, "start_utc": time.strftime("%FT%TZ", time.gmtime(t0)), "seconds": round(sec, 1),
           "peak_vram_gb_nvidia_smi": round(peak[0] / 1024, 2), "rc": rc, "cmd": cmd}
    with open(ld / "runs.jsonl", "a") as f:
        f.write(json.dumps(rec) + "\n")
    print({k: rec[k] for k in ("name", "seconds", "peak_vram_gb_nvidia_smi", "rc")}, flush=True)
    if rc == 0:
        for p in [*a.push, str(Path(a.log_dir) / f"{a.name}.log"), str(Path(a.log_dir) / "runs.jsonl")] if a.push else []:
            if subprocess.run([sys.executable, "scripts/hf_sync.py", "push", "--path", p], cwd=ROOT,
                              stdout=open(ld / "push.log", "a"), stderr=subprocess.STDOUT).returncode:
                print("PUSH FAILED", p, flush=True); sys.exit(90)
    sys.exit(rc)


if __name__ == "__main__":
    main()
