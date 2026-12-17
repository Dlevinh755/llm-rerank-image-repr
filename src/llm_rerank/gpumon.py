"""Background GPU/CPU utilisation sampler (nvidia-smi, optional psutil). No-op when nvidia-smi is missing.
Writes <out>/gpu_util.csv and returns per-phase summaries so under-used hardware shows up in efficiency.json.
NOTE: GPU numbers are for the whole GPU, not for one process: with parallel jobs they are shared."""
import json
import os
import subprocess
import threading
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

QUERY = ["nvidia-smi", "-i", "0", "--query-gpu=utilization.gpu,memory.used,memory.total",
         "--format=csv,noheader,nounits"]


def read_gpu() -> Optional[tuple]:
    """(util %, used MB, total MB) of GPU 0 or None."""
    try:
        out = subprocess.check_output(QUERY, text=True, stderr=subprocess.DEVNULL, timeout=5).strip().splitlines()[0]
        u, m, t = (float(x) for x in out.split(","))
        return u, m, t
    except Exception:
        return None


def count_gpu_jobs():
    """(number of GPU jobs running now, source). Source 'queue' = scripts/queue_runs.py state file (reliable);
    'nvidia-smi' = compute processes on GPU 0 (often empty inside containers); None when unknown."""
    st = os.environ.get("LLMRR_QUEUE_STATE")
    if st:
        try:
            return max(1, len(json.loads(open(st).read()))), "queue"
        except Exception:
            pass
    try:
        out = subprocess.check_output(["nvidia-smi", "-i", "0", "--query-compute-apps=pid", "--format=csv,noheader"],
                                      text=True, stderr=subprocess.DEVNULL, timeout=5)
        n = len([l for l in out.splitlines() if l.strip()])
        if n:
            return n, "nvidia-smi"
    except Exception:
        pass
    return None, None


def summarize(samples: List[dict]) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for ph in sorted({s["phase"] for s in samples}):
        sub = [s for s in samples if s["phase"] == ph]
        u = np.array([s["util"] for s in sub])
        out[f"gpu_util_mean_{ph}"] = float(u.mean())
        out[f"gpu_util_p10_{ph}"] = float(np.percentile(u, 10))
        out[f"gpu_mem_max_gb_{ph}"] = float(max(s["mem_mb"] for s in sub) / 1024)
        cpu = [s["cpu"] for s in sub if s.get("cpu") is not None]
        if cpu:
            out[f"cpu_util_mean_{ph}"] = float(np.mean(cpu))
    return out


class GpuMonitor:
    def __init__(self, csv_path, interval: float = 5.0):
        self.path, self.interval = Path(csv_path), interval
        self.phase, self.samples = "setup", []
        self.jobs_max, self.jobs_source = None, None
        self._stop = threading.Event()
        self._th = None
        self._enabled = read_gpu() is not None

    def start(self):
        if not self._enabled:
            return self
        try:
            import psutil
            psutil.cpu_percent(None)
            self._psutil = psutil
        except Exception:
            self._psutil = None
        self._t0 = time.time()
        self._th = threading.Thread(target=self._loop, daemon=True)
        self._th.start()
        return self

    def _count(self):
        n, src = count_gpu_jobs()
        if n is not None:
            self.jobs_max = n if self.jobs_max is None else max(self.jobs_max, n)
            self.jobs_source = self.jobs_source or src

    def mark(self, phase: str):
        self.phase = phase
        self._count()

    def _loop(self):
        with open(self.path, "w") as f:
            f.write("t_sec,phase,gpu_util,gpu_mem_mb,cpu_util\n")
            while not self._stop.wait(self.interval):
                g = read_gpu()
                if g is None:
                    continue
                if self.phase in ("train", "score"):
                    self._count()
                cpu = self._psutil.cpu_percent(None) if self._psutil else None
                s = {"t": time.time() - self._t0, "phase": self.phase, "util": g[0], "mem_mb": g[1], "cpu": cpu}
                self.samples.append(s)
                f.write(f"{s['t']:.1f},{s['phase']},{g[0]},{g[1]},{'' if cpu is None else cpu}\n")
                f.flush()

    def stop(self) -> Dict[str, float]:
        """Utilisation summary + concurrent_gpu_jobs (max number of GPU jobs seen during train/score;
        None = unknown, e.g. run by hand without nvidia-smi process info)."""
        self._count()
        out = {"concurrent_gpu_jobs": self.jobs_max, "concurrent_gpu_jobs_source": self.jobs_source}
        if self._th is None:
            return out
        self._stop.set()
        self._th.join(timeout=10)
        return {**(summarize(self.samples) if self.samples else {}), **out}
