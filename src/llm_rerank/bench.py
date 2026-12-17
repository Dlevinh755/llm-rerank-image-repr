"""Latency, token and VRAM bookkeeping + run environment info."""
import json
import platform
import subprocess
import time
from pathlib import Path
from typing import Dict, List

import numpy as np


class Timer:
    def __init__(self):
        self.t0 = None
        self.elapsed = 0.0

    def __enter__(self):
        _sync()
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, *a):
        _sync()
        self.elapsed = time.perf_counter() - self.t0


def _sync():
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.synchronize()
    except Exception:
        pass


def reset_peak():
    import torch
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()


def peak_vram_gb() -> float:
    import torch
    return torch.cuda.max_memory_allocated() / 1024 ** 3 if torch.cuda.is_available() else 0.0


def token_stats(lengths: List[int]) -> Dict[str, float]:
    a = np.asarray(lengths)
    return {"mean": float(a.mean()), "p95": float(np.percentile(a, 95)),
            "max": int(a.max()), "min": int(a.min()), "n": int(len(a))}


def hf_revision(model_id: str):
    """Commit hash of the locally cached Hub snapshot of model_id (offline, from the cache refs), or None.
    Recorded so a rerun can pin the exact weights: from_pretrained(model_id, revision=<hash>)."""
    import os
    cache = os.environ.get("HF_HUB_CACHE") or os.path.join(
        os.environ.get("HF_HOME", os.path.join(os.path.expanduser("~"), ".cache", "huggingface")), "hub")
    ref = Path(cache) / ("models--" + model_id.replace("/", "--")) / "refs" / "main"
    try:
        return ref.read_text().strip()
    except OSError:
        return None


def env_info(repo_root: Path = None, model_ids=()) -> dict:
    info = {"python": platform.python_version(), "platform": platform.platform()}
    if model_ids:
        info["hf_models"] = {m: hf_revision(m) for m in model_ids}
    try:
        import torch
        info["torch"] = torch.__version__
        info["cuda"] = torch.version.cuda
        info["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    except Exception:
        pass
    for mod in ("transformers", "peft", "trl", "numpy", "pandas", "scipy", "huggingface_hub"):
        try:
            info[mod] = __import__(mod).__version__
        except Exception:
            info[mod] = None
    try:
        info["git_commit"] = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=repo_root, stderr=subprocess.DEVNULL).decode().strip()
        dirty = subprocess.check_output(["git", "status", "--porcelain"], cwd=repo_root,
                                        stderr=subprocess.DEVNULL).decode().strip()
        info["git_dirty"] = bool(dirty)
    except Exception:
        info["git_commit"] = None  # not a git repo / no commits yet
    return info
