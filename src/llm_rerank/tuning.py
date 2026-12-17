"""Apply measured throughput settings (from scripts/pilot_tune.py) to a run config.
Only micro_batch_size, gradient_checkpointing and score batch_tokens may change: they do not alter the effective
batch (config.train.batch_size) or any hyper-parameter, so results are mathematically equivalent (up to bf16 numerics)."""
import json
from pathlib import Path
from typing import Optional

ALLOWED = ("micro_batch_size", "gradient_checkpointing", "score_batch_tokens")


def tuning_path(size: str, out_root="outputs") -> Path:
    return Path(out_root) / "tuning" / f"{size}.json"


def apply_tuned(cfg, spec: str = "auto", out_root="outputs") -> Optional[dict]:
    """spec: 'none' | 'auto' (use outputs/tuning/<size>.json if present) | explicit path. Returns what was applied."""
    if spec == "none":
        return None
    path = tuning_path(cfg.size, out_root) if spec == "auto" else Path(spec)
    if not path.exists():
        if spec == "auto":
            return None
        raise FileNotFoundError(path)
    rec = json.loads(path.read_text())["recommended"]
    if "micro_batch_size" in rec:
        cfg.train.micro_batch_size = int(rec["micro_batch_size"])
    if "gradient_checkpointing" in rec:
        cfg.train.gradient_checkpointing = bool(rec["gradient_checkpointing"])
    if "score_batch_tokens" in rec:
        cfg.score.batch_tokens = int(rec["score_batch_tokens"])
    return {"file": str(path), **{k: rec[k] for k in ALLOWED if k in rec}}
