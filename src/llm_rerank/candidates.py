"""Fixed candidate sets, generated once and shared by every model size and mode.

Files (JSONL, one user per line):
  train_candidates.jsonl : target = last train item, history = <=5 items before it,
                           + 49 uniform negatives from items the user never interacted with.
  test_random49.jsonl    : target = test item, history = last 5 items before it (train+val),
                           + 49 uniform negatives (same exclusion rule).
  test_lrurec50.jsonl    : LRURec top-50 (history masked). Target may be absent
                           (target_pos = -1 -> counted as a miss).
Candidate order is shuffled with a per-(split,user) seeded RNG, so the target position is
uniform over 0..49 and the files are bit-reproducible.
Negative exclusion = the user's FULL interaction set (train+val+test), the standard
"items the user has not interacted with" rule; documented in README.
"""
import json
from pathlib import Path
from typing import Dict, List

import numpy as np

HIST_LEN = 5
N_NEG = 49
SPLIT_CODE = {"train": 1, "test_random49": 2, "test_lrurec50": 3, "val_random49": 4}


def _rng(seed: int, split: str, uid: int) -> np.random.Generator:
    return np.random.default_rng([seed, SPLIT_CODE[split], int(uid)])


def sample_negatives(rng, all_items: np.ndarray, exclude: set, n: int) -> List[int]:
    pool = all_items[~np.isin(all_items, np.fromiter(exclude, dtype=np.int64))]
    if len(pool) < n:
        raise ValueError(f"only {len(pool)} negatives available, need {n}")
    return [int(x) for x in rng.choice(pool, size=n, replace=False)]


def _record(uid, history, target, cands, split):
    pos = cands.index(target) if target in cands else -1
    return {"user_id": int(uid), "history": [int(h) for h in history],
            "target": int(target), "candidates": [int(c) for c in cands], "target_pos": pos}


def build_train_candidates(splits: Dict[int, dict], n_items: int, seed=42, hist_len=HIST_LEN, n_neg=N_NEG):
    all_items = np.arange(1, n_items + 1, dtype=np.int64)
    rows = []
    for uid in sorted(splits):
        s = splits[uid]
        seq = s["train"]
        target, history = seq[-1], seq[:-1][-hist_len:]
        rng = _rng(seed, "train", uid)
        exclude = set(s["train"]) | set(s["val"]) | set(s["test"])
        cands = [target] + sample_negatives(rng, all_items, exclude, n_neg)
        rng.shuffle(cands)
        rows.append(_record(uid, history, target, [int(c) for c in cands], "train"))
    return rows


def build_test_random49(splits, n_items, seed=42, hist_len=HIST_LEN, n_neg=N_NEG):
    all_items = np.arange(1, n_items + 1, dtype=np.int64)
    rows = []
    for uid in sorted(splits):
        s = splits[uid]
        target = s["test"][0]
        history = (s["train"] + s["val"])[-hist_len:]
        rng = _rng(seed, "test_random49", uid)
        exclude = set(s["train"]) | set(s["val"]) | set(s["test"])
        cands = [target] + sample_negatives(rng, all_items, exclude, n_neg)
        rng.shuffle(cands)
        rows.append(_record(uid, history, target, [int(c) for c in cands], "test_random49"))
    return rows


def build_val_random49(splits, n_items, seed=42, hist_len=HIST_LEN, n_neg=N_NEG):
    """Validation candidates (target = val item, 49 negatives, same exclusion rule). Used ONLY for
    early stopping of the VIP5 baseline; not stored as a file (deterministic)."""
    all_items = np.arange(1, n_items + 1, dtype=np.int64)
    rows = []
    for uid in sorted(splits):
        s = splits[uid]
        target = s["val"][0]
        history = s["train"][-hist_len:]
        rng = _rng(seed, "val_random49", uid)
        exclude = set(s["train"]) | set(s["val"]) | set(s["test"])
        cands = [target] + sample_negatives(rng, all_items, exclude, n_neg)
        rng.shuffle(cands)
        rows.append(_record(uid, history, target, [int(c) for c in cands], "val_random49"))
    return rows


def build_test_lrurec50(splits, topk: Dict[int, List[int]], hist_len=HIST_LEN):
    """topk: uid -> LRURec top-50 item ids (already excluding history). Order = LRURec
    rank order is NOT kept: candidates are shuffled so position carries no signal."""
    rows = []
    for uid in sorted(splits):
        s = splits[uid]
        target = s["test"][0]
        history = (s["train"] + s["val"])[-hist_len:]
        cands = list(topk[uid])
        assert len(cands) == 50 and len(set(cands)) == 50
        _rng(42, "test_lrurec50", uid).shuffle(cands)
        rows.append(_record(uid, history, target, cands, "test_lrurec50"))
    return rows


def subset(rows, n, seed):
    """Seeded random subset of n rows in the original order (smoke tests); None = all rows."""
    if n is None or n >= len(rows):
        return rows
    rng = np.random.default_rng(seed)
    keep = sorted(rng.choice(len(rows), size=n, replace=False).tolist())
    return [rows[i] for i in keep]


def write_jsonl(rows, path: Path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def read_jsonl(path: Path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]
