"""Tie-aware ranking metrics for ONE target per user, plus paired tests on them.

metrics.py / score.rank_of_target break ties with a stable sort (the candidate listed first wins). That is one random
draw, because the candidate order is shuffled. Here the draw is replaced by its exact expectation.

For a target with b candidates scored strictly higher and t candidates with the SAME score, a uniformly random
tie-break gives it a 1-based rank that is uniform on b+1 .. b+t+1:
  E[Recall@K] = clip(K - b, 0, t+1) / (t+1)
  E[NDCG@K]   = (1 / (t+1)) * sum_{r=b+1}^{min(K, b+t+1)} 1 / log2(r+1)
  E[MRR]      = (1 / (t+1)) * sum_{r=b+1}^{b+t+1} 1 / r          (whole candidate list, no cut-off)
Pessimistic bound: rank b+t+1 (behind every tied candidate). Optimistic bound: rank b+1.
A target that is not among the candidates (target_pos < 0) counts as a miss: every metric is 0."""
import json
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np
from scipy import stats as sst

from .metrics import KS

KINDS = ("expected", "pessimistic", "optimistic")


def tie_counts(scores, target_pos):
    """scores [N, C], target_pos [N] -> (b, t): strictly higher / tied other candidates; b = -1 for an absent target."""
    s, pos = np.asarray(scores, float), np.asarray(target_pos, int)
    if np.isnan(s).any():
        raise ValueError("NaN scores")
    ts = s[np.arange(len(s)), np.maximum(pos, 0)][:, None]
    b, t = (s > ts).sum(1), (s == ts).sum(1) - 1
    miss = pos < 0
    return np.where(miss, -1, b), np.where(miss, 0, t)


def tie_metrics(b, t, kind: str = "expected", ks: Sequence[int] = KS) -> Dict[str, np.ndarray]:
    """Per-user Recall@K, NDCG@K and MRR (exact expectation, or one of the two bounds)."""
    b, t = np.asarray(b, int), np.asarray(t, int)
    if kind == "pessimistic":
        b, t = np.where(b < 0, b, b + t), np.zeros_like(t)
    elif kind == "optimistic":
        t = np.zeros_like(t)
    elif kind != "expected":
        raise ValueError(kind)
    miss = b < 0
    b0 = np.maximum(b, 0)
    last = b0 + t + 1
    harm = np.concatenate([[0.0], np.cumsum(1.0 / np.arange(1, int(last.max(initial=1)) + 1))])      # harm[n] = 1/1 + .. + 1/n
    out = {"MRR": np.where(miss, 0.0, (harm[last] - harm[b0]) / (t + 1.0))}
    for k in ks:
        cum = np.concatenate([[0.0], np.cumsum(1.0 / np.log2(np.arange(1, k + 1) + 1.0))])    # cum[n] = DCG of ranks 1..n
        lo, hi = np.minimum(b0, k), np.minimum(b0 + t + 1, k)
        out[f"Recall@{k}"] = np.where(miss, 0.0, (hi - lo) / (t + 1.0))
        out[f"NDCG@{k}"] = np.where(miss, 0.0, (cum[hi] - cum[lo]) / (t + 1.0))
    return out


def load_tie_run(path) -> dict:
    """rankings.jsonl (file or run directory) -> users, scores, b, t, stored ranks and per-user metrics of each kind."""
    p = Path(path)
    p = p / "rankings.jsonl" if p.is_dir() else p
    with open(p, encoding="utf-8") as fh:
        rows = sorted((json.loads(line) for line in fh), key=lambda r: r["user_id"])
    if any(len(r["scores"]) != len(r["candidates"]) for r in rows):
        raise ValueError(f"{p}: scores do not cover every candidate")
    S, pos = np.array([r["scores"] for r in rows], float), np.array([r["target_pos"] for r in rows])
    return make_run([r["user_id"] for r in rows], S, pos, rank=np.array([r["rank"] for r in rows]), rows=rows)


def make_run(users, scores, target_pos, **extra) -> dict:
    b, t = tie_counts(scores, target_pos)
    return {"users": list(users), "scores": np.asarray(scores, float), "target_pos": np.asarray(target_pos),
            "b": b, "t": t, "pu": {k: tie_metrics(b, t, k) for k in KINDS}, **extra}


def subset(run: dict, mask) -> dict:
    """Same run restricted to the users selected by a boolean mask."""
    mask = np.asarray(mask)
    return {"users": [u for u, m in zip(run["users"], mask) if m], "b": run["b"][mask], "t": run["t"][mask],
            "pu": {k: {m: v[mask] for m, v in d.items()} for k, d in run["pu"].items()}}


def holm(p: Sequence[float]) -> List[float]:
    """Holm step-down adjusted p-values (same order as the input)."""
    p = np.asarray(p, float)
    order, m, out, run_max = np.argsort(p, kind="stable"), len(p), np.empty(len(p)), 0.0
    for i, j in enumerate(order):
        run_max = max(run_max, min(1.0, (m - i) * p[j]))
        out[j] = run_max
    return [float(x) for x in out]


def paired_test(a, b, n_boot: int = 10000, seed: int = 42, chunk: int = 500) -> dict:
    """stats.paired_bootstrap (same random stream, same numbers) computed in chunks to bound memory, plus Wilcoxon.
    Differences are rounded to 12 decimals so that float noise is neither a nonzero difference nor a broken |d| tie.
    p_bootstrap has a resolution of 2/n_boot: 0 is reported as 2/n_boot, i.e. read it as '<='."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    assert a.shape == b.shape, "paired test needs the same users in the same order"
    d = np.round(a - b, 12)
    rng = np.random.default_rng(seed)
    dm = np.concatenate([d[rng.integers(0, len(d), size=(min(chunk, n_boot - s), len(d)))].mean(axis=1)
                         for s in range(0, n_boot, chunk)])
    p = min(1.0, max(2.0 / n_boot, 2 * min((dm <= 0).mean(), (dm >= 0).mean())))
    pw = 1.0 if not d.any() else float(sst.wilcoxon(d, zero_method="wilcox", alternative="two-sided").pvalue)
    return {"diff": float(d.mean()), "ci_lo": float(np.quantile(dm, 0.025)), "ci_hi": float(np.quantile(dm, 0.975)),
            "p_bootstrap": float(p), "p_wilcoxon": pw}


def add_holm(rows: List[dict]) -> List[dict]:
    """Adds p_bootstrap_holm / p_wilcoxon_holm in place; `rows` is one family (one table, one metric)."""
    for key in ("p_bootstrap", "p_wilcoxon"):
        for r, q in zip(rows, holm([r[key] for r in rows])):
            r[key + "_holm"] = q
    return rows
