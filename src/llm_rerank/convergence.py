"""Training with validation after every epoch (config field val_each_epoch, off by default).

Rerun protocol (configs/rerun, 2026-12-20): from scratch, ONE schedule over all train.epochs (warmup 10 steps, cosine to
0), test_selected_only: true -> test is scored once, with the selected epoch. First used for the convergence check.

Trains train.epochs epochs (cosine schedule over ALL of them), and after every epoch saves the adapter and ranks the
validation item of every user against 49 negatives (candidates.build_val_random49: same exclusion rule, history = last
5 TRAIN items). The epoch with the best validation NDCG@10 (earliest on a tie) is the result of the run. All metrics
are exact expectations under random tie-breaking (ties.py). Without test_selected_only, test is also scored for the other
epochs, for the per-epoch table only: it is computed after the selection and never used by it.

Continuation (init_adapter + init_epochs): load a finished adapter, score it first (its epoch number = init_epochs, it is
also a candidate for the selection), then train train.epochs EXTRA epochs with a new optimizer and a new warmup + cosine
schedule. This is "n epochs, then trained further", NOT the same as training n + k epochs from scratch.

Files in the run directory: train_steps.csv (step, epoch, loss, lr; live), train_loss.json, epochs/epoch<k>/{adapter,
val_rankings.jsonl, test_rankings.jsonl}, epochs.json (per-epoch metrics + selection), val_curve.csv (validation metrics per epoch); adapter/, rankings.jsonl and
metrics.json (selected epoch, same stable-sort metrics as run.py) and metrics_ties.json (expected metrics)."""
import json
import shutil
from pathlib import Path
from typing import Dict, List

import numpy as np

from . import bench, candidates as C
from .examples import build_examples
from .metrics import metrics_from_ranks
from .score import rank_of_target, score_examples
from .store import load_splits
from .ties import tie_counts, tie_metrics
from .train import load_adapter, train_lora


def ranking_rows(rows, scores, ex) -> List[dict]:
    """Same record format as run.py (scores rounded to 5 decimals)."""
    out = []
    for r, s, e in zip(rows, scores, ex):
        assert e["user_id"] == r["user_id"]
        out.append({"user_id": r["user_id"], "candidates": r["candidates"], "scores": [round(float(x), 5) for x in s],
                    "target": r["target"], "target_pos": r["target_pos"], "rank": rank_of_target(s, r["target_pos"]),
                    "prompt_tokens": len(e["ids"])})
    return out


def expected_metrics(recs: List[dict]) -> Dict[str, float]:
    """Mean expected metrics computed from the stored scores, exactly as results/ties."""
    b, t = tie_counts([r["scores"] for r in recs], [r["target_pos"] for r in recs])
    return {k: float(v.mean()) for k, v in tie_metrics(b, t).items()}


def best_epoch(records: List[dict], metric="NDCG@10") -> int:
    """1-based epoch with the highest validation metric; the earliest one on a tie."""
    return max(records, key=lambda r: (r["val"][metric], -r["epoch"]))["epoch"]


def write_val_curve(records: List[dict], path):
    keys = list(records[0]["val"])
    lines = [",".join(["epoch", *keys])] + [",".join([str(r["epoch"]), *(f"{r['val'][k]:.6f}" for k in keys)]) for r in records]
    Path(path).write_text("\n".join(lines) + "\n")


def _free():
    import torch
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def run(cfg, model, tok, store, pcfg, label_ids, data, out, mon=None, device="cuda", log=print) -> dict:
    data, out = Path(data), Path(out)
    mark = mon.mark if mon is not None else (lambda phase: None)
    max_len = cfg.train.max_seq_length

    def examples(rows):
        return build_examples(rows, cfg.mode, store, tok, pcfg, max_len, label_ids)
    n_train = cfg.train_limit_users if cfg.train_limit_users is not None else cfg.limit_users            # smoke test only
    train_ex = examples(C.subset(C.read_jsonl(data / "candidates" / "train_candidates.jsonl"), n_train, cfg.seed))
    # validation candidates: fixed seed 42, not cfg.seed
    val_rows = C.subset(C.build_val_random49(load_splits(data), store.n_items()), cfg.limit_users, cfg.seed)
    test_rows = C.subset(C.read_jsonl(data / "candidates" / cfg.candidate_file()), cfg.limit_users, cfg.seed)
    val_ex, test_ex = examples(val_rows), examples(test_rows)
    eff = {"train_prompt_tokens": bench.token_stats([len(e["ids"]) for e in train_ex]), "train_n": len(train_ex)}
    epochs, recs_test = [], {}
    n0 = cfg.init_epochs if cfg.init_adapter else 0                           # epoch numbers are cumulative
    peaks = {"train": 0.0, "score": 0.0}

    def score(rows, ex, path):
        mark("score"); _free(); bench.reset_peak()
        sc, secs = score_examples(model, tok, ex, label_ids, cfg.score.batch_tokens, device, log=log)
        recs = ranking_rows(rows, sc, ex)
        C.write_jsonl(recs, path)
        peaks["score"] = max(peaks["score"], bench.peak_vram_gb())
        return recs, secs

    steps_file = open(out / "train_steps.csv", "w")
    steps_file.write("step,epoch,loss,lr\n")

    def on_step(step, ep, loss, lr):
        steps_file.write(f"{step},{n0 + ep},{loss:.6f},{lr:.6e}\n"); steps_file.flush()

    def record(ep, m, train_seconds):
        d = out / "epochs" / f"epoch{ep}"
        m.save_pretrained(str(d / "adapter"))
        recs, secs = score(val_rows, val_ex, d / "val_rankings.jsonl")
        epochs.append({"epoch": ep, "val": expected_metrics(recs), "train_seconds": train_seconds, "val_seconds": secs})
        (out / "epochs.json").write_text(json.dumps({"epochs": epochs}, indent=1))
        write_val_curve(epochs, out / "val_curve.csv")
        log(f"epoch {ep}: val NDCG@10 {epochs[-1]['val']['NDCG@10']:.4f} R@10 {epochs[-1]['val']['Recall@10']:.4f}")
        mark("train"); _free(); bench.reset_peak(); timer.__enter__()

    def on_start(m):
        if cfg.init_adapter:
            record(n0, m, 0.0)

    def on_epoch_end(ep, m):
        timer.__exit__()
        peaks["train"] = max(peaks["train"], bench.peak_vram_gb())
        record(n0 + ep, m, timer.elapsed)

    mark("train"); bench.reset_peak()
    timer = bench.Timer(); timer.__enter__()
    try:
        model, tstats = train_lora(model, tok, train_ex, cfg.train, cfg.seed, device, log, on_step, on_epoch_end,
                                   cfg.init_adapter, n0, on_start)
    finally:
        steps_file.close()
    (out / "train_loss.json").write_text(json.dumps(tstats["losses"]))

    sel = best_epoch(epochs)                                                  # validation only, before any test score
    n_tr = len(tstats["losses"]) // cfg.train.epochs
    for e in epochs:
        k = e["epoch"]
        if k > n0:
            L = tstats["losses"][(k - n0 - 1) * n_tr: (k - n0) * n_tr]
            e["train_loss_mean"], e["train_loss_last20"] = float(np.mean(L)), float(np.mean(L[-20:]))
        if cfg.test_selected_only and k != sel:
            continue
        d = out / "epochs" / f"epoch{k}"
        load_adapter(model, d / "adapter", device)
        recs_test[k], e["test_seconds"] = score(test_rows, test_ex, d / "test_rankings.jsonl")
        e["test"] = expected_metrics(recs_test[k])
        log(f"epoch {k}: test NDCG@10 {e['test']['NDCG@10']:.4f} R@10 {e['test']['Recall@10']:.4f}{'  <- selected on val' if k == sel else ''}")
    ceiling = n0 + cfg.train.epochs
    res = {"best_epoch": sel, "ceiling": ceiling, "at_ceiling": sel == ceiling, "test_selected_only": cfg.test_selected_only,
           "selection": "val NDCG@10 (expected under random tie-breaking), earliest on a tie",
           "schedule": {"lr": cfg.train.lr, "warmup_steps": cfg.train.warmup_steps, "shape": "linear warmup, cosine to 0",
                        "over_steps": tstats["steps"], "optimizer": "new AdamW"},
           "init_adapter": cfg.init_adapter, "init_epochs": n0, "epochs": epochs}
    (out / "epochs.json").write_text(json.dumps(res, indent=1))

    shutil.copytree(out / "epochs" / f"epoch{sel}" / "adapter", out / "adapter")
    C.write_jsonl(recs_test[sel], out / "rankings.jsonl")
    info = {"n_users": len(test_rows), "candidates": cfg.candidates, "mode": cfg.mode, "size": cfg.size, "seed": cfg.seed,
            "dataset": cfg.dataset, "epoch": sel, "epochs_trained": ceiling}
    (out / "metrics.json").write_text(json.dumps({**metrics_from_ranks([r["rank"] for r in recs_test[sel]]), **info}, indent=1))
    best = next(e for e in epochs if e["epoch"] == sel)
    (out / "metrics_ties.json").write_text(json.dumps({**best["test"], **info}, indent=1))
    eff.update({"train_seconds": sum(e["train_seconds"] for e in epochs), "train_steps": tstats["steps"],
                "train_peak_vram_gb": peaks["train"], "score_peak_vram_gb": peaks["score"],
                "score_seconds": best["test_seconds"],
                "score_prompt_tokens": bench.token_stats([len(e["ids"]) for e in test_ex])})
    if mon is not None:
        eff.update(mon.stop())
    (out / "efficiency.json").write_text(json.dumps(eff, indent=1))
    return res
