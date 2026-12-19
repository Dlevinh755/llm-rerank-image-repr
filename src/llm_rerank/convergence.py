"""Convergence check (config field val_each_epoch, off by default).

Trains train.epochs epochs (cosine schedule over ALL of them), and after every epoch saves the adapter and ranks the
validation item of every user against 49 negatives (candidates.build_val_random49: same exclusion rule, history = last
5 TRAIN items). The epoch with the best validation NDCG@10 (earliest on a tie) is the result of the run. All metrics
are exact expectations under random tie-breaking (ties.py). Test is also scored for the other epochs, for the
per-epoch table only: it is computed after the selection and never used by it.

Files in the run directory: train_steps.csv (step, epoch, loss, lr; live), train_loss.json, epochs/epoch<k>/{adapter,
val_rankings.jsonl, test_rankings.jsonl}, epochs.json (per-epoch metrics + selection); adapter/, rankings.jsonl and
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
from .train import train_lora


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


def _set_adapter(model, path, device):
    from peft import set_peft_model_state_dict
    from peft.utils import load_peft_weights
    set_peft_model_state_dict(model, load_peft_weights(str(path), device=str(device)))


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
    train_ex = examples(C.read_jsonl(data / "candidates" / "train_candidates.jsonl"))
    val_rows = C.build_val_random49(load_splits(data), store.n_items())       # fixed candidate seed 42, not cfg.seed
    test_rows = C.read_jsonl(data / "candidates" / cfg.candidate_file())
    val_ex, test_ex = examples(val_rows), examples(test_rows)
    eff = {"train_prompt_tokens": bench.token_stats([len(e["ids"]) for e in train_ex]), "train_n": len(train_ex)}
    epochs, recs_test = [], {}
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
        steps_file.write(f"{step},{ep},{loss:.6f},{lr:.6e}\n"); steps_file.flush()

    def on_epoch_end(ep, m):
        timer.__exit__()
        peaks["train"] = max(peaks["train"], bench.peak_vram_gb())
        d = out / "epochs" / f"epoch{ep}"
        m.save_pretrained(str(d / "adapter"))
        recs, secs = score(val_rows, val_ex, d / "val_rankings.jsonl")
        epochs.append({"epoch": ep, "val": expected_metrics(recs), "train_seconds": timer.elapsed, "val_seconds": secs})
        (out / "epochs.json").write_text(json.dumps({"epochs": epochs}, indent=1))
        log(f"epoch {ep}: val NDCG@10 {epochs[-1]['val']['NDCG@10']:.4f} R@10 {epochs[-1]['val']['Recall@10']:.4f}")
        mark("train"); _free(); bench.reset_peak(); timer.__enter__()

    mark("train"); bench.reset_peak()
    timer = bench.Timer(); timer.__enter__()
    try:
        model, tstats = train_lora(model, tok, train_ex, cfg.train, cfg.seed, device, log, on_step, on_epoch_end)
    finally:
        steps_file.close()
    (out / "train_loss.json").write_text(json.dumps(tstats["losses"]))

    sel = best_epoch(epochs)                                                  # validation only, before any test score
    n_tr = len(tstats["losses"]) // len(epochs)
    for e in epochs:
        k = e["epoch"]
        d = out / "epochs" / f"epoch{k}"
        _set_adapter(model, d / "adapter", device)
        recs_test[k], e["test_seconds"] = score(test_rows, test_ex, d / "test_rankings.jsonl")
        e["test"] = expected_metrics(recs_test[k])
        e["train_loss_mean"] = float(np.mean(tstats["losses"][(k - 1) * n_tr: k * n_tr]))
        e["train_loss_last20"] = float(np.mean(tstats["losses"][(k - 1) * n_tr: k * n_tr][-20:]))
        log(f"epoch {k}: test NDCG@10 {e['test']['NDCG@10']:.4f} R@10 {e['test']['Recall@10']:.4f}{'  <- selected on val' if k == sel else ''}")
    res = {"best_epoch": sel, "selection": "val NDCG@10 (expected under random tie-breaking), earliest on a tie", "epochs": epochs}
    (out / "epochs.json").write_text(json.dumps(res, indent=1))

    shutil.copytree(out / "epochs" / f"epoch{sel}" / "adapter", out / "adapter")
    C.write_jsonl(recs_test[sel], out / "rankings.jsonl")
    info = {"n_users": len(test_rows), "candidates": cfg.candidates, "mode": cfg.mode, "size": cfg.size, "seed": cfg.seed,
            "dataset": cfg.dataset, "epoch": sel, "epochs_trained": len(epochs)}
    (out / "metrics.json").write_text(json.dumps({**metrics_from_ranks([r["rank"] for r in recs_test[sel]]), **info}, indent=1))
    (out / "metrics_ties.json").write_text(json.dumps({**epochs[sel - 1]["test"], **info}, indent=1))
    eff.update({"train_seconds": sum(e["train_seconds"] for e in epochs), "train_steps": tstats["steps"],
                "train_peak_vram_gb": peaks["train"], "score_peak_vram_gb": peaks["score"],
                "score_seconds": epochs[sel - 1]["test_seconds"],
                "score_prompt_tokens": bench.token_stats([len(e["ids"]) for e in test_ex])})
    if mon is not None:
        eff.update(mon.stop())
    (out / "efficiency.json").write_text(json.dumps(eff, indent=1))
    return res
