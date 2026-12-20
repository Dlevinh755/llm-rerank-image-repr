"""One run = train (random49 only) + score + metrics + efficiency.
Usage: python scripts/run.py --config configs/beauty_0.6B_text.yaml [--stage all|train|score] [--retrain]
Candidate protocol comes from the config and is written to every output (bug C5)."""
import argparse, hashlib, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
from llm_rerank import bench, candidates as C
from llm_rerank.candidates import subset
from llm_rerank.gpumon import GpuMonitor
from llm_rerank.tuning import apply_tuned
from llm_rerank.config import load_config, dump_config
from llm_rerank.examples import build_examples
from llm_rerank.metrics import metrics_from_ranks
from llm_rerank.prompt import PromptCfg, label_token_ids
from llm_rerank.score import score_examples
from llm_rerank.store import ItemStore
from llm_rerank.train import load_base, set_seed, train_lora

ROOT = Path(__file__).resolve().parents[1]
G6_MIN_RECALL10 = 0.25           # smoke gate: random49 chance level is 10/50 = 0.20


def check_adapter(src: Path, model_id: str) -> dict:
    """The adapter must exist and belong to model_id. Returns what is recorded in <run>/adapter_source.json."""
    if not (src / "adapter_config.json").exists():
        sys.exit(f"adapter not found: {src} (train the random49 run first)")
    base = json.loads((src / "adapter_config.json").read_text()).get("base_model_name_or_path")
    if base and base != model_id:
        sys.exit(f"adapter {src} was trained on {base}, this run uses {model_id}")
    f = src / "adapter_model.safetensors"
    rec = {"adapter": src.as_posix(), "base_model": base,
           "sha256": hashlib.sha256(f.read_bytes()).hexdigest() if f.exists() else None}
    ep = src.parent / "epochs.json"
    if ep.exists():                                     # <run>/adapter is a copy of the epoch selected on validation
        e = json.loads(ep.read_text())
        rec.update({"selected_epoch": e.get("best_epoch"), "ceiling": e.get("ceiling")})
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--stage", default="all", choices=["all", "train", "score"])
    ap.add_argument("--retrain", action="store_true")
    ap.add_argument("--out-root", default="outputs")
    ap.add_argument("--tuned", default="auto", help="none | auto (outputs/tuning/<size>.json if present) | path")
    a = ap.parse_args()

    cfg = load_config(a.config)
    tuned = apply_tuned(cfg, a.tuned, a.out_root)      # micro-batch / checkpointing / score batch only
    out = cfg.out_dir(a.out_root)
    if cfg.zero_shot and (a.stage == "train" or a.retrain):
        sys.exit("zero_shot: nothing to train")
    if cfg.val_each_epoch:
        if cfg.candidates != "random49" or a.stage != "all" or a.retrain:
            sys.exit("val_each_epoch needs candidates random49 and --stage all, without --retrain")
        if out.exists():
            sys.exit(f"{out} exists: a convergence run never overwrites a run (move it away or change the tag)")
    out.mkdir(parents=True, exist_ok=True)
    dump_config(cfg, out / "config.yaml")               # resolved config (after tuning)
    if tuned:
        (out / "tuned.json").write_text(json.dumps(tuned, indent=1)); print("tuned:", tuned)
    mon = GpuMonitor(out / "gpu_util.csv").start()
    env = bench.env_info(ROOT, [cfg.model_id])
    (out / "env.json").write_text(json.dumps(env, indent=1))
    set_seed(cfg.seed)

    data = Path(cfg.data_dir)
    store = ItemStore.load(data, cfg.viu_version)
    pcfg = PromptCfg(cfg.item_format, cfg.image_max_chars, cfg.max_history)
    eff_path = out / "efficiency.json"
    eff = json.loads(eff_path.read_text()) if eff_path.exists() else {}

    model, tok = load_base(cfg.model_id)
    label_ids = label_token_ids(tok)
    max_len = cfg.train.max_seq_length

    if cfg.val_each_epoch:                              # convergence check (default off), see convergence.py
        from llm_rerank import convergence
        convergence.run(cfg, model, tok, store, pcfg, label_ids, data, out, mon)
        return

    # ---- adapter: train (random49) or reuse (lrurec50 / stage=score) ----
    adapter_dir = out / "adapter"
    if cfg.zero_shot:
        print("zero-shot: base model, no adapter loaded")
    elif cfg.candidates == "lrurec50":
        src = Path(cfg.adapter_from) if cfg.adapter_from else \
            cfg.out_dir(a.out_root).parent / f"{cfg.size}_{cfg.mode}_s{cfg.seed}_random49" / "adapter"
        info = check_adapter(src, cfg.model_id)
        (out / "adapter_source.json").write_text(json.dumps(info, indent=1)); print("adapter:", info)
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, str(src))
    elif adapter_dir.exists() and not a.retrain:
        from peft import PeftModel
        print("adapter exists, skipping training (use --retrain to redo)")
        model = PeftModel.from_pretrained(model, str(adapter_dir))
    else:
        n_train = cfg.train_limit_users if cfg.train_limit_users is not None else cfg.limit_users
        train_rows = subset(C.read_jsonl(data / "candidates" / "train_candidates.jsonl"), n_train, cfg.seed)
        ex = build_examples(train_rows, cfg.mode, store, tok, pcfg, max_len, label_ids)
        eff["train_prompt_tokens"] = bench.token_stats([len(e["ids"]) for e in ex])
        mon.mark("train")
        bench.reset_peak()
        with bench.Timer() as t:
            model, tstats = train_lora(model, tok, ex, cfg.train, cfg.seed)
        eff.update({"train_seconds": t.elapsed, "train_peak_vram_gb": bench.peak_vram_gb(),
                    "train_steps": tstats["steps"], "train_n": len(ex)})
        model.save_pretrained(str(adapter_dir))
        (out / "train_loss.json").write_text(json.dumps(tstats["losses"]))
        eff_path.write_text(json.dumps(eff, indent=1))
    if a.stage == "train":
        eff.update(mon.stop()); eff_path.write_text(json.dumps(eff, indent=1))
        return

    # ---- score ----
    rows = subset(C.read_jsonl(data / "candidates" / cfg.candidate_file()), cfg.limit_users, cfg.seed)
    ex = build_examples(rows, cfg.mode, store, tok, pcfg, max_len, label_ids)
    mon.mark("score")
    bench.reset_peak()
    from llm_rerank.convergence import expected_metrics, ranking_rows
    scores, secs = score_examples(model, tok, ex, label_ids, cfg.score.batch_tokens)
    recs = ranking_rows(rows, scores, ex)                # prompt_tokens: E1-len (scripts/analyze_length.py)
    C.write_jsonl(recs, out / "rankings.jsonl")
    m = metrics_from_ranks([r["rank"] for r in recs])
    info = {"n_users": len(rows), "candidates": cfg.candidates, "mode": cfg.mode,
              "size": cfg.size, "seed": cfg.seed, "dataset": cfg.dataset,
              "target_in_candidates": float(np.mean([r["target_pos"] >= 0 for r in rows]))}
    if cfg.zero_shot:
        info["zero_shot"] = True
    m.update(info)
    (out / "metrics_ties.json").write_text(json.dumps({**expected_metrics(recs), **info}, indent=1))
    (out / "metrics.json").write_text(json.dumps(m, indent=1))
    eff.update({"score_seconds": secs, "score_sec_per_user": secs / len(rows),
                "score_peak_vram_gb": bench.peak_vram_gb(),
                "score_prompt_tokens": bench.token_stats([len(e["ids"]) for e in ex])})
    eff.update(mon.stop())
    eff_path.write_text(json.dumps(eff, indent=1))
    print(json.dumps({k: round(v, 4) for k, v in m.items() if isinstance(v, float) and "@" in k}, indent=1))
    if cfg.tag == "smoke":
        ok = m["Recall@10"] >= G6_MIN_RECALL10
        print(f"G6: {'PASS' if ok else 'FAIL'} (Recall@10 {m['Recall@10']:.4f} on {len(rows)} users, "
              f"needs >= {G6_MIN_RECALL10}; train steps {eff.get('train_steps')})")
        if not ok:
            sys.exit(1)


if __name__ == "__main__":
    main()
