"""Measure throughput on the real GPU and write recommended settings for ONE model size.
Probes (a) training micro-batch size x gradient checkpointing, using the LONGEST real prompts so the memory
figures are worst-case, and (b) scoring batch_tokens. Only settings that do not change the maths are tuned
(effective batch stays config.train.batch_size = 16, lr/epochs untouched).
Output: outputs/tuning/<size>.json  -> picked up automatically by scripts/run.py (--tuned auto) and
used by scripts/queue_runs.py for its VRAM budget.
Usage: python scripts/pilot_tune.py --size 4B --mode viu --data data/processed/beauty
Run it for the LONGEST mode you will use (viu) so that shorter modes are safe. If features are missing it
falls back to text and says so: memory then UNDER-estimates; rerun once captions/VIU exist."""
import argparse, gc, json, sys, time
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from llm_rerank import bench, candidates as C
from llm_rerank.config import MODEL_IDS, RunCfg, TrainCfg
from llm_rerank.examples import build_examples
from llm_rerank.prompt import PromptCfg, label_token_ids
from llm_rerank.score import score_examples
from llm_rerank.store import ItemStore
from llm_rerank.train import add_lora, answer_logits, collate_left, load_base, set_seed


def set_ckpt(model, on):
    if on:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
    else:
        model.gradient_checkpointing_disable()


def cleanup(model=None):
    if model is not None:
        model.zero_grad(set_to_none=True)
    gc.collect(); torch.cuda.empty_cache()


def probe_train(model, tok, exs_sorted, label_ids, micro, steps, dev):
    """exs_sorted: longest first. Each step uses the `micro` longest prompts (worst case)."""
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    batch = exs_sorted[:micro]
    ids, att, pos = collate_left([e["ids"] for e in batch], pad, dev)
    labels = torch.tensor([e["label_id"] for e in batch], device=dev)
    torch.cuda.reset_peak_memory_stats()
    t0 = None
    for s in range(steps + 1):                       # step 0 = warm-up
        if s == 1:
            torch.cuda.synchronize(); t0 = time.perf_counter()
        loss = F.cross_entropy(answer_logits(model, ids, att, pos).float(), labels)
        loss.backward()
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    return {"samples_per_s": micro * steps / dt, "tokens_per_s": ids.numel() * steps / dt,
            "reserved_gb": torch.cuda.max_memory_reserved() / 1024 ** 3,
            "allocated_gb": torch.cuda.max_memory_allocated() / 1024 ** 3}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", required=True, choices=list(MODEL_IDS))
    ap.add_argument("--mode", default="viu", choices=["text", "caption", "viu"])
    ap.add_argument("--data", default="data/processed/beauty")
    ap.add_argument("--viu-version", default="structured")
    ap.add_argument("--micro", nargs="+", type=int, default=[1, 2, 4, 8, 16])
    ap.add_argument("--vram-frac", type=float, default=0.90, help="max fraction of GPU memory a config may reserve")
    ap.add_argument("--steps", type=int, default=3)
    ap.add_argument("--score-tokens", nargs="+", type=int, default=[32768, 65536, 131072, 262144, 524288])
    ap.add_argument("--out-root", default="outputs")
    a = ap.parse_args()
    assert torch.cuda.is_available(), "needs a GPU"
    set_seed(42)
    dev = torch.device("cuda")
    total_gb = torch.cuda.get_device_properties(0).total_memory / 1024 ** 3
    budget = a.vram_frac * total_gb
    tcfg = TrainCfg()
    mode = a.mode
    try:
        store = ItemStore.load(a.data, a.viu_version)
        store.image_part(1, mode) if mode != "text" else None
    except KeyError:
        print(f"WARNING: {mode} features missing -> probing with TEXT prompts: memory is UNDER-estimated, rerun later")
        mode = "text"
    model, tok = load_base(MODEL_IDS[a.size], dev)
    label_ids = label_token_ids(tok)
    rows = C.read_jsonl(Path(a.data) / "candidates" / "train_candidates.jsonl")
    ex_all = build_examples(rows, mode, store, tok, PromptCfg(), tcfg.max_seq_length, label_ids)
    ex_sorted = sorted(ex_all, key=lambda e: -len(e["ids"]))
    lens = [len(e["ids"]) for e in ex_all]
    print(f"{a.size}/{mode}: prompt tokens mean {np.mean(lens):.0f} max {max(lens)}; GPU {total_gb:.0f} GB, budget {budget:.0f} GB")

    model = add_lora(model, tcfg)
    model.train()
    results = []
    for ckpt in (True, False):
        set_ckpt(model, ckpt)
        for micro in sorted(a.micro):
            try:
                r = probe_train(model, tok, ex_sorted, label_ids, micro, a.steps, dev)
                r.update(micro_batch_size=micro, gradient_checkpointing=ckpt, ok=True)
                print(f"  ckpt={ckpt!s:5} micro={micro:2d}: {r['samples_per_s']:.2f} samples/s, {r['reserved_gb']:.1f} GB")
            except torch.cuda.OutOfMemoryError:
                r = {"micro_batch_size": micro, "gradient_checkpointing": ckpt, "ok": False, "reason": "OOM"}
                print(f"  ckpt={ckpt!s:5} micro={micro:2d}: OOM")
                results.append(r); cleanup(model)
                break                                     # larger micro will OOM too
            results.append(r); cleanup(model)
    good = [r for r in results if r["ok"] and r["reserved_gb"] <= budget and r["micro_batch_size"] <= tcfg.batch_size]
    assert good, "no training config fits; lower --vram-frac constraints or check the model size"
    best = max(good, key=lambda r: r["samples_per_s"])
    base = next((r for r in results if r["ok"] and r["micro_batch_size"] == tcfg.micro_batch_size and r["gradient_checkpointing"]), None)

    # ---- scoring throughput (eval mode, no grad) ----
    model.eval(); set_ckpt(model, False)
    sample = [e for e in ex_all][:: max(1, len(ex_all) // 96)][:96]
    for e in sample:                                         # scoring needs n_cand == 50 only
        assert e["n_cand"] == 50
    srows = []
    for bt in sorted(a.score_tokens):
        try:
            torch.cuda.reset_peak_memory_stats()
            _, secs = score_examples(model, tok, sample, label_ids, bt, dev, log=lambda *_: None)
            r = {"score_batch_tokens": bt, "users_per_s": len(sample) / secs, "ok": True,
                 "reserved_gb": torch.cuda.max_memory_reserved() / 1024 ** 3}
            print(f"  score batch_tokens={bt}: {r['users_per_s']:.2f} users/s, {r['reserved_gb']:.1f} GB")
        except torch.cuda.OutOfMemoryError:
            r = {"score_batch_tokens": bt, "ok": False, "reason": "OOM"}; print(f"  score batch_tokens={bt}: OOM")
            srows.append(r); cleanup(); break
        srows.append(r); cleanup()
    sgood = [r for r in srows if r["ok"] and r["reserved_gb"] <= budget]
    sbest = max(sgood, key=lambda r: r["users_per_s"])

    rec = {"micro_batch_size": best["micro_batch_size"], "gradient_checkpointing": best["gradient_checkpointing"],
           "score_batch_tokens": sbest["score_batch_tokens"],
           "est_vram_gb": round(1.1 * max(best["reserved_gb"], sbest["reserved_gb"]), 1)}
    out = {"size": a.size, "probe_mode": mode, "gpu": torch.cuda.get_device_name(0), "gpu_total_gb": total_gb,
           "prompt_tokens": {"mean": float(np.mean(lens)), "max": int(max(lens))},
           "baseline_default": base, "train_probes": results, "score_probes": srows, "recommended": rec,
           "speedup_vs_default": (best["samples_per_s"] / base["samples_per_s"]) if base else None,
           "env": bench.env_info()}
    p = Path(a.out_root) / "tuning"; p.mkdir(parents=True, exist_ok=True)
    (p / f"{a.size}.json").write_text(json.dumps(out, indent=1))
    print("RECOMMENDED:", rec, "| train speed vs default (micro 4 + checkpointing):",
          None if base is None else f"{out['speedup_vs_default']:.2f}x")


if __name__ == "__main__":
    main()
