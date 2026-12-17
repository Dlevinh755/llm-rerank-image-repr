"""VIP5 baseline on the fixed candidates (same artefacts as run_baseline.py -> base-vip5_s42_random49/).
Run it in the VIP5 virtualenv (requirements-vip5.txt) after scripts/check_vip5.py passes.
Usage: python scripts/run_vip5.py --data data/processed/beauty [--limit-users 200]
Defaults = old repo (lr 1e-4, AdamW wd 1e-4, batch 32, clip 5, patience 2); backbone T5-base; n_vis_tokens 2,
CLIP ViT-B/32. The paper states none of these (old repo used t5-small). Full fine-tuning (no adapters)."""
import argparse, json, sys
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from llm_rerank import bench, candidates as C
from llm_rerank.baselines.vip5.data import encode_targets
from llm_rerank.baselines.vip5.model import build_vip5
from llm_rerank.baselines.vip5.train import score_rows, train_vip5
from llm_rerank.metrics import metrics_from_ranks
from llm_rerank.score import rank_of_target
from llm_rerank.store import ItemStore, load_splits
from llm_rerank.train import set_seed

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/processed/beauty")
    ap.add_argument("--dataset", default=None)
    ap.add_argument("--backbone", default="t5-base")
    ap.add_argument("--candidates", default="random49")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--patience", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--max-len", type=int, default=768)
    ap.add_argument("--n-vis", type=int, default=2)
    ap.add_argument("--limit-users", type=int, default=None, help="smoke test: seeded user subset")
    ap.add_argument("--out-root", default="outputs")
    a = ap.parse_args()
    set_seed(a.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = Path(a.data); dataset = a.dataset or data.name
    store, splits = ItemStore.load(data), load_splits(data)
    n_items = len(store.items)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.backbone)
    z = np.load(data / "features" / "clip_vitb32.npz")
    assert [str(x) for x in z["asins"]] == [store.asin(i) for i in range(1, n_items + 1)], "CLIP rows != item order"
    vis_table = torch.cat([torch.zeros(1, z["image"].shape[1]), torch.tensor(z["image"])]).to(dev)   # row 0 = padding
    target_ids = encode_targets(tok, n_items)

    rows = C.read_jsonl(data / "candidates" / f"test_{a.candidates}.jsonl")
    val_rows = C.build_val_random49(splits, n_items, a.seed)
    if a.limit_users:
        keep = set(sorted(np.random.default_rng(a.seed).choice(sorted(splits), a.limit_users, replace=False).tolist()))
        rows = [r for r in rows if r["user_id"] in keep]; val_rows = [r for r in val_rows if r["user_id"] in keep]
        splits = {u: s for u, s in splits.items() if u in keep}

    model, minfo = build_vip5(a.backbone, vis_table.size(1), a.n_vis, dev)
    print("model:", {k: (v if k == "n_params" else len(v)) for k, v in minfo.items()})
    bench.reset_peak()
    info = train_vip5(model, tok, splits, val_rows, vis_table, target_ids, n_items, a.n_vis, a.max_len, dev,
                      a.seed, lr=a.lr, batch_size=a.batch_size, epochs=a.epochs, patience=a.patience)
    with bench.Timer() as t:
        scores = score_rows(model, tok, rows, vis_table, target_ids, a.n_vis, a.max_len, dev)
    ranks = [rank_of_target(s, r["target_pos"]) for s, r in zip(scores, rows)]
    out = Path(a.out_root) / dataset / f"base-vip5_s{a.seed}_{a.candidates}{'_smoke' if a.limit_users else ''}"
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "rankings.jsonl", "w") as f:
        for r, s, k in zip(rows, scores, ranks):
            f.write(json.dumps({"user_id": r["user_id"], "candidates": r["candidates"],
                                "scores": [round(float(x), 5) for x in s], "target": r["target"],
                                "target_pos": r["target_pos"], "rank": k}) + "\n")
    m = metrics_from_ranks(ranks)
    m.update({"method": "vip5", "backbone": a.backbone, "candidates": a.candidates, "seed": a.seed,
              "dataset": dataset, "n_users": len(rows)})
    (out / "metrics.json").write_text(json.dumps(m, indent=1))
    eff = {k: v for k, v in info.items() if k != "log"}
    eff.update({"score_seconds": t.elapsed, "score_sec_per_user": t.elapsed / len(rows), "peak_vram_gb": bench.peak_vram_gb(),
                "n_params": minfo["n_params"]})
    (out / "efficiency.json").write_text(json.dumps(eff, indent=1))
    (out / "train_log.json").write_text(json.dumps(info["log"]))
    (out / "env.json").write_text(json.dumps(bench.env_info(ROOT, [a.backbone]), indent=1))
    (out / "args.json").write_text(json.dumps(vars(a), indent=1))
    print(json.dumps({k: round(v, 4) for k, v in m.items() if isinstance(v, float) and "@" in k}, indent=1))


if __name__ == "__main__":
    main()
