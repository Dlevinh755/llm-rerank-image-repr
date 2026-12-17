"""Score a baseline on the FIXED candidate file and write the same artefacts as run.py
(rankings.jsonl, metrics.json, efficiency.json) so aggregate_baselines.py can compare them with the LLM runs.
Usage: python scripts/run_baseline.py --method random|popularity|lrurec|vbpr|mmgcn|mgcn --data data/processed/beauty
Output: outputs/<dataset>/base-<method>_s<seed>_<candidates>/
Hyper-parameters = the old repo's config defaults (retrieval_lr 1e-3, 100 epochs, patience 10, batch 512,
VBPR dims 128/128, lambda 0.01, MMGCN dim 64 / reg 1e-4); the paper does not state them.
MGCN (Yu 2023, optional): official model defaults (dim 64, 2 UI layers, 1 item layer, kNN 10, reg 1e-4, cl 0.01),
same training protocol as the others."""
import argparse, json, sys, time
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from llm_rerank import bench, candidates as C
from llm_rerank.baselines import simple
from llm_rerank.metrics import metrics_from_ranks
from llm_rerank.score import rank_of_target
from llm_rerank.store import ItemStore, load_splits
from llm_rerank.train import set_seed

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True, choices=["random", "popularity", "lrurec", "vbpr", "mmgcn", "mgcn"])
    ap.add_argument("--data", default="data/processed/beauty")
    ap.add_argument("--dataset", default=None)
    ap.add_argument("--candidates", default="random49")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--device", default=None)
    ap.add_argument("--out-root", default="outputs")
    a = ap.parse_args()
    set_seed(a.seed)
    dev = torch.device(a.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    data = Path(a.data)
    dataset = a.dataset or data.name
    store = ItemStore.load(data)
    splits = load_splits(data)
    n_users, n_items = len(splits), store.n_items() if hasattr(store, "n_items") else len(store.items)
    rows = C.read_jsonl(data / "candidates" / f"test_{a.candidates}.jsonl")
    train_seqs = {u: s["train"] for u, s in splits.items()}
    val_gt = {u: s["val"] for u, s in splits.items()}
    exclude = {u: set(s["train"]) | set(s["val"]) | set(s["test"]) for u, s in splits.items()}
    info = {}

    if a.method == "random":
        scores = simple.random_scores(rows, a.seed)
    elif a.method == "popularity":
        scores = simple.popularity_scores(rows, train_seqs)
    elif a.method == "lrurec":
        # The SAME model that produced test_lrurec50 (scripts/build_lrurec_candidates.py), not a second training.
        from llm_rerank.retrieval.lrurec import LRURecRetriever, splits_fingerprint
        ck = data / "candidates" / "lrurec_model.pt"
        if not ck.exists():
            sys.exit(f"{ck} missing: run scripts/build_lrurec_candidates.py first (one LRURec model for E5 and Table 5)")
        r = LRURecRetriever.load(ck, splits_fingerprint(data), device=str(dev))
        sc = r.score_candidates({u: s["train"] + s["val"] for u, s in splits.items()},
                                {x["user_id"]: x["candidates"] for x in rows})
        scores = [sc[x["user_id"]] for x in rows]
        info = {"best_epoch": r.best_epoch, "best_val_recall@10": r.best_val_recall10, "log": r.log,
                "model": str(ck), "note": "loaded, not retrained"}
    else:
        from llm_rerank.baselines.common import train_bpr
        z = np.load(data / "features" / "clip_vitb32.npz")
        assert [str(x) for x in z["asins"]] == [store.asin(i) for i in range(1, n_items + 1)], "CLIP rows != item order"
        img, txt = torch.tensor(z["image"]), torch.tensor(z["text"])
        if a.method == "vbpr":
            from llm_rerank.baselines.vbpr import VBPR
            model, reg = VBPR(n_users, n_items, img.to(dev), 128, 128).to(dev), 0.01
        elif a.method == "mmgcn":
            from llm_rerank.baselines.mmgcn import MMGCN
            e = np.array([(u - 1, i - 1) for u, s in train_seqs.items() for i in s]).T
            model, reg = MMGCN(n_users, n_items, torch.tensor(e), img, txt, 64).to(dev), 1e-4
        else:                                          # mgcn (Yu et al. 2023)
            from llm_rerank.baselines.mgcn import MGCN
            e = np.array([(u - 1, i - 1) for u, s in train_seqs.items() for i in s]).T
            model, reg = MGCN(n_users, n_items, torch.tensor(e), img, txt, 64).to(dev), 1e-4
        info = train_bpr(model, train_seqs, val_gt, n_items, exclude, a.seed, dev, a.lr, a.epochs,
                         a.patience, a.batch_size, reg)
        model.eval()
        scores = []
        with torch.no_grad():
            for st in range(0, len(rows), 512):
                b = rows[st: st + 512]
                sc = model.all_scores(torch.tensor([x["user_id"] for x in b], device=dev) - 1)
                for k, x in enumerate(b):
                    scores.append(sc[k, torch.tensor(x["candidates"], device=dev) - 1].float().cpu().numpy())

    ranks = [rank_of_target(s, r["target_pos"]) for s, r in zip(scores, rows)]
    out = Path(a.out_root) / dataset / f"base-{a.method}_s{a.seed}_{a.candidates}"
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "rankings.jsonl", "w") as f:
        for r, s, k in zip(rows, scores, ranks):
            f.write(json.dumps({"user_id": r["user_id"], "candidates": r["candidates"],
                                "scores": [round(float(x), 5) for x in s], "target": r["target"],
                                "target_pos": r["target_pos"], "rank": k}) + "\n")
    m = metrics_from_ranks(ranks)
    m.update({"method": a.method, "candidates": a.candidates, "seed": a.seed, "dataset": dataset, "n_users": len(rows)})
    (out / "metrics.json").write_text(json.dumps(m, indent=1))
    (out / "efficiency.json").write_text(json.dumps({k: v for k, v in info.items() if k != "log"}, indent=1))
    if info.get("log"):
        (out / "train_log.json").write_text(json.dumps(info["log"]))
    (out / "env.json").write_text(json.dumps(bench.env_info(ROOT), indent=1))
    (out / "args.json").write_text(json.dumps(vars(a), indent=1))
    print(json.dumps({k: round(v, 4) for k, v in m.items() if isinstance(v, float) and "@" in k}, indent=1))


if __name__ == "__main__":
    main()
