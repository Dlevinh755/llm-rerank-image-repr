"""Train LRURec once (seed 42, val only for early stopping) and write test_lrurec50.jsonl.
Reports LRURec Recall@50 on test (target absent from top-50 = miss in E5).
Saves the model to candidates/lrurec_model.pt: the Table 5 LRURec baseline (run_baseline.py --method lrurec) loads
this SAME model instead of training a second one (same best_epoch in lrurec_info.json and the baseline's efficiency.json)."""
import argparse, json, random, sys
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from llm_rerank import candidates as C
from llm_rerank.retrieval.lrurec import LRURecRetriever, splits_fingerprint


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/processed/beauty")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--device", default=None)
    a = ap.parse_args()
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    d = Path(a.data)
    items = json.loads((d / "items.json").read_text(encoding="utf-8"))
    splits = {int(k): v for k, v in json.loads((d / "splits.json").read_text(encoding="utf-8")).items()}
    n = len(items)
    r = LRURecRetriever(num_epochs=a.epochs, device=a.device)
    r.fit({u: s["train"] for u, s in splits.items()}, {u: s["val"] for u, s in splits.items()}, n)
    topk = r.retrieve_many({u: s["train"] + s["val"] for u, s in splits.items()})
    rows = C.build_test_lrurec50(splits, topk)
    C.write_jsonl(rows, d / "candidates" / "test_lrurec50.jsonl")
    rec50 = float(np.mean([x["target_pos"] >= 0 for x in rows]))
    info = {"best_epoch": r.best_epoch, "best_val_recall@10": r.best_val_recall10,
            "test_recall@50": rec50, "log": r.log}
    fp = splits_fingerprint(d)
    r.save(d / "candidates" / "lrurec_model.pt", fp)
    info["data_fingerprint"] = fp
    (d / "candidates" / "lrurec_info.json").write_text(json.dumps(info, indent=1))
    print({k: v for k, v in info.items() if k != "log"})


if __name__ == "__main__":
    main()
