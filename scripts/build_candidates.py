"""Generate the fixed candidate files once. Usage: python scripts/build_candidates.py --data data/processed/beauty"""
import argparse, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from llm_rerank import candidates as C


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/processed/beauty")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    d = Path(a.data)
    items = json.loads((d / "items.json").read_text(encoding="utf-8"))
    splits = {int(k): v for k, v in json.loads((d / "splits.json").read_text(encoding="utf-8")).items()}
    n = len(items)
    C.write_jsonl(C.build_train_candidates(splits, n, a.seed), d / "candidates" / "train_candidates.jsonl")
    C.write_jsonl(C.build_test_random49(splits, n, a.seed), d / "candidates" / "test_random49.jsonl")
    print("written to", d / "candidates")


if __name__ == "__main__":
    main()
