"""Build processed Beauty dataset: items.json, splits.json, stats.json.
Usage: python scripts/prepare_data.py --dataset beauty|sports
Image download/verification is NOT done here (see scripts/download_images.py)."""
import argparse, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from llm_rerank.data.amazon import build_interactions, dataset_stats, make_splits


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="beauty", choices=["beauty", "sports"])
    ap.add_argument("--raw", default=None, help="default data/raw/<dataset>")
    ap.add_argument("--out", default=None, help="default data/processed/<dataset>")
    ap.add_argument("--min-rating", type=int, default=4)
    ap.add_argument("--min-core", type=int, default=6)
    ap.add_argument("--max-text", type=int, default=256)
    a = ap.parse_args()
    raw = Path(a.raw or f"data/raw/{a.dataset}")
    a.out = a.out or f"data/processed/{a.dataset}"
    df, umap, smap, meta_raw = build_interactions(
        raw, a.dataset, a.min_rating, a.min_core, a.min_core, max_text_length=a.max_text)
    train, val, test = make_splits(df, umap)
    inv_s = {v: k for k, v in smap.items()}
    items = {str(i): {"asin": inv_s[i], "text": meta_raw[inv_s[i]]["text"],
                      "image_url": meta_raw[inv_s[i]]["image"]} for i in sorted(inv_s)}
    splits = {str(u): {"train": train[u], "val": val[u], "test": test[u]} for u in sorted(train)}
    stats = dataset_stats(df)
    stats["items_without_image_url"] = sum(1 for v in items.values() if not v["image_url"])
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    (out / "items.json").write_text(json.dumps(items), encoding="utf-8")
    (out / "splits.json").write_text(json.dumps(splits), encoding="utf-8")
    (out / "stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
