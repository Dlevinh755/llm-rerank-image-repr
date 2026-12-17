"""E8: export 100 random items (image path, caption, VIU, text) to CSV for manual rating (seed 42)."""
import argparse, csv, json, random, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from llm_rerank.store import ItemStore


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/processed/beauty")
    ap.add_argument("--viu-version", default="structured")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--out", default="outputs/e8_manual_check.csv")
    a = ap.parse_args()
    s = ItemStore.load(a.data, a.viu_version)
    ids = random.Random(42).sample(sorted(s.items), a.n)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["item_id", "asin", "image_file", "text", "caption", "viu", "caption_ok(0/1)", "viu_ok(0/1)", "viu_hallucination(0/1)"])
        for i in ids:
            asin = s.asin(i)
            img = next(iter((Path(a.data) / "images").glob(asin + ".*")), "")
            w.writerow([i, asin, img, s.text(i), s.caption.get(asin, ""), s.viu.get(asin, ""), "", "", ""])
    print("wrote", a.out)


if __name__ == "__main__":
    main()
