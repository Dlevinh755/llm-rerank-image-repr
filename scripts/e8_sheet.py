"""E8 / R7(e): annotation sheet for the caption / VIU error audit (CPU only).

Reads the 100-item sample written by export_manual_check.py, adds the raw Amazon metadata
(title, brand, leaf category, description) and the VD actually fed to the reranker
(viu_structured_reduced), and writes:
  outputs/e8/sheet.jsonl        one record per item (metadata + caption + VIU structured + reduced)
  outputs/e8/grids/grid_XX.jpg  2x2 image grids, each image labelled with its sample index
The annotator rates each item from the image + metadata (see docs/r7e_caption_viu_errors.md for the scheme).
"""
import argparse, ast, csv, gzip, json, sys
from pathlib import Path
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]


def load_meta(path, asins):
    out = {}
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            d = ast.literal_eval(line)
            if d.get("asin") in asins:
                out[d["asin"]] = d
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", default="outputs/e8/e8_sample_beauty.csv")
    ap.add_argument("--data", default="data/processed/beauty")
    ap.add_argument("--meta", default="data/raw/beauty/beauty_meta.json.gz")
    ap.add_argument("--out", default="outputs/e8")
    ap.add_argument("--cell", type=int, default=380)
    a = ap.parse_args()
    out = ROOT / a.out
    (out / "grids").mkdir(parents=True, exist_ok=True)
    rows = list(csv.DictReader(open(ROOT / a.sample, encoding="utf-8-sig")))
    red = json.loads((ROOT / a.data / "features/viu_structured_reduced.json").read_text(encoding="utf-8"))
    meta = load_meta(ROOT / a.meta, {r["asin"] for r in rows})
    recs = []
    for k, r in enumerate(rows):
        m = meta.get(r["asin"], {})
        cats = m.get("categories") or [[]]
        recs.append({"idx": k, "item_id": int(r["item_id"]), "asin": r["asin"], "image": Path(r["image_file"]).name,
                     "title": m.get("title", ""), "brand": m.get("brand", ""),
                     "category": " > ".join(cats[0]) if cats else "",
                     "description": (m.get("description") or "")[:400],
                     "caption": r["caption"], "viu_structured": r["viu"], "viu_reduced": red.get(r["asin"], "")})
    with open(out / "sheet.jsonl", "w", encoding="utf-8") as f:
        for x in recs:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")
    c = a.cell
    for g in range(0, len(recs), 4):
        canvas = Image.new("RGB", (2 * c, 2 * c), "white")
        d = ImageDraw.Draw(canvas)
        for j, x in enumerate(recs[g:g + 4]):
            im = Image.open(ROOT / a.data / "images" / x["image"]).convert("RGB")
            im.thumbnail((c - 8, c - 28))
            ox, oy = (j % 2) * c, (j // 2) * c
            canvas.paste(im, (ox + 4, oy + 24))
            d.rectangle([ox, oy, ox + c - 1, oy + c - 1], outline="black")
            d.text((ox + 6, oy + 4), f"#{x['idx']}  {x['asin']}", fill="red")
        canvas.save(out / "grids" / f"grid_{g // 4:02d}.jpg", quality=92)
    print("items", len(recs), "with meta", sum(bool(x["title"]) for x in recs), "->", out)


if __name__ == "__main__":
    main()
