"""Import captions / VIU from the OLD repo's dataset_single_export.csv (Kaggle) into this repo's
asin-keyed json, then CHECK coverage against the item set and print 20 sample rows to compare
by eye with the paper's version (spec M3). Nothing is overwritten without --force.
Usage: python scripts/import_old_features.py --csv <old.csv> --data data/processed/beauty \
         --caption-col <col> --viu-col <col> --viu-name paper
Column names of the old export are not known from the repo: inspect the csv header first
(python scripts/import_old_features.py --csv old.csv --data ... --show-columns)."""
import argparse, json, random, sys
from pathlib import Path
import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--asin-col", default="Item_id")
    ap.add_argument("--caption-col", default=None)
    ap.add_argument("--viu-col", default=None)
    ap.add_argument("--viu-name", default="paper")
    ap.add_argument("--show-columns", action="store_true")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    df = pd.read_csv(a.csv)
    if a.show_columns:
        print(list(df.columns)); return
    d = Path(a.data)
    items = json.loads((d / "items.json").read_text(encoding="utf-8"))
    need = {v["asin"] for v in items.values()}
    fdir = d / "features"; fdir.mkdir(exist_ok=True)
    for col, name in ((a.caption_col, "blip2_caption"), (a.viu_col, f"viu_{a.viu_name}")):
        if not col:
            continue
        sub = df[[a.asin_col, col]].dropna().drop_duplicates(a.asin_col)
        m = {str(k): str(v).strip() for k, v in zip(sub[a.asin_col], sub[col]) if str(v).strip()}
        have = need & set(m)
        print(f"{name}: {len(have)}/{len(need)} items covered; extra in file: {len(set(m) - need)}")
        for k in random.Random(0).sample(sorted(have), min(20, len(have))):
            print("  ", k, "|", m[k][:150])
        out = fdir / f"{name}.json"
        if len(have) != len(need):
            print(f"  !! incomplete coverage -> NOT written; regenerate on GPU instead"); continue
        if out.exists() and not a.force:
            print("  exists, use --force"); continue
        out.write_text(json.dumps({k: m[k] for k in need}), encoding="utf-8")
        print("  written", out)


if __name__ == "__main__":
    main()
