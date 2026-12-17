"""Download raw Amazon 2014 files for a dataset into data/raw/<dataset>/ (needs network).
Usage: python scripts/download_raw.py --dataset sports
Beauty raw files are already copied from the old repo; run this only for Sports."""
import argparse, shutil, sys, urllib.request
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from llm_rerank.data.amazon import LOCAL_FILES, raw_urls


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["beauty", "sports"])
    a = ap.parse_args()
    out = Path("data/raw") / a.dataset
    out.mkdir(parents=True, exist_ok=True)
    for url, name in zip(raw_urls(a.dataset), LOCAL_FILES[a.dataset]):
        dst = out / name
        if dst.exists():
            print("exists, skip:", dst); continue
        print("downloading", url)
        tmp = dst.with_suffix(dst.suffix + ".part")
        urllib.request.urlretrieve(url, tmp)
        shutil.move(tmp, dst)


if __name__ == "__main__":
    main()
