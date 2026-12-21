"""Download from the public Hugging Face dataset the files that stats_rerun.py and caption_gain_analysis.py read.

    python paper/scripts/fetch_artifacts.py --dest artifacts

Fetches outputs/<dataset>/<run>/rankings.jsonl of every run used in the paper (rerun runs and baselines) and the
processed data of both datasets without images and image features, except the BLIP-2 captions. Then:

    python paper/scripts/stats_rerun.py --repo . --outputs artifacts/outputs
    python paper/scripts/caption_gain_analysis.py --repo . --outputs artifacts/outputs --data artifacts/data/processed
"""
import argparse

from huggingface_hub import HfApi, hf_hub_download

REPO = "Levinh755/llm-rerank-image-repr-artifacts"


def wanted(f: str) -> bool:
    if f.startswith("outputs/") and f.endswith("/rankings.jsonl") and f.count("/") == 3:
        return ("_rerun" in f and "smoke" not in f) or "/base-" in f
    if f.startswith(("data/processed/beauty/", "data/processed/sports/")):
        return "/images/" not in f and ("/features/" not in f or f.endswith("/blip2_caption.json"))
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dest", default="artifacts")
    ap.add_argument("--revision", default="main", help="dataset revision (branch, tag or commit)")
    a = ap.parse_args()
    files = [f for f in HfApi().list_repo_files(REPO, repo_type="dataset", revision=a.revision) if wanted(f)]
    for f in files:
        hf_hub_download(REPO, f, repo_type="dataset", revision=a.revision, local_dir=a.dest)
    print(f"{len(files)} files in {a.dest}/")


if __name__ == "__main__":
    main()
