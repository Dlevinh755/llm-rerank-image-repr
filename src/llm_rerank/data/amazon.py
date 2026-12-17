"""Amazon 2014 (Beauty, Sports) loading. Ported from old repo dataset/beauty.py.

Changes vs. the old code: eval(line) -> ast.literal_eval; one module for both domains;
deterministic index densification; k-core re-applied after the optional image filter.
"""
import ast
import gzip
from pathlib import Path

import pandas as pd

from .base import densify_index, filter_triplets, split_df
from .text import process_item_text

MAX_TEXT_CHARS = 256
SNAP = "http://snap.stanford.edu/data/amazon/productGraph/categoryFiles/"
RAW_FILES = {
    "beauty": ("ratings_Beauty.csv", "meta_Beauty.json.gz"),
    "sports": ("ratings_Sports_and_Outdoors.csv", "meta_Sports_and_Outdoors.json.gz"),
}
# local names used under data/raw/<dataset>/ (Beauty files were copied from the old repo)
LOCAL_FILES = {
    "beauty": ("beauty.csv", "beauty_meta.json.gz"),
    "sports": ("sports.csv", "sports_meta.json.gz"),
}


def raw_urls(dataset: str):
    return [SNAP + f for f in RAW_FILES[dataset]]


def load_ratings_df(raw_dir: Path, dataset: str = "beauty") -> pd.DataFrame:
    df = pd.read_csv(Path(raw_dir) / LOCAL_FILES[dataset][0], header=None)
    df.columns = ["uid", "sid", "rating", "timestamp"]
    return df


def load_meta_dict(raw_dir: Path, dataset: str = "beauty", max_text_length: int = MAX_TEXT_CHARS) -> dict:
    """asin -> {text, image (url), title}. text = title + description, <=256 chars."""
    meta = {}
    with gzip.open(Path(raw_dir) / LOCAL_FILES[dataset][1], "rb") as f:
        for line in f:
            item = ast.literal_eval(line.decode("utf-8"))
            asin = item.get("asin", "").strip()
            if not asin:
                continue
            title = item.get("title", "").strip()
            description = item.get("description", "")
            if isinstance(description, list):
                description = " ".join(description).strip()
            else:
                description = str(description).strip() if description else ""
            text = process_item_text(title, description, max_length=max_text_length)
            image = item.get("imUrl", "").strip()
            meta[asin] = {
                "text": text if text else None,
                "image": image if image else None,
                "title": title if title else None,
            }
    return meta


def build_interactions(raw_dir: Path, dataset="beauty", min_rating=4, min_uc=6, min_sc=6,
                       require_image_url=False, valid_image_items=None,
                       max_text_length=MAX_TEXT_CHARS):
    """Filter -> densify. Returns (df, umap, smap, meta_raw).

    Order: rating>=min_rating -> item has text (-> item has image URL) -> k-core.
    require_image_url / valid_image_items drop items before the k-core so the invariant
    "every item has text and an image" holds in the final set.
    """
    df = load_ratings_df(raw_dir, dataset)
    meta_raw = load_meta_dict(raw_dir, dataset, max_text_length)
    if min_rating > 0:
        df = df[df["rating"] >= min_rating]
    ok = {k for k, v in meta_raw.items() if v["text"]}
    if require_image_url:
        ok &= {k for k, v in meta_raw.items() if v["image"]}
    if valid_image_items is not None:
        ok &= set(valid_image_items)
    df = df[df["sid"].isin(ok)]
    df = filter_triplets(df, min_uc, min_sc)
    df, umap, smap = densify_index(df)
    return df, umap, smap, meta_raw


def dataset_stats(df: pd.DataFrame) -> dict:
    n_u, n_i, n_int = df["uid"].nunique(), df["sid"].nunique(), len(df)
    return {"users": n_u, "items": n_i, "interactions": n_int,
            "avg_seq_len": n_int / n_u, "sparsity": 1 - n_int / (n_u * n_i)}


def make_splits(df: pd.DataFrame, umap: dict):
    return split_df(df, len(umap))
