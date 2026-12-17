"""Download images (needs network) and build BLIP2 captions / VIU on GPU.
Usage:
  python scripts/build_features.py --data data/processed/beauty --images        # download+verify
  python scripts/build_features.py --data data/processed/beauty --caption
  python scripts/build_features.py --data data/processed/beauty --viu structured   # raw -> then scripts/derive_viu.py
  python scripts/build_features.py --data data/processed/beauty --viu sentence_v1
  python scripts/build_features.py --data data/processed/beauty --text-emb       # all-MiniLM-L6-v2, MGCN baseline only
Everything is keyed by asin and resumable. Aborts (instead of silently shrinking the item set)
if any item has no valid image."""
import argparse, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--images", action="store_true")
    ap.add_argument("--caption", action="store_true")
    ap.add_argument("--clip", action="store_true", help="CLIP ViT-B/32 embeddings for the VBPR/MMGCN baselines")
    ap.add_argument("--text-emb", action="store_true", help="all-MiniLM-L6-v2 item-text embeddings (MGCN baseline)")
    ap.add_argument("--viu", default=None, help="VIU prompt name (see features/viu.py PROMPTS)")
    ap.add_argument("--batch-size", type=int, default=None)
    a = ap.parse_args()
    d = Path(a.data)
    items = {int(k): v for k, v in json.loads((d / "items.json").read_text(encoding="utf-8")).items()}
    img_dir, fdir = d / "images", d / "features"
    fdir.mkdir(exist_ok=True)

    def record_env(name, model_id):
        """features/env_<name>.json: library versions + exact Hub revision of the model that produced the feature."""
        from llm_rerank import bench
        root = Path(__file__).resolve().parents[1]
        (fdir / f"env_{name}.json").write_text(json.dumps(bench.env_info(root, [model_id]), indent=1))

    def paths():
        ok = {}
        for it in items.values():
            for p in img_dir.glob(it["asin"] + ".*"):
                ok[it["asin"]] = str(p)
        missing = [it["asin"] for it in items.values() if it["asin"] not in ok]
        if missing:
            sys.exit(f"{len(missing)} items have no valid image (e.g. {missing[:5]}). "
                     "Decide how to handle them before continuing; the item set must not shrink silently.")
        return ok

    if a.images:
        from llm_rerank.features.images import download_all
        ok = download_all(items, img_dir)
        print(f"valid images: {len(ok)}/{len(items)}")
    if a.caption:
        from llm_rerank.features.blip2_caption import generate_captions
        generate_captions(paths(), fdir / "blip2_caption.json", batch_size=a.batch_size or 32)
        from llm_rerank.features.blip2_caption import MODEL as CAP_MODEL
        record_env("blip2_caption", CAP_MODEL)
    if a.clip:
        from llm_rerank.features.clip_embed import build_clip
        paths()                                            # aborts if any image is missing
        build_clip(items, img_dir, fdir / "clip_vitb32.npz")
    if a.text_emb:
        from llm_rerank.features.text_emb import MODEL as TXT_MODEL, build_text_emb
        build_text_emb(items, fdir / "text_minilm.npz")
        record_env("text_minilm", TXT_MODEL)
    if a.viu:
        from llm_rerank.features.viu import generate_viu
        validator = None
        out = fdir / f"viu_{a.viu}.json"
        if a.viu == "structured":     # raw multi-line output; flattened later by scripts/derive_viu.py
            from llm_rerank.features.viu_structured import parse_structured
            validator = lambda t: parse_structured(t) is not None
            out = fdir / "viu_structured_raw.json"
        generate_viu(paths(), out, a.viu, batch_size=a.batch_size or 8, validator=validator)
        from llm_rerank.features.viu import MODEL as VIU_MODEL
        record_env(f"viu_{a.viu}", VIU_MODEL)


if __name__ == "__main__":
    main()
