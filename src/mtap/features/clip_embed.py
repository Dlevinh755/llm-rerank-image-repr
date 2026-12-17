"""CLIP ViT-B/32 (open_clip, openai weights) image + text embeddings, L2-normalised, as in the old
repo dataset/clip_embeddings.py. Stored by item id order as features/clip_vitb32.npz:
  asins[N], image[N, D], text[N, D]  (row k = item id k+1). Used only by VBPR / MMGCN."""
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

NAME, PRETRAINED = "ViT-B-32", "openai"


def build_clip(items: dict, img_dir: Path, out_npz: Path, device="cuda", batch=128):
    import open_clip
    model, _, pre = open_clip.create_model_and_transforms(NAME, pretrained=PRETRAINED)
    tok = open_clip.get_tokenizer(NAME)
    model = model.to(device).eval()
    ids = sorted(items)                                   # item ids 1..N
    img_feats, txt_feats = [], []
    with torch.no_grad():
        for i in tqdm(range(0, len(ids), batch), desc="CLIP"):
            chunk = ids[i: i + batch]
            ims = []
            for k in chunk:
                p = next(iter(Path(img_dir).glob(items[k]["asin"] + ".*")), None)
                if p is None:
                    raise FileNotFoundError(f"no image for item {k} ({items[k]['asin']})")
                ims.append(pre(Image.open(p).convert("RGB")))
            f = model.encode_image(torch.stack(ims).to(device))
            img_feats.append((f / f.norm(dim=-1, keepdim=True)).float().cpu())
            t = model.encode_text(tok([items[k]["text"] for k in chunk]).to(device))
            txt_feats.append((t / t.norm(dim=-1, keepdim=True)).float().cpu())
    np.savez(out_npz, asins=np.array([items[k]["asin"] for k in ids]),
             image=torch.cat(img_feats).numpy(), text=torch.cat(txt_feats).numpy())
