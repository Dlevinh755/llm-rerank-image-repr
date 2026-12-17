"""Sentence embeddings of the item text for the MGCN baseline.
Model: sentence-transformers all-MiniLM-L6-v2 (384-d), the encoder of MMRec's feature pipeline
(MMRec preprocessing/3feat-encoder.ipynb), which MGCN builds on. MGCN's own README does not name the encoder,
so this is the closest documented choice, not a confirmed one. Input = the SAME 256-character item text the LLM
re-ranker sees (items.json "text"), not MMRec's title+brand+category+description.
Stored by item id order as features/text_minilm.npz: asins[N], text[N, 384], model (str)."""
from pathlib import Path

import numpy as np

MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def build_text_emb(items: dict, out_npz: Path, device="cuda", batch=256):
    from sentence_transformers import SentenceTransformer
    m = SentenceTransformer(MODEL, device=device)
    ids = sorted(items)
    emb = m.encode([items[k]["text"] for k in ids], batch_size=batch, convert_to_numpy=True, show_progress_bar=True)
    np.savez(out_npz, asins=np.array([items[k]["asin"] for k in ids]), text=emb.astype(np.float32), model=np.array(MODEL))
