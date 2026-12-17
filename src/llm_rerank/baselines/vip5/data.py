"""VIP5 "direct" task inputs: candidates are listed as `item_<id>` followed by n_vis placeholders
(<extra_id_0>) that the encoder replaces with projected CLIP features.

Fixes vs the old repo implementation (rerank/methods/vip5_reranker.py):
  * the prompt is never truncated silently (max_len is checked, 50 candidates need ~450 tokens, old limit was 128);
  * candidate i's visual feature lands on candidate i's placeholders: vis_feats = [B, n_cand, D] (one row per
    candidate) and VisualEmbedding itself expands each row to n_vis_tokens tokens. The old code ALSO repeated rows
    n_vis times before that, which shifted the features of later candidates onto earlier placeholders;
  * candidates are comma-separated as in the original templates (the old join produced `item_1 <extra_id_0> <extra_id_0>item_2`).
"""
from typing import List, Sequence, Tuple

import torch

EXTRA = "<extra_id_0>"
MAX_WHOLE_WORDS = 1024            # size of JointEncoder.whole_word_embeddings


def prompt_text(user_id: int, cands: Sequence[int], n_vis: int) -> str:
    vis = (" " + EXTRA) * n_vis
    body = ", ".join(f"item_{c}{vis}" for c in cands)
    return f"Which item of the following to recommend for user_{user_id} ? \n {body}"


def whole_word_ids(tokens: Sequence[str]) -> List[int]:
    """A new "word" starts at every SentencePiece word-start token or visual placeholder."""
    out, cur = [], 0
    for t in tokens:
        if t.startswith("\u2581") or t == EXTRA:
            cur += 1
        out.append(cur)
    return out


def encode_prompt(tok, user_id: int, cands: Sequence[int], n_vis: int, max_len: int) -> Tuple[List[int], List[int], List[int]]:
    """-> (input_ids, whole_word_ids, category_ids); category 1 marks visual placeholders. EOS appended (wwid 0)."""
    toks = tok.tokenize(prompt_text(user_id, cands, n_vis))
    ids = tok.convert_tokens_to_ids(toks) + [tok.eos_token_id]
    www = whole_word_ids(toks) + [0]
    extra_id = tok.convert_tokens_to_ids(EXTRA)
    cat = [1 if i == extra_id else 0 for i in ids]
    if len(ids) > max_len:
        raise ValueError(f"VIP5 prompt has {len(ids)} tokens > max_len {max_len} (no silent truncation)")
    if sum(cat) != len(cands) * n_vis:
        raise ValueError(f"{sum(cat)} visual placeholders, expected {len(cands) * n_vis}")
    if max(www) >= MAX_WHOLE_WORDS:
        raise ValueError(f"whole-word id {max(www)} >= {MAX_WHOLE_WORDS}")
    return ids, www, cat


def collate(encs: Sequence[Tuple[List[int], List[int], List[int]]], cand_ids: torch.Tensor, vis_table: torch.Tensor,
            pad_id: int = 0):
    """encs: list of encode_prompt outputs; cand_ids [B, n_cand] (1-based item ids, row 0 of vis_table = padding).
    Returns input_ids, whole_word_ids, category_ids, attention_mask, vis_feats[B, n_cand, D] (same device as vis_table)."""
    B, L = len(encs), max(len(e[0]) for e in encs)
    ids = torch.full((B, L), pad_id, dtype=torch.long)
    www = torch.zeros((B, L), dtype=torch.long)
    cat = torch.zeros((B, L), dtype=torch.long)
    att = torch.zeros((B, L), dtype=torch.long)
    for i, (a, w, c) in enumerate(encs):
        n = len(a)
        ids[i, :n], www[i, :n], cat[i, :n], att[i, :n] = (torch.tensor(a), torch.tensor(w), torch.tensor(c), 1)
    dev = vis_table.device
    return ids.to(dev), www.to(dev), cat.to(dev), att.to(dev), vis_table[cand_ids.to(dev)]


def encode_targets(tok, n_items: int, max_len: int = 16) -> torch.Tensor:
    """[n_items+1, T] label ids of the string `item_<id>` (+EOS), pad = -100. Row 0 unused."""
    texts = ["item_0"] + [f"item_{i}" for i in range(1, n_items + 1)]
    enc = tok(texts, padding=True, truncation=True, max_length=max_len, return_tensors="pt")["input_ids"]
    enc = enc.clone()
    enc[enc == tok.pad_token_id] = -100
    return enc
