"""Scoring: ONE forward per user, logits at the answer position restricted to the 50 label
tokens, candidates ranked by log-prob. Length-sorted token-budget batches, SDPA attention."""
import time
from typing import Dict, List

import numpy as np
import torch

from .train import answer_logits, collate_left


@torch.no_grad()
def score_examples(model, tok, examples: List[Dict], label_ids: List[int], batch_tokens: int,
                   device="cuda", log=print):
    """Returns (scores [N, n_cand] float32 in the ORIGINAL order, seconds)."""
    model.eval()
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    lab = torch.tensor(label_ids, device=device)
    order = sorted(range(len(examples)), key=lambda i: -len(examples[i]["ids"]))
    assert all(e["n_cand"] == len(label_ids) for e in examples), "all prompts must have 50 candidates"
    out = [None] * len(examples)
    t0 = time.perf_counter()
    i, nb = 0, 0
    while i < len(order):
        L = len(examples[order[i]]["ids"])          # longest in the batch (sorted desc)
        bsz = max(1, batch_tokens // L)
        idx = order[i: i + bsz]
        ids, att, pos = collate_left([examples[j]["ids"] for j in idx], pad_id, device)
        logits = answer_logits(model, ids, att, pos).float()
        logp = torch.log_softmax(logits[:, lab], dim=-1).cpu().numpy()
        for r, j in enumerate(idx):
            out[j] = logp[r, : examples[j]["n_cand"]]
        i += bsz
        nb += 1
        if nb % 20 == 0:
            log(f"scored {min(i, len(order))}/{len(order)}")
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return out, time.perf_counter() - t0


def rank_of_target(scores: np.ndarray, target_pos: int) -> int:
    """0-based rank of the target (descending score; stable on ties). -1 if target absent."""
    if target_pos < 0:
        return -1
    order = np.argsort(-scores, kind="stable")
    return int(np.where(order == target_pos)[0][0])
