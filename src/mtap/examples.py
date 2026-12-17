"""Turn candidate records into token-id examples. The ONLY place that couples
build_prompt + chat template + tokenizer; both train.py and score.py call it."""
from typing import Dict, List, Optional

from .prompt import PromptCfg, build_prompt, encode_example, target_label, LABELS


def build_examples(records: List[dict], mode: str, store, tokenizer, pcfg: Optional[PromptCfg],
                   max_len: int, label_ids: List[int]) -> List[Dict]:
    """Returns [{user_id, ids (prompt tokens), label_id (gold label token, or None if target
    missing from candidates), n_cand}]. Raises on over-long prompts (no silent truncation)."""
    out = []
    for r in records:
        msg = build_prompt(r, mode, store, pcfg)
        ids = encode_example(tokenizer, msg, max_len)
        pos = r["target_pos"]
        out.append({
            "user_id": r["user_id"], "ids": ids, "n_cand": len(r["candidates"]),
            "label_id": label_ids[pos] if pos >= 0 else None,
        })
    return out
