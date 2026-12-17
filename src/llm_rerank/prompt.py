"""The ONE prompt builder, used by train, score, tests and the length/benchmark tools.

Frame is kept from the old repo (history list, lettered candidates, one-letter answer);
what changes: no system role, one function for all modes, and the image part is applied
to history items AND candidates identically (bug C1/C2).

Item rendering (item_format = "inline", default, as in the paper):
  text    -> "<text>"
  caption -> "<text> (Image: <caption>)"
  viu     -> "<text> (VIU: <viu>)"
item_format = "fields" (E4 / R3-x1): "Description: <text> | Image: <caption>" / "... | VIU: <viu>", and
"Description: <text>" in text mode.
"""
import string
from dataclasses import dataclass
from typing import List, Optional, Sequence

# 50 labels: A-Z then a-x (old repo used A-Z,a-z = 52; we only need 50)
LABELS: List[str] = (list(string.ascii_uppercase) + list(string.ascii_lowercase))[:50]
MODES = ("text", "caption", "viu")
TAG = {"caption": "Image", "viu": "VIU"}


@dataclass
class PromptCfg:
    item_format: str = "inline"          # inline (paper) | fields (E4 variant)
    image_max_chars: Optional[int] = None  # E2 hook: truncate the image part (None = off)
    max_history: int = 5


def truncate_words(s: str, n: int) -> str:
    """E2 only: keep at most n characters, cutting at the last word boundary (no half words)."""
    cut = s[:n]
    if len(s) > n and not s[n].isspace() and " " in cut:
        cut = cut[: cut.rfind(" ")]
    return cut.rstrip(" ,;:")


def render_item(store, item_id: int, mode: str, cfg: PromptCfg) -> str:
    text = store.text(item_id)
    part = store.image_part(item_id, mode)
    if part is None:                       # text mode
        # default inline -> bare text (E1 unchanged); fields -> "Description: <text>" so the R3-x1 text run has the
        # same explicit structure as its caption/viu counterparts
        return f"Description: {text}" if cfg.item_format == "fields" else text
    if cfg.image_max_chars is not None and len(part) > cfg.image_max_chars:
        part = truncate_words(part, cfg.image_max_chars)
    if cfg.item_format == "inline":
        return f"{text} ({TAG[mode]}: {part})"
    if cfg.item_format == "fields":   # E4 variant: explicit fields
        return f"Description: {text} | {TAG[mode]}: {part}"
    raise ValueError(f"unknown item_format {cfg.item_format}")


def answer_format(n: int) -> str:
    if n <= 26:
        return f"Answer with only one letter (A-{LABELS[n - 1]})."
    return f"Answer with only one letter (A-Z, a-{LABELS[n - 1]})."


def build_prompt(record: dict, mode: str, store, cfg: Optional[PromptCfg] = None) -> str:
    """record: one JSONL row {history:[item_id], candidates:[item_id], ...}.
    Returns the user message (no chat template applied)."""
    cfg = cfg or PromptCfg()
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    cands = record["candidates"]
    if len(cands) > len(LABELS):
        raise ValueError(f"{len(cands)} candidates > {len(LABELS)} labels")
    hist = record["history"][-cfg.max_history:]
    history_text = "\n".join(f"- {render_item(store, h, mode, cfg)}" for h in hist)
    cand_text = "\n".join(f"{LABELS[i]}. {render_item(store, c, mode, cfg)}" for i, c in enumerate(cands))
    return f"""You are a recommendation ranking assistant.

Choose exactly ONE item the user is most likely to interact with next.

User history:
{history_text}

Candidate items:
{cand_text}

{answer_format(len(cands))}""".strip()


def target_label(record: dict) -> str:
    return LABELS[record["target_pos"]]


# ----- chat template: single shared function for train and score -----

def render_chat(tokenizer, user_message: str) -> str:
    """User-only chat, generation prompt, thinking disabled. Used identically at train and test."""
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": user_message}],
        tokenize=False, add_generation_prompt=True, enable_thinking=False,
    )


def label_token_ids(tokenizer) -> List[int]:
    """Token id of each label, encoded WITHOUT a leading space (the answer starts right after
    the template's newline). Raises unless each label is exactly one token and all differ (G5)."""
    ids = []
    for lab in LABELS:
        enc = tokenizer.encode(lab, add_special_tokens=False)
        if len(enc) != 1:
            raise ValueError(f"label {lab!r} is {len(enc)} tokens: {enc}")
        ids.append(enc[0])
    if len(set(ids)) != len(ids):
        raise ValueError("label token ids are not distinct")
    return ids


def encode_example(tokenizer, user_message: str, max_len: int = 6144) -> List[int]:
    """Prompt token ids (template applied). Raises if longer than max_len - 1 (room for the label).
    No silent truncation (bug C3)."""
    text = render_chat(tokenizer, user_message)
    ids = tokenizer.encode(text, add_special_tokens=False)
    if len(ids) + 1 > max_len:
        raise ValueError(f"prompt has {len(ids)} tokens, exceeds max_seq_length {max_len}")
    return ids
