"""Paper-faithful VIP5 inputs (Geng et al. 2023; official code jeykigung/VIP5 src/data.py + src/all_templates.py,
MIT licence). Used by scripts/run_vip5_paper.py; the original direct-only variant (data.py) is untouched.

What follows the official code
  * task families `sequential` (A-1..A-8 for training, A-9 held out) and `direct` (B-1..B-7 training, B-8 held out);
    template text copied from all_templates.py;
  * items are written as their integer id followed by R image placeholders `<extra_id_0>` (R = 2), lists joined
    with ", " (sequential histories: "-> " with probability 0.5), user as `user_<id>`;
  * per epoch and per user: 5 samples from A-1..A-6, 5 from A-7/A-8 (yes/no, negative with prob. 0.5),
    5 from B-1..B-4 (yes/no), 5 from B-5..B-7 (target + 99 random non-interacted items, shuffled);
  * sequential training windows as in the official code: with line = [user] + items, end in
    range(max(2, L-6), L-3), start in range(1, min(4, end)), history = line[start:end+1], target = line[end+1]
    -> the validation and test items (last two) are never training targets or history;
  * direct training targets drawn from the training items only (official: sequence[1:-2]);
  * negatives: uniform over items the user never interacted with (train, val or test).

Deviations (no data / not applicable here; see results/vip5_paper/README.md)
  * explanation family (C-*) dropped: the dataset has no review text / Sentires features;
  * templates that use a user description (`user_desc`, from reviewer names) get `user_<id>` instead;
  * the official join leaves the LAST list item without placeholders in the string we could read; here every
    item, the last included, carries its R placeholders so each listed item has its image (assumption, flagged);
  * T5TokenizerFast instead of the official P5Tokenizer (T5 SentencePiece; extra-id handling identical).
"""
import random
from typing import Dict, List, Sequence, Tuple

import numpy as np

from .data import EXTRA, MAX_WHOLE_WORDS, whole_word_ids

# ---- templates (official all_templates.py); fields: see SLOTS ----
SEQ_OPEN = {   # (template, uses_user_desc)
    "A-1": ("Given the following purchase history of user_{} : \n {} \n predict next possible item to be purchased by the user ?", False),
    "A-2": ("I find the purchase history list of user_{} : \n {} \n I wonder what is the next item to recommend to the user . Can you help me decide ?", False),
    "A-3": ("Here is the purchase history list of user_{} : \n {} \n try to recommend next item to the user", False),
    "A-4": ("Given the following purchase history of {} : \n {} \n predict next possible item for the user", True),
    "A-5": ("Based on the purchase history of {} : \n {} \n Can you decide the next item likely to be purchased by the user ?", True),
    "A-6": ("Here is the purchase history of {} : \n {} \n What to recommend next for the user ?", True),
}
SEQ_YESNO = {
    "A-7": ("user_{} has the following purchase history : \n {} \n does the user likely to buy {} {} next ?", False),
    "A-8": ("According to {} 's purchase history list : \n {} \n Predict whether the user will purchase {} {} next ?", True),
}
SEQ_HELDOUT = {"A-9": ("According to the purchase history of {} : \n {} \n Can you recommend the next possible item to the user ?", True)}
DIRECT_YESNO = {   # order of slots differs per template -> explicit formatter
    "B-1": "Will user_{u} likely to interact with item_{i} {v} ?",
    "B-2": "Shall we recommend item_{i} {v} to {d} ?",
    "B-3": "For {d}, do you think it is good to recommend {i} {v} ?",
    "B-4": "I would like to recommend some items for user_{u} . Is the following item a good choice ? \n {i} {v}",
}
DIRECT_LIST = {
    "B-5": "Which item of the following to recommend for {d} ? \n {c}",
    "B-6": "Choose the best item from the candidates to recommend for {d} ? \n {c}",
    "B-7": "Pick the most suitable item from the following list and recommend to user_{u} : \n {c}",
}
DIRECT_HELDOUT = {"B-8": "We want to make recommendation for user_{u} . Select the best item from these candidates : \n {c}"}
TRAIN_TEMPLATES = {"sequential": list(SEQ_OPEN) + list(SEQ_YESNO), "direct": list(DIRECT_YESNO) + list(DIRECT_LIST)}
EVAL_TEMPLATES = {"sequential": "A-3", "direct": "B-5"}      # the "seen" test prompts of the paper
N_PER_GROUP = 5            # official train_sample_numbers {'sequential': (5, 5), 'direct': (5, 5)}
N_TRAIN_NEG_LIST = 99      # official direct list: 99 negatives + target


def id_permutation(n_items: int, seed: int) -> np.ndarray:
    """perm[old id] = new id; a fixed seeded permutation of 1..n_items (perm[0] = 0, the padding row).
    Our ids follow the ASIN order, so the digits VIP5 reads carry information; shuffled ids remove it (--shuffle-ids)."""
    return np.concatenate([[0], np.random.default_rng([seed, 77]).permutation(n_items) + 1]).astype(np.int64)


def remap_splits(splits: Dict[int, dict], perm: np.ndarray) -> Dict[int, dict]:
    return {u: {k: [int(perm[i]) for i in v] for k, v in s.items()} for u, s in splits.items()}


def remap_rows(rows: List[dict], perm: np.ndarray) -> List[dict]:
    """Copies with new item ids; order, target position and user are unchanged."""
    return [{**r, "history": [int(perm[i]) for i in r["history"]], "candidates": [int(perm[i]) for i in r["candidates"]],
             "target": int(perm[r["target"]])} for r in rows]


def user_desc(u: int) -> str:
    return f"user_{u}"


def vis(R: int) -> str:
    return " ".join([EXTRA] * R)


def render_list(items: Sequence[int], R: int, sep: str = ", ") -> str:
    """`id <img>*R` for every item, joined by sep (the last item keeps its placeholders, see module doc)."""
    return sep.join(f"{i} {vis(R)}" for i in items)


# ---- one sample = (text, image item ids in placeholder order, target text, task) ----
Sample = Tuple[str, List[int], str, str]


def seq_window(rng: random.Random, train_items: List[int], val: int, test: int):
    """Official sequential training window on line = [user] + items (items = train + [val, test])."""
    line = [None] + list(train_items) + [val, test]
    L = len(line)
    end = rng.choice(range(max(2, L - 6), L - 3))
    start = rng.choice(range(1, min(4, end)))
    return line[start:end + 1], line[end + 1]


def sample_neg(rng: np.random.Generator, pool: np.ndarray, k: int) -> List[int]:
    return [int(x) for x in rng.choice(pool, size=k, replace=False)]


def make_epoch_samples(splits: Dict[int, dict], pools: Dict[int, np.ndarray], seed: int, epoch: int, R: int = 2,
                       n_per_group: int = N_PER_GROUP, n_neg_list: int = N_TRAIN_NEG_LIST) -> List[Sample]:
    rng = random.Random(f"vip5paper-{seed}-{epoch}")
    nrng = np.random.default_rng([seed, 23, epoch])
    out: List[Sample] = []
    for u in sorted(splits):
        s = splits[u]
        tr, val, test = list(s["train"]), s["val"][0], s["test"][0]
        for _ in range(n_per_group):                                   # A-1..A-6
            hist, tgt = seq_window(rng, tr, val, test)
            k = rng.choice(list(SEQ_OPEN)); t, ud = SEQ_OPEN[k]
            sep = "-> " if rng.random() > 0.5 else ", "
            out.append((t.format(user_desc(u) if ud else u, render_list(hist, R, sep)), list(hist), str(tgt), "sequential"))
        for _ in range(n_per_group):                                   # A-7 / A-8
            hist, tgt = seq_window(rng, tr, val, test)
            k = rng.choice(list(SEQ_YESNO)); t, ud = SEQ_YESNO[k]
            sep = "-> " if rng.random() > 0.5 else ", "
            pos = rng.random() > 0.5
            cand = tgt if pos else sample_neg(nrng, pools[u], 1)[0]
            out.append((t.format(user_desc(u) if ud else u, render_list(hist, R, sep), cand, vis(R)),
                        list(hist) + [cand], "yes" if pos else "no", "sequential"))
        for _ in range(n_per_group):                                   # B-1..B-4
            pos = rng.random() > 0.5
            item = rng.choice(tr) if pos else sample_neg(nrng, pools[u], 1)[0]
            k = rng.choice(list(DIRECT_YESNO))
            out.append((DIRECT_YESNO[k].format(u=u, i=item, v=vis(R), d=user_desc(u)), [item],
                        "yes" if pos else "no", "direct"))
        for _ in range(n_per_group):                                   # B-5..B-7
            tgt = rng.choice(tr)
            cands = sample_neg(nrng, pools[u], n_neg_list) + [tgt]
            rng.shuffle(cands)
            k = rng.choice(list(DIRECT_LIST))
            out.append((DIRECT_LIST[k].format(u=u, d=user_desc(u), c=render_list(cands, R)), cands, str(tgt), "direct"))
    return out


def eval_prompt(task: str, user: int, history: List[int], candidates: List[int], R: int = 2) -> Tuple[str, List[int]]:
    """Scoring prompts (A-3 with the full history before the target / B-5 with the 50 fixed candidates)."""
    if task == "sequential":
        t, _ = SEQ_OPEN[EVAL_TEMPLATES["sequential"]]
        return t.format(user, render_list(history, R)), list(history)
    if task == "direct":
        return DIRECT_LIST[EVAL_TEMPLATES["direct"]].format(u=user, d=user_desc(user), c=render_list(candidates, R)), list(candidates)
    raise ValueError(task)


def encode(tok, text: str, img_items: Sequence[int], R: int, max_len: int):
    """-> (input_ids, whole_word_ids, category_ids). Never truncates: raises if the prompt is too long, if the number
    of placeholders != R * len(img_items), or if whole-word ids overflow the official 1024-entry table."""
    toks = tok.tokenize(text)
    ids = tok.convert_tokens_to_ids(toks) + [tok.eos_token_id]
    www = whole_word_ids(toks) + [0]
    extra_id = tok.convert_tokens_to_ids(EXTRA)
    cat = [1 if i == extra_id else 0 for i in ids]
    if len(ids) > max_len:
        raise ValueError(f"prompt has {len(ids)} tokens > max_len {max_len}")
    if sum(cat) != R * len(img_items):
        raise ValueError(f"{sum(cat)} placeholders, expected {R * len(img_items)}")
    if max(www) >= MAX_WHOLE_WORDS:
        raise ValueError(f"whole-word id {max(www)} >= {MAX_WHOLE_WORDS}")
    return ids, www, cat


def encode_target_texts(tok, texts: Sequence[str], max_len: int = 16):
    """[N, T] label ids (+EOS), pad = -100."""
    enc = tok(list(texts), padding=True, truncation=True, max_length=max_len, return_tensors="pt")["input_ids"].clone()
    enc[enc == tok.pad_token_id] = -100
    return enc
