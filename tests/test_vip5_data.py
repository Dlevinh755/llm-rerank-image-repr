import pytest
import torch

from llm_rerank.baselines.vip5.data import EXTRA, collate, encode_prompt, prompt_text, whole_word_ids


class StubTok:
    """Whitespace tokenizer that mimics SentencePiece word starts with a leading marker."""
    eos_token_id = 1

    def __init__(self):
        self.vocab = {EXTRA: 500}

    def tokenize(self, text):
        """Like HF: special tokens (<extra_id_0>) are split out before word splitting, so "<extra_id_0>," gives
        [<extra_id_0>, ","] (the comma is not a word start, as with SentencePiece after a special token)."""
        out = []
        for w in text.replace("\n", " ").split():
            parts = w.split(EXTRA)
            for i, p in enumerate(parts):
                if i:
                    out.append(EXTRA)
                if p:
                    out.append(p if (i and p == ",") else "\u2581" + p)
        return out

    def convert_tokens_to_ids(self, x):
        if isinstance(x, str):
            return self.vocab.setdefault(x, 500 if x == EXTRA else 10 + len(self.vocab))
        return [self.convert_tokens_to_ids(t) for t in x]


def test_prompt_has_commas_and_two_placeholders_per_candidate():
    t = prompt_text(7, [3, 9], 2)
    assert t.endswith(f"item_3 {EXTRA} {EXTRA}, item_9 {EXTRA} {EXTRA}")
    assert "user_7" in t


def test_encode_counts_and_eos():
    tok = StubTok()
    ids, www, cat = encode_prompt(tok, 1, list(range(1, 51)), 2, 2000)
    assert sum(cat) == 100 and ids[-1] == 1 and www[-1] == 0
    assert len(ids) == len(www) == len(cat)
    assert all(b >= a for a, b in zip(www[:-1], www[1:-1]))          # non-decreasing


def test_no_silent_truncation():
    with pytest.raises(ValueError):
        encode_prompt(StubTok(), 1, list(range(1, 51)), 2, 100)


def test_whole_word_ids_increment_on_word_starts_and_placeholders():
    assert whole_word_ids(["\u2581a", "b", EXTRA, "\u2581c"]) == [1, 1, 2, 3]


def test_visual_features_follow_candidate_order():
    vis_table = torch.arange(0, 11, dtype=torch.float32).unsqueeze(1).repeat(1, 4)   # row i == i
    cand = torch.tensor([[5, 2, 9]])
    enc = [encode_prompt(StubTok(), 1, [5, 2, 9], 2, 200)]
    _, _, cat, _, vis = collate(enc, cand, vis_table)
    assert vis.shape == (1, 3, 4)
    assert vis[0, :, 0].tolist() == [5.0, 2.0, 9.0]                   # candidate k <-> row k, no repeat_interleave shift
    assert int(cat.sum()) == 3 * 2
