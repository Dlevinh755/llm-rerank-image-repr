"""G5: the 50 labels are 50 distinct single tokens, and the train/score label encoding agree
(label directly after the template's generation prompt, no leading space).
Usage: python scripts/check_labels.py [--model Qwen/Qwen3-0.6B]  (run for every size)"""
import argparse, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from transformers import AutoTokenizer
from llm_rerank.prompt import LABELS, label_token_ids, render_chat


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", nargs="+", default=["Qwen/Qwen3-0.6B", "Qwen/Qwen3-1.7B", "Qwen/Qwen3-4B"])
    a = ap.parse_args()
    for m in a.model:
        tok = AutoTokenizer.from_pretrained(m)
        ids = label_token_ids(tok)                       # raises if not 1 token / not distinct
        base = tok.encode(render_chat(tok, "x"), add_special_tokens=False)
        for lab, i in zip(LABELS, ids):                  # re-tokenizing prompt+label == prompt ids + [label id]
            full = tok.encode(render_chat(tok, "x") + lab, add_special_tokens=False)
            assert full == base + [i], f"{m}: boundary mismatch for {lab!r}"
        print(f"{m}: 50 labels, 50 distinct single tokens, boundary-consistent. tail of template: {tok.decode(base[-6:])!r}")
    print("G5: PASS")


if __name__ == "__main__":
    main()
