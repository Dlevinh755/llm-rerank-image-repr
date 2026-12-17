"""G3: token statistics per mode with the Qwen3 tokenizer + 2 sample prompts per mode.
Needs captions/VIU built, and `transformers` (tokenizer only, no GPU).
Usage: python scripts/prompt_report.py --data data/processed/beauty --viu-version paper"""
import argparse, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from transformers import AutoTokenizer
from llm_rerank import candidates as C
from llm_rerank.bench import token_stats
from llm_rerank.prompt import PromptCfg, build_prompt, encode_example, label_token_ids
from llm_rerank.store import ItemStore


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/processed/beauty")
    ap.add_argument("--viu-version", default="paper")
    ap.add_argument("--model", default="Qwen/Qwen3-0.6B")
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(a.model)
    store = ItemStore.load(a.data, a.viu_version)
    ok = True
    for split in ("train_candidates", "test_random49"):
        rows = C.read_jsonl(Path(a.data) / "candidates" / f"{split}.jsonl")[: a.limit]
        for mode in ("text", "caption", "viu"):
            try:
                lens = [len(encode_example(tok, build_prompt(r, mode, store), 10 ** 9)) for r in rows]
            except KeyError as e:
                print(f"[{split}/{mode}] SKIPPED: {e}"); continue
            st = token_stats(lens)
            flag = "OK" if st["max"] < 6144 else "TOO LONG"
            ok &= st["max"] < 6144
            print(f"[{split}/{mode}] mean={st['mean']:.0f} p95={st['p95']:.0f} max={st['max']} {flag}")
            if split == "test_random49":
                for r in rows[:2]:
                    print("-" * 70, f"\n{mode} user {r['user_id']}\n", build_prompt(r, mode, store))
    print("G3:", "PASS" if ok else "FAIL")


if __name__ == "__main__":
    main()
