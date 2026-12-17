"""G3: prompt token statistics with the Qwen3 tokenizer (+ 2 sample prompts per mode), for text, caption and
one or more VIU versions. Tokenizer only, no GPU.
A mode that cannot be built (missing caption/VIU file, missing item) is a FAIL, never skipped silently.
Exit code 0 only on PASS. Writes outputs/g3_report.json (read by make_configs.py).
Usage: python scripts/prompt_report.py --data data/processed/beauty \
           --viu-versions structured structured_reduced sentence_v1"""
import argparse, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from transformers import AutoTokenizer
from llm_rerank import candidates as C
from llm_rerank.bench import token_stats
from llm_rerank.prompt import build_prompt, encode_example
from llm_rerank.store import ItemStore

LIMIT = 6144                                     # TrainCfg.max_seq_length; prompts are never truncated
SPLITS = ("train_candidates", "test_random49")


def measure(tok, rows, mode, store):
    """-> token_stats dict, or raises KeyError when a feature is missing."""
    return token_stats([len(encode_example(tok, build_prompt(r, mode, store), 10 ** 9)) for r in rows])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/processed/beauty")
    ap.add_argument("--viu-versions", nargs="+", default=["structured"])
    ap.add_argument("--model", default="Qwen/Qwen3-0.6B")
    ap.add_argument("--limit", type=int, default=None, help="first N rows per split (debug only; G3 needs all)")
    ap.add_argument("--samples", type=int, default=2)
    ap.add_argument("--out", default="outputs/g3_report.json")
    a = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(a.model)
    rows = {sp: C.read_jsonl(Path(a.data) / "candidates" / f"{sp}.jsonl")[: a.limit] for sp in SPLITS}
    jobs = [("text", None), ("caption", None)] + [("viu", v) for v in a.viu_versions]
    report, failures = {}, []
    for mode, ver in jobs:
        name = mode if ver is None else f"viu:{ver}"
        store = ItemStore.load(a.data, ver)
        report[name] = {}
        for sp in SPLITS:
            try:
                st = measure(tok, rows[sp], mode, store)
            except KeyError as e:
                print(f"[{sp}/{name}] FAIL: cannot build prompts ({e}) - feature file missing or incomplete")
                report[name][sp] = {"error": str(e)}; failures.append(f"{name}/{sp}: missing features"); continue
            flag = "OK" if st["max"] < LIMIT else f"TOO LONG (>= {LIMIT})"
            print(f"[{sp}/{name}] mean={st['mean']:.0f} p95={st['p95']:.0f} max={st['max']} {flag}")
            report[name][sp] = st
            if st["max"] >= LIMIT:
                failures.append(f"{name}/{sp}: max {st['max']} >= {LIMIT}")
            if sp == "test_random49":
                for r in rows[sp][: a.samples]:
                    print("-" * 70, f"\n{name} user {r['user_id']}\n", build_prompt(r, mode, store))
    ok = not failures
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps({"limit": LIMIT, "full": a.limit is None, "stats": report,
                                       "failures": failures, "pass": ok}, indent=1))
    for f in failures:
        print("  -", f)
    print("G3:", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
