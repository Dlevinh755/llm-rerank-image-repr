"""G3: prompt token statistics with the Qwen3 tokenizer (+ 2 sample prompts per mode), for text, caption and
one or more VIU versions. Tokenizer only, no GPU.
A mode that cannot be built (missing caption/VIU file, missing item) is a FAIL, never skipped silently.
Exit code 0 only on PASS. Writes outputs/g3_<dataset>.json (read by make_configs.py --main-viu auto).

Main VD rule (fixed BEFORE E1, decided from prompt LENGTH only, never from any test metric):
  if max tokens of viu:structured over train AND test < 6144  -> main VD = structured,
                                                       E3 = sentence_v1 + structured_reduced
  else                                                        -> main VD = structured_reduced,
                                                       E3 = sentence_v1 + structured
G3 passes when text, caption and the main VD are all < 6144 on both splits. A non-main (E3) variant that is
too long is not truncated: its config gets a larger train.max_seq_length (recorded in the report).
Usage: python scripts/prompt_report.py --data data/processed/beauty \
           --viu-versions structured structured_reduced sentence_v1
       python scripts/prompt_report.py --configs configs/e2_*.yaml configs/e4_*.yaml   (G3 for given run configs:
           their own mode / viu_version / item_format / image_max_chars vs their train.max_seq_length; the validation
           prompts are measured too when the config has val_each_epoch)"""
import argparse, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from transformers import AutoTokenizer
from llm_rerank import candidates as C
from llm_rerank.bench import token_stats
from llm_rerank.config import load_config
from llm_rerank.prompt import PromptCfg, build_prompt, encode_example
from llm_rerank.store import ItemStore, load_splits

LIMIT = 6144                                     # TrainCfg.max_seq_length; prompts are never truncated
SPLITS = ("train_candidates", "test_random49")
VIU_ALL = ("structured", "structured_reduced", "sentence_v1")


def max_tokens(report, name):
    st = report.get(name, {})
    vals = [st.get(sp, {}).get("max") for sp in SPLITS]
    return None if any(v is None for v in vals) else max(vals)


def main_vd(report):
    """-> (main version or None, reason) following the rule in the module docstring."""
    m = max_tokens(report, "viu:structured")
    if m is None:
        return None, "viu:structured not measured on both splits"
    if m < LIMIT:
        return "structured", f"structured max {m} < {LIMIT}"
    return "structured_reduced", f"structured max {m} >= {LIMIT}"


def needed_len(n):
    return ((n + 1 + 511) // 512) * 512          # strictly above the longest prompt, multiple of 512


def measure(tok, rows, mode, store, pcfg=None):
    """-> token_stats dict, or raises KeyError when a feature is missing."""
    return token_stats([len(encode_example(tok, build_prompt(r, mode, store, pcfg), 10 ** 9)) for r in rows])


def config_report(tok, paths, limit, samples):
    """G3 for explicit run configs. -> failures list."""
    failures, cache = [], {}                     # configs that differ only in size / seed / epochs share their prompts
    for p in paths:
        c = load_config(p)
        store = ItemStore.load(c.data_dir, c.viu_version)
        pcfg = PromptCfg(c.item_format, c.image_max_chars, c.max_history)
        trains = not (c.zero_shot or c.candidates == "lrurec50")
        for sp in (["train_candidates"] if trains else []) + (["val_random49"] if c.val_each_epoch else []) + [Path(c.candidate_file()).stem]:
            key = (c.data_dir, sp, c.mode, c.viu_version if c.mode == "viu" else None, c.item_format, c.image_max_chars, c.max_history)
            rows = (C.build_val_random49(load_splits(c.data_dir), store.n_items()) if sp == "val_random49"
                    else C.read_jsonl(Path(c.data_dir) / "candidates" / f"{sp}.jsonl"))[:limit]
            try:
                st = cache[key] = cache[key] if key in cache else measure(tok, rows, c.mode, store, pcfg)
            except KeyError as e:
                failures.append(f"{Path(p).name}/{sp}: missing features ({e})"); print("FAIL", failures[-1]); continue
            bad = st["max"] >= c.train.max_seq_length
            print(f"[{Path(p).name} {sp}] mean={st['mean']:.0f} max={st['max']} limit={c.train.max_seq_length} {'TOO LONG' if bad else 'OK'}", flush=True)
            if bad:
                failures.append(f"{Path(p).name}/{sp}: max {st['max']} >= {c.train.max_seq_length}")
        for r in rows[:samples]:
            print("-" * 70, f"\n{Path(p).name} user {r['user_id']}\n", build_prompt(r, c.mode, store, pcfg))
    return failures


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/processed/beauty")
    ap.add_argument("--viu-versions", nargs="+", default=list(VIU_ALL))
    ap.add_argument("--model", default="Qwen/Qwen3-0.6B")
    ap.add_argument("--limit", type=int, default=None, help="first N rows per split (debug only; G3 needs all)")
    ap.add_argument("--samples", type=int, default=2)
    ap.add_argument("--out", default=None, help="default outputs/g3_<dataset>.json")
    ap.add_argument("--configs", nargs="+", default=None, help="check these run configs instead of the mode/version matrix")
    a = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(a.model)
    if a.configs:
        failures = config_report(tok, a.configs, a.limit, a.samples)
        for f in failures:
            print("  -", f)
        print("G3:", "PASS" if not failures else "FAIL")
        sys.exit(0 if not failures else 1)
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
            if sp == "test_random49":
                for r in rows[sp][: a.samples]:
                    print("-" * 70, f"\n{name} user {r['user_id']}\n", build_prompt(r, mode, store))
    main, why = main_vd(report)
    if main is None:
        failures.append(f"main VD undecided: {why}")
    else:
        print(f"Main VD: {main}  ({why})")
    must = ["text", "caption"] + ([f"viu:{main}"] if main else [])
    for name in must:
        m = max_tokens(report, name)
        if name not in report:
            failures.append(f"{name}: not measured (pass it in --viu-versions)")
        elif m is not None and m >= LIMIT:
            failures.append(f"{name}: max {m} >= {LIMIT}")
    e3 = [v for v in VIU_ALL if v != main]
    e3_len = {}
    for v in e3:
        m = max_tokens(report, f"viu:{v}")
        if m is not None and m >= LIMIT:
            e3_len[v] = needed_len(m)
            print(f"E3 variant {v}: max {m} >= {LIMIT} -> its config needs train.max_seq_length {e3_len[v]} (no truncation)")
    ok = not failures
    out = Path(a.out or f"outputs/g3_{Path(a.data).name}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"limit": LIMIT, "full": a.limit is None, "stats": report, "main_vd": main,
                               "main_vd_reason": why, "e3_variants": e3, "e3_max_seq_length": e3_len,
                               "failures": failures, "pass": ok}, indent=1))
    for f in failures:
        print("  -", f)
    print("G3:", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
