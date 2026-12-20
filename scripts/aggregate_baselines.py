"""Table 5: baselines vs the LLM re-rankers on the SAME fixed candidates, 95% bootstrap CI (1000, by user),
paired bootstrap + Wilcoxon of each reference LLM run against every baseline (NDCG@10).
Usage: python scripts/aggregate_baselines.py --dataset beauty --baselines random popularity lrurec vbpr mmgcn \
         --llm 4B:text 4B:caption --ref 4B:caption
Missing runs are skipped (with a warning); users must match across runs."""
import argparse, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from llm_rerank.metrics import per_user_metrics
from llm_rerank.stats import paired_bootstrap, wilcoxon_p
from aggregate import extra_tex, fmt_ci

COLS = ["Recall@1", "Recall@5", "Recall@10", "Recall@20", "NDCG@5", "NDCG@10", "NDCG@20"]
# MMGCN = Wei et al. 2019. The paper's Table 5 says "MGCN [35]" (Yu et al. 2023) for what was actually MMGCN: rename it
# to MMGCN and cite Wei 2019 in the paper. MGCN (Yu 2023) is now a separate, optional row. SIGMA is dropped (no code in the old repo, old numbers below random).
NAME = {"random": "Random", "popularity": "Popularity", "lrurec": "LRURec", "vbpr": "VBPR", "mmgcn": "MMGCN",
        "mgcn": "MGCN", "vip5": "VIP5-direct (T5-base, no history)",   # old direct-only variant
        "vip5paper": "VIP5"}                      # paper-faithful variant (run_vip5_paper.py); pass --baselines ... vip5paper
# MGCN = Yu et al. 2023 (optional; only if it finished by 2026-12-21)
MODE = {"text": "Text", "caption": "CAP-BLIP2", "viu": "MLLM-VD"}


def load_dir(d):
    f = Path(d) / "rankings.jsonl"
    if not f.exists():
        return None
    mf = Path(d) / "metrics.json"
    san = json.loads(mf.read_text()).get("sanity") if mf.exists() else None
    if san is not None and not san.get("sanity_pass", False):
        print(f"WARNING: {d} failed its sanity gate (Recall@10 CI {san['ci_lo']:.4f}-{san['ci_hi']:.4f} not above "
              f"random {san['random']}): left out of Table 5")
        return None
    rows = sorted((json.loads(l) for l in open(f)), key=lambda r: r["user_id"])
    return {"dir": Path(d), "users": [r["user_id"] for r in rows], "pu": per_user_metrics([r["rank"] for r in rows])}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outputs", default="outputs")
    ap.add_argument("--dataset", default="beauty")
    ap.add_argument("--cand", default="random49")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--baselines", nargs="+", default=["random", "popularity", "lrurec", "vbpr", "mmgcn", "mgcn", "vip5"])
    ap.add_argument("--llm", nargs="+", default=["4B:text", "4B:caption"])
    ap.add_argument("--ref", default="4B:caption")
    a = ap.parse_args()
    root = Path(a.outputs) / a.dataset
    runs = {}
    for b in a.baselines:
        runs[NAME.get(b, b)] = load_dir(root / f"base-{b}_s{a.seed}_{a.cand}")
    for l in a.llm:
        size, mode = l.split(":")
        runs[f"Qwen3-{size} {MODE[mode]}"] = load_dir(root / f"{size}_{mode}_s{a.seed}_{a.cand}")
    rs, rm = a.ref.split(":")
    ref_name = f"Qwen3-{rs} {MODE[rm]}"
    ref = runs.get(ref_name)
    L = ["\\begin{tabular}{l" + "c" * len(COLS) + "cc}", "\\toprule",
         "Method & " + " & ".join(COLS) + f" & $p_{{boot}}$ vs {ref_name} & $p_{{Wilcoxon}}$ \\\\", "\\midrule"]
    for name, r in runs.items():
        if r is None:
            print("WARNING: missing run", name); continue
        if ref is not None:
            assert r["users"] == ref["users"], f"user mismatch for {name}"
        cells = " & ".join(fmt_ci(r["pu"][c], a.seed) for c in COLS)
        if ref is None or r is ref:
            tail = " & -- & --"
        else:
            x, y = ref["pu"]["NDCG@10"], r["pu"]["NDCG@10"]
            tail = f" & {paired_bootstrap(x, y, 10000, a.seed)['p_bootstrap']:.4f} & {wilcoxon_p(x, y):.4f}"
        L.append(f"{name} & {cells}{tail} \\\\")
    L += ["\\bottomrule", "\\end{tabular}"]
    out = Path(a.outputs) / "tables"; out.mkdir(parents=True, exist_ok=True)
    f = out / f"baselines_{a.dataset}_{a.cand}.tex"
    f.write_text("\n".join(L) + "\n% MMGCN = Wei et al. (2019); MGCN = Yu et al. (2023). The old 'MGCN [35]' row was MMGCN: rename + cite Wei 2019.\n"
                 + f"% All methods scored on the same fixed candidate file ({a.cand}); 1 seed ({a.seed}); "
                 "CI: bootstrap over users (1000); paired tests are for NDCG@10 of the reference vs each row.\n")
    (out / f"extra_baselines_{a.dataset}_{a.cand}.tex").write_text(
        extra_tex([(n, r["dir"]) for n, r in runs.items() if r is not None], a.seed, "Method"))
    print("written", f, "and the appendix table extra_" + f.name)


if __name__ == "__main__":
    main()
