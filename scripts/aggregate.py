"""Aggregate runs into LaTeX tables: main results with bootstrap 95% CI (1000 resamples over
users), paired tests between modes at the same model size (paired bootstrap + Wilcoxon),
dataset statistics, efficiency. One seed per config -> CI reflects user sampling only.
Usage: python scripts/aggregate.py --dataset beauty --candidates random49"""
import argparse, json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from llm_rerank.metrics import per_user_metrics
from llm_rerank.stats import bootstrap_ci, paired_bootstrap, wilcoxon_p
from llm_rerank.ties import load_tie_run

SIZES, MODES = ["0.6B", "1.7B", "4B"], ["text", "caption", "viu"]
MODE_NAME = {"text": "Text", "caption": "CAP", "viu": "VD"}
COLS = ["Recall@1", "Recall@5", "Recall@10", "NDCG@5", "NDCG@10", "NDCG@20"]
EXTRA = ["Recall@10", "NDCG@10", "MRR", "Recall@5", "NDCG@5"]     # appendix table: the two main metrics + the added ones
EXTRA_NOTE = ("% Appendix table. Expected values under uniformly random tie-breaking (llm_rerank/ties.py); MRR over the whole list of 50 "
              "candidates, 0 if the target is absent. 95% CI: bootstrap over users, 1000 resamples.\n")


def load_run(root, dataset, size, mode, seed, cand, tag=""):
    d = Path(root) / dataset / f"{size}_{mode}_s{seed}_{cand}{('_' + tag) if tag else ''}"
    if not (d / "rankings.jsonl").exists():
        return None
    rows = [json.loads(l) for l in open(d / "rankings.jsonl")]
    rows.sort(key=lambda r: r["user_id"])
    return {"dir": d, "users": [r["user_id"] for r in rows],
            "pu": per_user_metrics([r["rank"] for r in rows]),
            "eff": json.loads((d / "efficiency.json").read_text()) if (d / "efficiency.json").exists() else {}}


def fmt_ci(x, seed):
    m, lo, hi = bootstrap_ci(x, 1000, seed=seed)
    return f"{m:.4f} \\scriptsize[{lo:.4f},{hi:.4f}]"


def extra_tex(named_dirs, seed=42, head="Run"):
    """LaTeX appendix table (EXTRA columns, expected metrics) for [(name, run directory)]."""
    L = ["\\begin{tabular}{l" + "c" * len(EXTRA) + "}", "\\toprule", f"{head} & " + " & ".join(EXTRA) + " \\\\", "\\midrule"]
    for n, d in named_dirs:
        pu = load_tie_run(d)["pu"]["expected"]
        L.append(f"{n} & " + " & ".join(fmt_ci(pu[c], seed) for c in EXTRA) + " \\\\")
    return "\n".join(L + ["\\bottomrule", "\\end{tabular}"]) + "\n" + EXTRA_NOTE


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outputs", default="outputs")
    ap.add_argument("--dataset", default="beauty")
    ap.add_argument("--candidates", default="random49")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    out = Path(a.outputs) / "tables"; out.mkdir(parents=True, exist_ok=True)
    runs = {(s, m): load_run(a.outputs, a.dataset, s, m, a.seed, a.candidates, a.tag) for s in SIZES for m in MODES}
    n_runs = sum(r is not None for r in runs.values())
    note = f"{n_runs} runs, 1 seed ({a.seed}) per configuration; 95\\% CI: bootstrap over users, 1000 resamples."

    # main table
    L = ["\\begin{tabular}{ll" + "c" * len(COLS) + "}", "\\toprule",
         "Model & Mode & " + " & ".join(c.replace("@", "@") for c in COLS) + " \\\\", "\\midrule"]
    for s in SIZES:
        for m in MODES:
            r = runs[(s, m)]
            if r is None:
                continue
            L.append(f"Qwen3-{s} & {MODE_NAME[m]} & " + " & ".join(fmt_ci(r['pu'][c], a.seed) for c in COLS) + " \\\\")
        L.append("\\midrule")
    L[-1] = "\\bottomrule"; L.append("\\end{tabular}")
    (out / f"main_{a.dataset}_{a.candidates}.tex").write_text("\n".join(L) + f"\n% {note}\n")

    (out / f"extra_{a.dataset}_{a.candidates}.tex").write_text(extra_tex(
        [(f"Qwen3-{s} {MODE_NAME[m]}", r["dir"]) for (s, m), r in runs.items() if r is not None], a.seed))

    # paired tests
    P = ["\\begin{tabular}{llcccc}", "\\toprule",
         "Model & Comparison & $\\Delta$NDCG@10 [95\\% CI] & $p_{boot}$ & $p_{Wilcoxon}$ & $\\Delta$R@10 \\\\", "\\midrule"]
    for s in SIZES:
        for x, y in (("caption", "text"), ("viu", "text"), ("viu", "caption")):
            rx, ry = runs[(s, x)], runs[(s, y)]
            if rx is None or ry is None:
                continue
            assert rx["users"] == ry["users"], "runs must cover the same users"
            ax, ay = rx["pu"]["NDCG@10"], ry["pu"]["NDCG@10"]
            pb = paired_bootstrap(ax, ay, 10000, a.seed)
            pw = wilcoxon_p(ax, ay)
            dr = float(np.mean(rx["pu"]["Recall@10"]) - np.mean(ry["pu"]["Recall@10"]))
            P.append(f"Qwen3-{s} & {MODE_NAME[x]} vs {MODE_NAME[y]} & {pb['diff']:+.4f} \\scriptsize[{pb['ci_lo']:+.4f},{pb['ci_hi']:+.4f}] "
                     f"& {pb['p_bootstrap']:.4f} & {pw:.4f} & {dr:+.4f} \\\\")
    P += ["\\bottomrule", "\\end{tabular}"]
    (out / f"paired_{a.dataset}_{a.candidates}.tex").write_text("\n".join(P) + f"\n% {note} Paired bootstrap: 10000 resamples; two-sided.\n")

    # efficiency
    E = ["\\begin{tabular}{llrrrrr}", "\\toprule",
         "Model & Mode & train (min) & score (s/user) & tokens mean & tokens max & VRAM (GB) \\\\", "\\midrule"]
    for s in SIZES:
        for m in MODES:
            r = runs[(s, m)]
            if r is None or not r["eff"]:
                continue
            e = r["eff"]; tk = e.get("score_prompt_tokens", {})
            E.append(f"Qwen3-{s} & {MODE_NAME[m]} & {e.get('train_seconds', 0) / 60:.1f} & {e.get('score_sec_per_user', 0):.3f} & "
                     f"{tk.get('mean', 0):.0f} & {tk.get('max', 0)} & {max(e.get('train_peak_vram_gb', 0), e.get('score_peak_vram_gb', 0)):.1f} \\\\")
    E += ["\\bottomrule", "\\end{tabular}"]
    shared = [f"{s}/{m}={runs[(s, m)]['eff'].get('concurrent_gpu_jobs')}" for s in SIZES for m in MODES
              if runs[(s, m)] is not None and runs[(s, m)]["eff"] and runs[(s, m)]["eff"].get("concurrent_gpu_jobs") != 1]
    if shared:
        msg = ("WARNING efficiency table: runs that shared the GPU or have unknown concurrency "
               f"(concurrent_gpu_jobs != 1): {shared}. Their timings/VRAM are not comparable; rerun them alone for R7.")
        print(msg)
        E.append("% " + msg)
    (out / f"efficiency_{a.dataset}_{a.candidates}.tex").write_text("\n".join(E) + "\n")

    # dataset statistics (all processed datasets found)
    D = ["\\begin{tabular}{lrrrrr}", "\\toprule", "Dataset & Users & Items & Interactions & Avg. len & Sparsity \\\\", "\\midrule"]
    for p in sorted(Path("data/processed").glob("*/stats.json")):
        st = json.loads(p.read_text())
        D.append(f"{p.parent.name.capitalize()} & {st['users']:,} & {st['items']:,} & {st['interactions']:,} & "
                 f"{st['avg_seq_len']:.2f} & {100 * st['sparsity']:.2f}\\% \\\\")
    D += ["\\bottomrule", "\\end{tabular}"]
    (out / "dataset_stats.tex").write_text("\n".join(D) + "\n")
    print("written to", out, "|", note)


if __name__ == "__main__":
    main()
