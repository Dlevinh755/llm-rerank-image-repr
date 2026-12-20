"""MRR, Recall@5 and NDCG@5 (next to the main metrics R@10 and NDCG@10) for every stored run, from rankings.jsonl only (CPU, no
model is run). Expected values under random tie-breaking (ties.py), 95% bootstrap CI over users (1000, seed 42).
Covers LLM runs, baselines and the rerun; smoke runs are left out. The stored run directories are not modified.
Writes <results>/metrics.csv and one LaTeX appendix table per dataset and candidate set.
Usage: python scripts/extra_metrics.py [--outputs outputs results/vbpr_full/runs_cpu] [--results results/extra_metrics]
The rankings come from HF: snapshot_download(..., allow_patterns="outputs/*/*/rankings.jsonl")"""
import argparse, csv, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from aggregate import EXTRA, extra_tex
from llm_rerank.stats import bootstrap_ci
from llm_rerank.ties import load_tie_run

DATASETS = ("beauty", "sports")


def find_runs(roots):
    """[(dataset, run name, directory)], without smoke runs and interrupted attempts. A name that occurs under two
    roots keeps both runs; the later one is marked with its root."""
    out, seen = [], set()
    for root in roots:
        for ds in DATASETS:
            for f in sorted((Path(root) / ds).glob("*/rankings.jsonl")):
                n = f.parent.name
                if not n.endswith("_smoke") and "_partial_" not in n:
                    out.append((ds, n if (ds, n) not in seen else f"{n} ({Path(root).as_posix()})", f.parent))
                    seen.add((ds, n))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outputs", nargs="+", default=["outputs", "results/vbpr_full/runs_cpu"])
    ap.add_argument("--results", default="results/extra_metrics")
    a = ap.parse_args()
    runs, res = find_runs(a.outputs), Path(a.results)
    assert runs, f"no rankings.jsonl under {a.outputs}"
    res.mkdir(parents=True, exist_ok=True)
    with open(res / "metrics.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["dataset", "run", "n_users"] + [x for c in EXTRA for x in (c, c + "_lo", c + "_hi")])
        for ds, n, d in runs:
            r = load_tie_run(d)
            ci = [bootstrap_ci(r["pu"]["expected"][c], 1000, seed=42) for c in EXTRA]
            w.writerow([ds, n, len(r["users"])] + [f"{v:.6f}" for x in ci for v in x])
            print(f"{ds}/{n}: " + "  ".join(f"{c} {x[0]:.4f}" for c, x in zip(EXTRA, ci)))
    for ds in DATASETS:
        for cand in ("random49", "lrurec50"):
            named = [(n.replace("_", "\\_"), d) for s, n, d in runs if s == ds and f"_{cand}" in n]
            if named:
                (res / f"extra_{ds}_{cand}.tex").write_text(extra_tex(named), encoding="utf-8", newline="\n")
    print(f"{len(runs)} runs -> {res}")


if __name__ == "__main__":
    main()
