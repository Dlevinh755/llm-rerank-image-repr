"""VBPR with the item and visual bias terms (vbpr_full) against the old VBPR, the other baselines and Qwen3-4B.
CPU only. Runs to produce first (the old VBPR is repeated on CPU to rule out a device effect):
  python scripts/run_baseline.py --method vbpr      --device cpu --out-root results/vbpr_full/runs_cpu
  python scripts/run_baseline.py --method vbpr_full --device cpu --out-root results/vbpr_full/runs_cpu
Usage: python scripts/compare_vbpr_full.py   -> results/vbpr_full/ and outputs/tables/baselines_beauty_random49_full.tex"""
import argparse, csv, json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_ties import BASELINES, MODE_NAME, NOTE, NOTE_P, SEED, compare, finish, metric_tex, paired_tex
from llm_rerank.ties import KINDS, load_tie_run


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outputs", default="outputs")
    ap.add_argument("--results", default="results/vbpr_full")
    a = ap.parse_args()
    old, out = Path(a.outputs) / "beauty", Path(a.results)
    new = out / "runs_cpu" / "beauty"
    full, ctrl = (load_tie_run(new / f"base-{m}_s{SEED}_random49") for m in ("vbpr_full", "vbpr"))
    runs = {}
    for b, lab in BASELINES.items():
        runs[lab] = load_tie_run(old / f"base-{b}_s{SEED}_random49")
        if b == "vbpr":
            runs["VBPR + biases (full)"] = full
    for m in ("text", "caption"):
        runs[f"Qwen3-4B {MODE_NAME[m]}"] = load_tie_run(old / f"4B_{m}_s{SEED}_random49")
    ref_rows = runs["VBPR"]["rows"]
    for n, r in runs.items():
        assert [(x["user_id"], x["candidates"], x["target_pos"]) for x in r["rows"]] == \
               [(x["user_id"], x["candidates"], x["target_pos"]) for x in ref_rows], f"{n}: different candidates"

    F = "VBPR + biases (full)"
    t_full = finish([t for n, r in runs.items() if n != F for t in compare(full, r, f"{F} vs {n}", "vbpr_full vs all", False)])
    R = "Qwen3-4B CAP"
    t_tab = finish([t for n, r in runs.items() if n != R for t in compare(runs[R], r, f"{R} vs {n}", "baselines_full (Table 5)", False)])
    text = (metric_tex(runs.items(), "Method") + "\n\n" + paired_tex(t_tab) + "\n" + NOTE + NOTE_P
            + "% VBPR + biases = He & McAuley (2016) eq. 4 with item bias and visual bias; same protocol and settings as VBPR.\n")
    for d in (Path(a.outputs) / "tables", out / "tables"):
        d.mkdir(parents=True, exist_ok=True)
        (d / "baselines_beauty_random49_full.tex").write_text(text, newline="\n")
        (d / "paired_vbpr_full.tex").write_text(paired_tex(t_full) + "\n" + NOTE + NOTE_P, newline="\n")
    eff = {m: json.loads((p / "efficiency.json").read_text()) for m, p in
           (("vbpr_gpu_old", old / f"base-vbpr_s{SEED}_random49"), ("vbpr_cpu", new / f"base-vbpr_s{SEED}_random49"),
            ("vbpr_full_cpu", new / f"base-vbpr_full_s{SEED}_random49"))}
    s = {"control_same_rank_cpu_vs_gpu": float(np.mean(ctrl["rank"] == runs["VBPR"]["rank"])), "training": eff,
         "tied_user_rate": float((full["t"] > 0).mean()),
         "metrics": {n: {k: {m: float(v.mean()) for m, v in r["pu"][k].items()} for k in KINDS} for n, r in runs.items()}}
    (out / "summary.json").write_text(json.dumps(s, indent=1), newline="\n")
    with open(out / "paired_tests.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(t_full[0]), lineterminator="\n"); w.writeheader()
        w.writerows({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in t.items()} for t in t_full + t_tab)
    print({k: v for k, v in s.items() if k != "metrics"})
    for n, m in s["metrics"].items():
        print(f"{n:24}" + " ".join(f"{k} {m['expected'][k]:.4f}" for k in ("Recall@1", "Recall@5", "Recall@10", "Recall@20", "NDCG@10", "NDCG@20")))
    for t in t_full:
        print(f"{t['comparison']:42} {t['metric']:9} {t['diff']:+.4f} [{t['ci_lo']:+.4f},{t['ci_hi']:+.4f}] pb {t['p_bootstrap']:.4f}/{t['p_bootstrap_holm']:.4f} pw {t['p_wilcoxon']:.3g}/{t['p_wilcoxon_holm']:.3g}")


if __name__ == "__main__":
    main()
