"""Paired tests for the rerun results cited in the revised manuscript (CPU only, reads rankings.jsonl).

Uses the tie-aware code of the experiment repository (llm_rerank/ties.py): expected per-user metrics under random
tie-breaking, paired bootstrap over users (10,000 resamples, seed 42) and Wilcoxon signed-rank, Holm inside each family
and metric. E5 (LLM vs LRURec order) is computed by the repository's own scripts/compare_e5_lrurec.py.

Usage:
    python scripts/stats_rerun.py --repo <checkout @ 66dc6b6> --outputs <dir with outputs/<dataset>/<run>/rankings.jsonl>
Writes generated/stats_rerun.csv and prints a summary.
"""
import argparse
import csv
import os
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
METRICS = ["NDCG@10", "Recall@10"]

FAMILIES = {
    "beauty_modes": [  # every representation comparison on Beauty random49 (11 tests)
        ("0.6B CAP vs Text s42", "beauty/0.6B_caption_s42_random49_rerun", "beauty/0.6B_text_s42_random49_rerun"),
        ("0.6B CAP vs Text s43", "beauty/0.6B_caption_s43_random49_rerun", "beauty/0.6B_text_s43_random49_rerun"),
        ("0.6B CAP vs Text s44", "beauty/0.6B_caption_s44_random49_rerun", "beauty/0.6B_text_s44_random49_rerun"),
        ("0.6B VD vs Text s42", "beauty/0.6B_viu_s42_random49_rerun", "beauty/0.6B_text_s42_random49_rerun"),
        ("0.6B VD vs CAP s42", "beauty/0.6B_viu_s42_random49_rerun", "beauty/0.6B_caption_s42_random49_rerun"),
        ("1.7B CAP vs Text", "beauty/1.7B_caption_s42_random49_rerun", "beauty/1.7B_text_s42_random49_rerun"),
        ("1.7B VD vs Text", "beauty/1.7B_viu_s42_random49_rerun", "beauty/1.7B_text_s42_random49_rerun"),
        ("1.7B VD vs CAP", "beauty/1.7B_viu_s42_random49_rerun", "beauty/1.7B_caption_s42_random49_rerun"),
        ("4B CAP vs Text", "beauty/4B_caption_s42_random49_rerun", "beauty/4B_text_s42_random49_rerun"),
        ("4B VD vs Text", "beauty/4B_viu_s42_random49_rerun", "beauty/4B_text_s42_random49_rerun"),
        ("4B VD vs CAP", "beauty/4B_viu_s42_random49_rerun", "beauty/4B_caption_s42_random49_rerun"),
    ],
    "sports_modes": [
        ("Sports 0.6B CAP vs Text (ceiling 5)", "sports/0.6B_caption_s42_random49_rerun_cap5",
         "sports/0.6B_text_s42_random49_rerun_cap5"),
        ("Sports 0.6B CAP vs Text (ceiling 3)", "sports/0.6B_caption_s42_random49_rerun",
         "sports/0.6B_text_s42_random49_rerun"),
    ],
    "vd_variants": [  # each variant vs the main VD run (0.6B, Beauty, seed 42)
        (f"{n} vs main VD", f"beauty/0.6B_viu_s42_random49_rerun_{t}", "beauty/0.6B_viu_s42_random49_rerun")
        for n, t in [("E3 full structured", "viu-structured"), ("E4 fields", "viu-fields"),
                     ("E3 sentence", "viu-sentence_v1"), ("E2 caption length", "viu-len-matched")]
    ],
    "zeroshot_modes": [
        (f"{s} zero-shot CAP vs Text", f"beauty/{s}_caption_s42_random49_rerun_zeroshot",
         f"beauty/{s}_text_s42_random49_rerun_zeroshot") for s in ("0.6B", "1.7B", "4B")
    ],
    "beauty_baselines": [
        (f"{l} vs {b}", f"beauty/{r}", f"beauty/base-{bb}_s42_random49")
        for l, r in [("4B VD", "4B_viu_s42_random49_rerun"), ("4B Text", "4B_text_s42_random49_rerun"),
                     ("4B CAP", "4B_caption_s42_random49_rerun"), ("0.6B CAP", "0.6B_caption_s42_random49_rerun")]
        for b, bb in [("MGCN", "mgcn"), ("LRURec", "lrurec")]
    ],
    "sports_baselines": [
        (f"{l} vs {b}", f"sports/{r}", f"sports/base-{bb}_s42_random49_5090")
        for l, r in [("4B CAP", "4B_caption_s42_random49_rerun"), ("0.6B CAP", "0.6B_caption_s42_random49_rerun_cap5"),
                     ("0.6B Text", "0.6B_text_s42_random49_rerun_cap5")]
        for b, bb in [("MGCN", "mgcn"), ("LRURec", "lrurec")]
    ],
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--outputs", required=True)
    a = ap.parse_args()
    sys.path.insert(0, os.path.join(a.repo, "src"))
    from llm_rerank.ties import add_holm, load_tie_run, paired_test

    cache = {}

    def run(rel):
        if rel not in cache:
            cache[rel] = load_tie_run(os.path.join(a.outputs, rel))
        return cache[rel]

    rows = []
    for fam, tests in FAMILIES.items():
        for m in METRICS:
            fam_rows = []
            for label, x, y in tests:
                A, B = run(x), run(y)
                assert A["users"] == B["users"], label
                assert all(p["candidates"] == q["candidates"] for p, q in zip(A["rows"], B["rows"])), label
                r = {"family": fam, "comparison": label, "metric": m, "n_users": len(A["users"]),
                     "a": float(A["pu"]["expected"][m].mean()), "b": float(B["pu"]["expected"][m].mean()),
                     **paired_test(A["pu"]["expected"][m], B["pu"]["expected"][m], seed=42)}
                fam_rows.append(r)
            rows += add_holm(fam_rows)
    os.makedirs(os.path.join(HERE, "generated"), exist_ok=True)
    keys = list(rows[0].keys())
    with open(os.path.join(HERE, "generated", "stats_rerun.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(f"{r['family']:16} {r['comparison']:38} {r['metric']:9} a={r['a']:.4f} b={r['b']:.4f} "
              f"d={r['diff']:+.4f} [{r['ci_lo']:+.4f},{r['ci_hi']:+.4f}] pb={r['p_bootstrap']:.4f}/{r['p_bootstrap_holm']:.4f} "
              f"pw={r['p_wilcoxon']:.2g}/{r['p_wilcoxon_holm']:.2g}")


if __name__ == "__main__":
    main()
