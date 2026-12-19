"""Robustness of the tail result (added AFTER seeing the subgroup results, so exploratory and outside the Holm families):
(1) is it driven by items with no train interaction, which LRURec never saw in training? (2) does it hold when every tie is resolved
against the LLM? Output: results/subgroups/tail_check.csv"""
import csv, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from llm_rerank.store import load_splits
from llm_rerank.subgroups import cuts, group_values
from llm_rerank.ties import load_tie_run, paired_test

if __name__ == "__main__":
    base = load_tie_run("outputs/beauty/base-lrurec_s42_random49")
    pop = group_values(load_splits("data/processed/beauty"), base["users"])["popularity"]
    q1, out = cuts(pop)[0], []
    for m in ("text", "caption", "viu"):
        r = load_tie_run(f"outputs/beauty/4B_{m}_s42_random49")
        assert r["users"] == base["users"]
        for part, k in (("0 train interactions", pop == 0), (f"1-{q1}", (pop > 0) & (pop <= q1)), (f"tail 0-{q1}", pop <= q1)):
            for met in ("NDCG@10", "Recall@10"):
                for kind in ("expected", "pessimistic"):
                    a, b = r["pu"][kind][met][k], base["pu"][kind][met][k]
                    out.append({"llm": f"4B {m}", "items": part, "n_users": int(k.sum()), "metric": met, "ties": kind,
                                "llm_value": a.mean(), "lrurec_value": b.mean(), **paired_test(a, b)})
    with open("results/subgroups/tail_check.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0]), lineterminator="\n"); w.writeheader()
        w.writerows({k: (f"{v:.5g}" if isinstance(v, float) else v) for k, v in r.items()} for r in out)
