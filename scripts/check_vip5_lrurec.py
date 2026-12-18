"""Audit of the VIP5 and LRURec rows of Table 5 (Beauty, random49, seed 42). CPU only, no training.

Reads the H100 outputs (outputs/beauty/*/rankings.jsonl), the candidate file, splits, and the saved LRURec model
(data/processed/beauty/candidates/lrurec_model.pt). Writes results/baseline_audit/audit.json; the write-up is
results/baseline_audit/VIP5_LRURec_audit.md.

Checks
  A  every ranking file has the same users, candidates, target and target_pos as candidates/test_random49.jsonl
  B  split / leakage: test item not in the user's train/val, negatives never interacted with, the LLM prompt
     history and the LRURec input history contain train+val only
  C  metrics recomputed from ranks with one function for all methods; tie-breaking bounds per method
  D  VIP5: NaN / constant / tied scores, dependence on item popularity and on item identity alone
  E  LRURec: reload the saved model on CPU and re-score -> identical ranks; causality test of the LRU stack
     (changing later positions must not change earlier outputs); re-score with only the last 5 history items
     (the LLM prompt length) as an equal-information comparison
  F  paired bootstrap LRURec vs LLM runs (per-user Recall@10 / NDCG@10)
"""
import json, sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from llm_rerank.candidates import HIST_LEN
from llm_rerank.metrics import metrics_from_ranks, per_user_metrics
from llm_rerank.score import rank_of_target
from llm_rerank.stats import paired_bootstrap

D = ROOT / "data/processed/beauty"
RUNS = ["base-random", "base-popularity", "base-vip5", "base-lrurec", "base-vbpr", "base-mmgcn", "base-mgcn",
        "0.6B_text", "0.6B_caption", "0.6B_viu", "1.7B_text", "1.7B_caption", "1.7B_viu",
        "4B_text", "4B_caption", "4B_viu"]
KS = (1, 5, 10, 20)


def load_run(name):
    p = ROOT / f"outputs/beauty/{name}_s42_random49/rankings.jsonl"
    return [json.loads(l) for l in open(p)] if p.exists() else None


def tie_bounds(rows, k=10):
    """Recall@k if every tie with the target were broken in its favour (optimistic) / against it (pessimistic),
    and the expected value under uniformly random tie-breaking."""
    opt, pes, exp_, tied = [], [], [], 0
    for r in rows:
        s = np.asarray(r["scores"], float)
        t = s[r["target_pos"]]
        better, equal = int((s > t).sum()), int((s == t).sum()) - 1
        tied += equal > 0
        opt.append(better < k)
        pes.append(better + equal < k)
        # random tie-break: target's rank uniform in [better, better+equal]
        exp_.append(np.mean([better + j < k for j in range(equal + 1)]))
    return {"optimistic": float(np.mean(opt)), "pessimistic": float(np.mean(pes)),
            "random_tiebreak": float(np.mean(exp_)), "users_with_target_tied": tied / len(rows)}


def main():
    out = {}
    splits = {int(k): v for k, v in json.loads((D / "splits.json").read_text()).items()}
    cand = [json.loads(l) for l in open(D / "candidates/test_random49.jsonl")]
    n_items = len(json.loads((D / "items.json").read_text(encoding="utf-8")))

    # ---- A: alignment ----
    runs = {n: load_run(n) for n in RUNS}
    runs = {n: r for n, r in runs.items() if r is not None}
    keys = ("user_id", "candidates", "target", "target_pos")
    out["A_alignment"] = {n: all(all(a[k] == b[k] for k in keys) for a, b in zip(r, cand)) and len(r) == len(cand)
                          for n, r in runs.items()}

    # ---- B: leakage ----
    b = {"users": len(splits)}
    b["test_in_train_or_val"] = sum(s["test"][0] in set(s["train"]) | set(s["val"]) for s in splits.values())
    b["val_in_train"] = sum(s["val"][0] in set(s["train"]) for s in splits.values())
    b["neg_interacted"] = sum(len(set(c["candidates"]) - {c["target"]} &
                                  (set(splits[c["user_id"]]["train"]) | set(splits[c["user_id"]]["val"]) |
                                   set(splits[c["user_id"]]["test"]))) for c in cand)
    b["target_in_candidates_exactly_once"] = all(c["candidates"].count(c["target"]) == 1 and
                                                 c["candidates"][c["target_pos"]] == c["target"] for c in cand)
    b["llm_history_is_last5_train_val"] = all(
        c["history"] == (splits[c["user_id"]]["train"] + splits[c["user_id"]]["val"])[-HIST_LEN:] for c in cand)
    b["llm_history_contains_test"] = sum(c["target"] in c["history"] for c in cand)
    hl = np.array([len(s["train"]) + len(s["val"]) for s in splits.values()])
    b["history_len_train_val"] = {"mean": float(hl.mean()), "median": float(np.median(hl)),
                                  "share_longer_than_5": float((hl > HIST_LEN).mean())}
    b["target_pos_mean"] = float(np.mean([c["target_pos"] for c in cand]))
    tr = [json.loads(l) for l in open(D / "candidates/train_candidates.jsonl")]
    b["llm_train_examples"] = len(tr)
    b["llm_train_target_or_history_or_candidates_contain_val_or_test"] = sum(
        bool({splits[x["user_id"]]["val"][0], splits[x["user_id"]]["test"][0]} &
             (set(x["history"]) | set(x["candidates"]) | {x["target"]})) for x in tr)
    b["lrurec_train_positions(next-item targets, train only)"] = int(sum(max(0, len(s["train"]) - 1)
                                                                       for s in splits.values()))
    out["B_leakage"] = b

    # ---- C: metrics recomputed + tie bounds ----
    c = {}
    for n, r in runs.items():
        ranks = [rank_of_target(np.asarray(x["scores"], float), x["target_pos"]) for x in r]
        stored = [x["rank"] for x in r]
        m = metrics_from_ranks(ranks)
        mfile = json.loads((ROOT / f"outputs/beauty/{n}_s42_random49/metrics.json").read_text())
        c[n] = {"ranks_match_file": ranks == stored,
                "metrics_match_file": all(abs(m[f"{x}@{k}"] - mfile[f"{x}@{k}"]) < 1e-9
                                          for x in ("Recall", "NDCG") for k in KS),
                "Recall@10": m["Recall@10"], "NDCG@10": m["NDCG@10"], "ties_R@10": tie_bounds(r)}
    out["C_metrics"] = c

    # ---- D: VIP5 ----
    pop = Counter(i for s in splits.values() for i in s["train"])
    V, P = runs["base-vip5"], runs["base-popularity"]
    S = np.array([x["scores"] for x in V], float)
    rho = lambda R: float(np.nanmedian([spearmanr(x["scores"], [pop.get(i, 0) for i in x["candidates"]]).statistic
                                        for x in R]))
    items = np.array([i for x in V for i in x["candidates"]]); sc = S.ravel()
    mean_by_item = {i: sc[items == i].mean() for i in np.unique(items)}
    fit = np.array([mean_by_item[i] for i in items])
    rv, rp = np.array([x["rank"] for x in V]), np.array([x["rank"] for x in P])
    top = lambda x: set(np.array(x["candidates"])[np.argsort(-np.asarray(x["scores"]), kind="stable")[:10]])
    vip5_info = json.loads((ROOT / "outputs/beauty/base-vip5_s42_random49/efficiency.json").read_text())
    out["D_vip5"] = {
        "nan": int(np.isnan(S).sum()), "constant_rows": int((S.std(1) == 0).sum()),
        "mean_distinct_scores_per_user": float(np.mean([len(set(s)) for s in S])),
        "median_spearman_score_vs_train_popularity": {n: rho(runs[n]) for n in
                                                      ("base-vip5", "base-lrurec", "0.6B_text", "4B_text")},
        "share_of_score_variance_explained_by_item_identity": float(1 - ((sc - fit) ** 2).sum() / ((sc - sc.mean()) ** 2).sum()),
        "same_rank_as_popularity": float(np.mean(rv == rp)),
        "rank_corr_with_popularity": float(np.corrcoef(rv, rp)[0, 1]),
        "mean_top10_overlap_with_popularity": float(np.mean([len(top(a) & top(b)) / 10 for a, b in zip(V, P)])),
        "hits@10": {"vip5": int((rv < 10).sum()), "popularity": int((rp < 10).sum()),
                    "both": int(((rv < 10) & (rp < 10)).sum())},
        "recall_at": {k: {"vip5": float((rv < k).mean()), "popularity": float((rp < k).mean())} for k in KS},
        "training": {k: vip5_info.get(k) for k in ("best_epoch", "best_val_recall@10", "train_seconds")},
    }

    # ---- E: LRURec re-score on CPU ----
    from llm_rerank.retrieval.lrurec import LRURecRetriever, splits_fingerprint
    r = LRURecRetriever.load(D / "candidates/lrurec_model.pt", splits_fingerprint(D), device="cpu")
    full = {u: s["train"] + s["val"] for u, s in splits.items()}
    cands = {x["user_id"]: x["candidates"] for x in cand}
    sc_full = r.score_candidates(full, cands)
    ranks_full = [rank_of_target(sc_full[x["user_id"]], x["target_pos"]) for x in cand]
    L = runs["base-lrurec"]
    e = {"best_epoch": r.best_epoch, "best_val_recall@10(full ranking)": r.best_val_recall10,
         "cpu_rescore_same_ranks_as_h100": float(np.mean(np.array(ranks_full) == np.array([x["rank"] for x in L]))),
         "cpu_rescore_metrics": {k: metrics_from_ranks(ranks_full)[k] for k in ("Recall@10", "NDCG@10")}}
    # causality: perturb positions after t, compare outputs at <= t
    torch.manual_seed(0)
    x = torch.randint(1, n_items + 1, (64, r.max_len))
    with torch.no_grad():
        h1 = r.model(x)
        x2 = x.clone(); t = r.max_len // 2; x2[:, t + 1:] = torch.randint(1, n_items + 1, (64, r.max_len - t - 1))
        h2 = r.model(x2)
    e["causality_max_abs_diff_at_or_before_t"] = float((h1[:, :t + 1] - h2[:, :t + 1]).abs().max())
    e["causality_max_abs_diff_after_t"] = float((h1[:, t + 1:] - h2[:, t + 1:]).abs().max())
    # equal-information variant: last 5 items only (what the LLM prompt shows)
    last5 = {u: h[-HIST_LEN:] for u, h in full.items()}
    sc5 = r.score_candidates(last5, cands)
    ranks5 = [rank_of_target(sc5[x["user_id"]], x["target_pos"]) for x in cand]
    e["history_last5_metrics"] = {k: metrics_from_ranks(ranks5)[k] for k in ("Recall@1", "Recall@10", "NDCG@10")}
    e["history_full_metrics"] = {k: metrics_from_ranks(ranks_full)[k] for k in ("Recall@1", "Recall@10", "NDCG@10")}
    info = json.loads((D / "candidates/lrurec_info.json").read_text())
    e["test_recall@50_full_catalogue"] = info["test_recall@50"]
    out["E_lrurec"] = e

    # ---- F: paired bootstrap LRURec vs LLMs ----
    pu = lambda R: per_user_metrics([x["rank"] for x in R])
    f = {}
    for n in ("4B_text", "4B_caption", "4B_viu", "1.7B_text", "0.6B_text"):
        f[n] = {m: paired_bootstrap(pu(L)[m], pu(runs[n])[m]) for m in ("Recall@10", "NDCG@10")}
    out["F_lrurec_minus_llm"] = f

    dst = ROOT / "results/baseline_audit"; dst.mkdir(parents=True, exist_ok=True)
    (dst / "audit.json").write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()
