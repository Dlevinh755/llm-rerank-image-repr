"""E5 (lrurec50): does the LLM re-ranker improve on LRURec's own order? CPU only, no LLM is run.

LRURec's order is rebuilt from the saved checkpoint (candidates/lrurec_model.pt, the model that produced
test_lrurec50.jsonl); the script stops if its top-50 differs from the stored candidate set for any user.
A target outside the top-50 is a miss for every method. Ties and tests: llm_rerank/ties.py, as analyze_ties.py.
Post hoc: reciprocal rank fusion (k = 60, not tuned) of LRURec and each LLM; tied LLM scores get their mid-rank.
Usage: python scripts/compare_e5_lrurec.py      -> results/e5_vs_lrurec/ and outputs/tables/e5_vs_lrurec_ties.tex"""
import argparse, csv, json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_ties import NOTE, SEED, ci, compare, delta, finish, pv
from llm_rerank import candidates as C
from llm_rerank.ties import KINDS, load_tie_run, make_run, subset

COLS = ["Recall@1", "Recall@5", "Recall@10", "Recall@20", "NDCG@10", "NDCG@20"]
NAMES = {"text": "Text", "caption": "CAP", "viu": "VD"}
RRF_K = 60


def mid_ranks(scores):
    """1-based rank by descending score; tied candidates share the mean of the ranks they occupy."""
    from scipy.stats import rankdata
    return rankdata(-np.asarray(scores, float), method="average", axis=1)


def rrf(*score_lists, k=RRF_K):
    return np.round(sum(1.0 / (k + mid_ranks(s)) for s in score_lists), 12)      # rounding: float noise must not break ties


def lrurec_scores(data: Path, rows):
    from llm_rerank.retrieval.lrurec import LRURecRetriever, splits_fingerprint
    from llm_rerank.store import load_splits
    r = LRURecRetriever.load(data / "candidates" / "lrurec_model.pt", splits_fingerprint(data), device="cpu")
    hist = {u: s["train"] + s["val"] for u, s in load_splits(data).items()}
    top = r.retrieve_many(hist)
    bad = [x["user_id"] for x in rows if set(top[x["user_id"]]) != set(x["candidates"])]
    if bad:
        sys.exit(f"LRURec top-50 differs from test_lrurec50.jsonl for {len(bad)} users, e.g. {bad[:5]}")
    sc = r.score_candidates(hist, {x["user_id"]: x["candidates"] for x in rows})
    S = np.array([sc[x["user_id"]] for x in rows], float)
    for x, s in zip(rows, S):      # the scores reproduce the retrieval order (only exactly equal scores may swap)
        by = dict(zip(x["candidates"], s))
        assert (np.diff([by[i] for i in top[x["user_id"]]]) <= 0).all(), x["user_id"]
    return S


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/processed/beauty")
    ap.add_argument("--outputs", default="outputs")
    ap.add_argument("--results", default="results/e5_vs_lrurec")
    a = ap.parse_args()
    data, out = Path(a.data), Path(a.results)
    out.mkdir(parents=True, exist_ok=True)
    rows = sorted(C.read_jsonl(data / "candidates" / "test_lrurec50.jsonl"), key=lambda r: r["user_id"])
    users, pos = [r["user_id"] for r in rows], np.array([r["target_pos"] for r in rows])
    S = lrurec_scores(data, rows)
    runs = {"LRURec order": make_run(users, S, pos)}
    for m, n in NAMES.items():
        r = load_tie_run(Path(a.outputs) / data.name / f"1.7B_{m}_s{SEED}_lrurec50")
        assert r["users"] == users and all(x["candidates"] == y["candidates"] and x["target_pos"] == y["target_pos"]
                                           for x, y in zip(r["rows"], rows)), m
        runs[f"Qwen3-1.7B {n}"] = r
    llm = list(runs)[1:]
    for n in llm:
        runs[f"RRF LRURec + {n.split()[-1]}"] = make_run(users, rrf(S, runs[n]["scores"]), pos)
    fused = list(runs)[4:]

    tests, summ = [], {}
    for part, mask in (("all", np.ones(len(users), bool)), ("target_in_top50", pos >= 0)):
        R = {n: subset(r, mask) for n, r in runs.items()}
        tests += finish([t for n in llm for t in compare(R[n], R["LRURec order"], f"{n} vs LRURec", f"{part}: LLM vs LRURec", False, COLS)], COLS)
        tests += finish([t for f, n in zip(fused, llm) for o in ("LRURec order", n)
                         for t in compare(R[f], R[o], f"{f} vs {o}", f"{part}: RRF (post hoc)", False, COLS)], COLS)
        summ[part] = {n: {"n_users": len(r["users"]), "tied_user_rate_target_in_list": float((r["t"][r["b"] >= 0] > 0).mean()),
                          **{k: {c: float(r["pu"][k][c].mean()) for c in COLS} for k in KINDS}} for n, r in R.items()}
        L = ["\\begin{tabular}{l" + "c" * len(COLS) + "}", "\\toprule", "Order & " + " & ".join(COLS) + " \\\\", "\\midrule"]
        for n, r in R.items():
            if n == fused[0]:
                L.append("\\midrule")
            L.append(f"{n} & " + " & ".join(ci(r["pu"]["expected"][c]) for c in COLS) + " \\\\")
        L += ["\\bottomrule", "\\end{tabular}", "", "\\begin{tabular}{lccccc}", "\\toprule",
              "Comparison & $\\Delta$NDCG@10 [95\\% CI] & $p_{boot}$ Holm & $p_{Wilcoxon}$ Holm & $\\Delta$R@10 [95\\% CI] & $p_{Wilcoxon}$ Holm \\\\", "\\midrule"]
        T = [t for t in tests if t["table"].startswith(part + ":")]
        for n in dict.fromkeys(t["comparison"] for t in T):
            N, K = (next(t for t in T if t["comparison"] == n and t["metric"] == m) for m in ("NDCG@10", "Recall@10"))
            if n == f"{fused[0]} vs LRURec order":
                L.append("\\midrule")
            L.append(f"{n} & {delta(N)} & {pv(N['p_bootstrap_holm'])} & {pv(N['p_wilcoxon_holm'])} & {delta(K)} & {pv(K['p_wilcoxon_holm'])} \\\\")
        L += ["\\bottomrule", "\\end{tabular}"]
        head = (f"% {part}: {int(mask.sum())} users. Target outside LRURec's top-50 = miss (ceiling {float((pos >= 0).mean()):.4f} over all users).\n")
        text = head + "\n".join(L) + "\n" + NOTE + "% Holm: 3 LLM-vs-LRURec tests; 6 RRF tests (post hoc, k = 60, not tuned).\n"
        name = "e5_vs_lrurec_ties.tex" if part == "all" else "e5_vs_lrurec_hit_users_ties.tex"
        for d in (Path(a.outputs) / "tables", out / "tables"):
            d.mkdir(parents=True, exist_ok=True)
            (d / name).write_text(text, newline="\n")
    gap = np.diff(np.sort(S, 1), axis=1)
    summ["checks"] = {"users_with_identical_top50_set": len(users), "users_with_two_equal_lrurec_scores": int((gap == 0).any(1).sum()),
                      "ceiling": float((pos >= 0).mean()), "n_target_in_top50": int((pos >= 0).sum())}
    (out / "summary.json").write_text(json.dumps(summ, indent=1), newline="\n")
    with open(out / "paired_tests.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(tests[0]), lineterminator="\n"); w.writeheader()
        w.writerows({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in t.items()} for t in tests)
    print(summ["checks"])
    for part in ("all", "target_in_top50"):
        for n, s in summ[part].items():
            print(f"{part:16} {n:20} tied {s['tied_user_rate_target_in_list']:.3f} " + " ".join(f"{c} {s['expected'][c]:.4f}" for c in COLS))
    for t in tests:
        print(f"{t['table']:38} {t['comparison']:36} {t['metric']:9} {t['diff']:+.4f} [{t['ci_lo']:+.4f},{t['ci_hi']:+.4f}] "
              f"pb {t['p_bootstrap']:.4f}/{t['p_bootstrap_holm']:.4f} pw {t['p_wilcoxon']:.2g}/{t['p_wilcoxon_holm']:.2g} pess {t['diff_pessimistic']:+.4f} opt {t['diff_optimistic']:+.4f}")


if __name__ == "__main__":
    main()
