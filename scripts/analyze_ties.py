"""Tie-aware re-analysis of every stored run (CPU, reads rankings.jsonl only; no model is run).

LLM scores are bf16 logits, so the target often has exactly the same score as other candidates. The old tables resolve
such ties by candidate order (stable sort). This script reports the exact expectation under uniformly random
tie-breaking (llm_rerank/ties.py), the pessimistic / optimistic bounds, and the paired tests on the expected per-user
values (bootstrap 10000 + Wilcoxon) with a Holm correction inside each table and metric.
Old files are never touched: new tables are outputs/tables/*_ties.tex (copied to results/ties/tables/).
Usage: python scripts/analyze_ties.py [--outputs outputs] [--results results/ties]"""
import argparse, csv, json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from llm_rerank.metrics import per_user_metrics
from llm_rerank.stats import bootstrap_ci
from llm_rerank.ties import KINDS, add_holm, load_tie_run, paired_test

SEED = 42
SIZES, MODES = ["0.6B", "1.7B", "4B"], ["text", "caption", "viu"]
MODE_NAME = {"text": "Text", "caption": "CAP", "viu": "VD"}
PAIRS = (("caption", "text"), ("viu", "text"), ("viu", "caption"))
E1 = [("beauty", "random49"), ("beauty", "lrurec50"), ("sports", "random49")]
# old variant table -> (mode, tags); every variant is compared with the E1 run of the same mode (0.6B, Beauty)
VARIANTS = {"viu_e2": ("viu", ["viu-len-matched"]), "viu_e3": ("viu", ["viu-sentence_v1", "viu-structured"]),
            "viu_e4": ("viu", ["viu-fields"]), "text_r3x1": ("text", ["text-fields"]),
            "caption_r3x1": ("caption", ["caption-fields"])}
BASELINES = {"random": "Random", "popularity": "Popularity", "lrurec": "LRURec", "vbpr": "VBPR", "mmgcn": "MMGCN",
             "mgcn": "MGCN", "vip5": "VIP5-direct"}
COLS = ["Recall@1", "Recall@5", "Recall@10", "Recall@20", "NDCG@5", "NDCG@10", "NDCG@20"]
TEST_METRICS = ["NDCG@10", "Recall@10"]


def ci(x):
    m, lo, hi = bootstrap_ci(x, 1000, seed=SEED)
    return f"{m:.4f} \\scriptsize[{lo:.4f},{hi:.4f}]"


def delta(r):
    return f"{r['diff']:+.4f} \\scriptsize[{r['ci_lo']:+.4f},{r['ci_hi']:+.4f}]"


def pv(p):
    return f"{p:.4f}" if p >= 5e-4 else "$<$0.0005"


def compare(a, b, label, table, with_old=True, metrics=TEST_METRICS) -> list:
    """a - b on the expected values for each tested metric; also the old single tie-break and the two bounds."""
    assert a["users"] == b["users"], label
    out = []
    for m in metrics:
        r = {"table": table, "comparison": label, "metric": m, "n_users": len(a["users"]),
             **paired_test(a["pu"]["expected"][m], b["pu"]["expected"][m], seed=SEED)}
        for k in KINDS[1:]:
            r[f"diff_{k}"] = float((a["pu"][k][m] - b["pu"][k][m]).mean())
        if with_old:
            o = paired_test(a["old"][m], b["old"][m], seed=SEED)
            r.update({"old_" + k: v for k, v in o.items()})
        out.append(r)
    return out


def finish(rows, metrics=TEST_METRICS):
    """Holm inside one table, separately per metric (and the same for the old values, for a like-for-like contrast)."""
    for m in metrics:
        fam = [r for r in rows if r["metric"] == m]
        add_holm(fam)
        if fam and "old_p_bootstrap" in fam[0]:
            old = add_holm([{"p_bootstrap": r["old_p_bootstrap"], "p_wilcoxon": r["old_p_wilcoxon"]} for r in fam])
            for r, o in zip(fam, old):
                r["old_p_bootstrap_holm"], r["old_p_wilcoxon_holm"] = o["p_bootstrap_holm"], o["p_wilcoxon_holm"]
    return rows


def paired_tex(rows, first="Comparison", names=None):
    L = ["\\begin{tabular}{lcccccccc}", "\\toprule",
         f"{first} & $\\Delta$NDCG@10 [95\\% CI] & $p_{{boot}}$ & Holm & $p_{{Wilcoxon}}$ & Holm & $\\Delta$R@10 [95\\% CI] & $p_{{boot}}$ Holm & $p_{{Wilcoxon}}$ Holm \\\\",
         "\\midrule"]
    N, R = ([r for r in rows if r["metric"] == m] for m in TEST_METRICS)
    for n, r in zip(N, R):
        L.append(f"{n['comparison']} & {delta(n)} & {pv(n['p_bootstrap'])} & {pv(n['p_bootstrap_holm'])} & {pv(n['p_wilcoxon'])} & "
                 f"{pv(n['p_wilcoxon_holm'])} & {delta(r)} & {pv(r['p_bootstrap_holm'])} & {pv(r['p_wilcoxon_holm'])} \\\\")
    return "\n".join(L + ["\\bottomrule", "\\end{tabular}"])


NOTE = ("% Ties at the target's score are resolved in expectation over a uniformly random order (exact, llm_rerank/ties.py). "
        "1 seed (42).\n")
NOTE_P = ("% Paired bootstrap over users (10000, resolution 0.0002) and Wilcoxon on expected per-user values; "
          "Holm inside this table, per metric.\n")


def metric_tex(named_runs, head="Run"):
    L = ["\\begin{tabular}{l" + "c" * len(COLS) + "}", "\\toprule", f"{head} & " + " & ".join(COLS) + " \\\\", "\\midrule"]
    L += [f"{n} & " + " & ".join(ci(r["pu"]["expected"][c]) for c in COLS) + " \\\\" for n, r in named_runs]
    return "\n".join(L + ["\\bottomrule", "\\end{tabular}"])


def bounds_tex(named_runs):
    L = ["\\begin{tabular}{lrrcccc}", "\\toprule",
         "Run & tied users (\\%) & tied cands & R@10 expected & R@10 [pess., opt.] & NDCG@10 expected & NDCG@10 [pess., opt.] \\\\", "\\midrule"]
    for n, r in named_runs:
        s = summary(r)
        L.append(f"{n} & {100 * s['tied_user_rate']:.1f} & {s['mean_tied_cands_if_tied']:.2f} & " + " & ".join(
            f"{s['expected'][m]:.4f} & [{s['pessimistic'][m]:.4f}, {s['optimistic'][m]:.4f}]" for m in ("Recall@10", "NDCG@10")) + " \\\\")
    return "\n".join(L + ["\\bottomrule", "\\end{tabular}"])


def summary(r):
    """Tie rate among the users whose target is in the candidate list, and the mean of every metric."""
    here = r["b"] >= 0
    tied = (r["t"] > 0) & here
    cross = {k: float(((r["b"] < k) & (r["b"] + r["t"] >= k) & here).mean()) for k in (1, 5, 10, 20)}
    return {"n_users": len(r["users"]), "target_in_candidates": float(here.mean()), "tied_user_rate": float(tied.sum() / here.sum()),
            "mean_tied_cands_if_tied": float(r["t"][tied].mean()) if tied.any() else 0.0, "max_tied_cands": int(r["t"].max()),
            "tie_crosses_cutoff": cross, "distinct_scores_per_user": float(np.mean([len(set(s)) for s in r["scores"].tolist()])),
            "rank_not_reproduced_from_stored_scores": int(r["n_rounding"]),
            "old": {m: float(v.mean()) for m, v in r["old"].items()},
            **{k: {m: float(v.mean()) for m, v in r["pu"][k].items()} for k in KINDS}}


def load(d: Path):
    r = load_tie_run(d)
    r["old"] = {m: np.asarray(v) for m, v in per_user_metrics(r["rank"].tolist()).items() if not m.startswith("Hit")}
    # the stored rank came from unrounded scores; a mismatch means the 5-decimal rounding created the tie
    here = r["target_pos"] >= 0
    tp = np.maximum(r["target_pos"], 0)[:, None]
    ts = np.take_along_axis(r["scores"], tp, 1)
    stable = r["b"] + ((r["scores"] == ts) & (np.arange(r["scores"].shape[1])[None] < tp)).sum(1)
    r["n_rounding"] = int((stable != r["rank"])[here].sum())
    assert ((r["rank"] >= r["b"]) & (r["rank"] <= r["b"] + r["t"]))[here].all() and (r["rank"][~here] == -1).all(), d
    return r


def length_tables(runs, root, out_dirs):
    """Same tables as analyze_length.py, on the expected per-user values."""
    import analyze_length as AL
    for ds in ("beauty", "sports"):
        sizes = AL.DEFAULT_SIZES[ds]
        R = {}
        for s in sizes:
            for m in MODES:
                r = AL.load_run(root, ds, s, m, SEED, "random49", allow_recompute=False)
                e = runs[(ds, f"{s}_{m}_s{SEED}_random49")]
                assert r["users"] == e["users"]
                R[(s, m)] = {**r, "pu": {k: np.round(e["pu"]["expected"][k], 12) for k in AL.METRICS}}
        res = AL.analyze(R, sizes, SEED)
        fam = [r for r in res["rows"] if r["section"] == "gain"]
        for met in AL.METRICS:
            add_holm([r for r in fam if r["metric"] == met])
        keys = ["section", "size", "group", "mode", "metric", "value", "ci_lo", "ci_hi", "p_bootstrap", "p_wilcoxon",
                "p_bootstrap_holm", "p_wilcoxon_holm", "n_users"]
        sig = [f"{r['size']}/{r['group']}/{r['mode']}/{r['metric']}" for r in fam if r["p_wilcoxon_holm"] < .05]
        for o in out_dirs:
            with open(o / f"length_{ds}_random49_ties.csv", "w", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=keys); w.writeheader()
                w.writerows({k: r.get(k, "") for k in keys} for r in res["rows"])
            (o / f"length_{ds}_random49_ties.tex").write_text(
                to_unix(AL.to_tex(res, sizes, ds, "random49") + NOTE + "% p values are uncorrected; gains with Holm-corrected "
                        f"Wilcoxon p < 0.05 (family: all gains of this table, per metric): {', '.join(sig) or 'none'}\n"), newline="\n")


def to_unix(s):
    return s.replace("\r\n", "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outputs", default="outputs")
    ap.add_argument("--results", default="results/ties")
    a = ap.parse_args()
    root, res = Path(a.outputs), Path(a.results)
    out_dirs = [root / "tables", res / "tables"]
    for o in out_dirs:
        o.mkdir(parents=True, exist_ok=True)

    def save(name, text):
        for o in out_dirs:
            (o / name).write_text(to_unix(text), newline="\n", encoding="utf-8")

    runs = {}
    for ds in ("beauty", "sports"):
        for d in sorted((root / ds).iterdir()):
            if (d / "rankings.jsonl").exists() and not d.name.endswith("_smoke"):
                runs[(ds, d.name)] = load(d)
    S = {f"{ds}/{n}": summary(r) for (ds, n), r in runs.items()}
    tests = []

    for ds, cand in E1:
        named = [(f"Qwen3-{s} {MODE_NAME[m]}", runs[(ds, f"{s}_{m}_s{SEED}_{cand}")]) for s in SIZES for m in MODES
                 if (ds, f"{s}_{m}_s{SEED}_{cand}") in runs]
        save(f"main_{ds}_{cand}_ties.tex", metric_tex(named) + "\n" + NOTE + "% 95% CI: bootstrap over users, 1000 resamples.\n")
        save(f"bounds_{ds}_{cand}_ties.tex", bounds_tex(named) + "\n" + NOTE + "% Pess./opt.: target behind / ahead of every tied "
             "candidate. Tied users: share of users (with the target among the candidates) whose target ties with another candidate.\n")
        by, rows = dict(named), []
        for s in SIZES:
            for x, y in PAIRS:
                X, Y = (by.get(f"Qwen3-{s} {MODE_NAME[m]}") for m in (x, y))
                if X and Y:
                    rows += compare(X, Y, f"Qwen3-{s} {MODE_NAME[x]} vs {MODE_NAME[y]}", f"paired_{ds}_{cand}")
        tests += finish(rows)
        save(f"paired_{ds}_{cand}_ties.tex", paired_tex(rows) + "\n" + NOTE + NOTE_P)

    for t, (mode, tags) in VARIANTS.items():
        ref = runs[("beauty", f"0.6B_{mode}_s{SEED}_random49")]
        named = [("main", ref)] + [(g, runs[("beauty", f"0.6B_{mode}_s{SEED}_random49_{g}")]) for g in tags]
        rows = []
        for g, r in named[1:]:
            rows += compare(r, ref, f"{g} vs main", f"variants_{t}")
        tests += finish(rows)
        save(f"variants_beauty_0.6B_{t}_ties.tex", metric_tex(named, "Variant") + "\n\n" + paired_tex(rows) + "\n" + NOTE + NOTE_P)

    named = [(lab, runs[("beauty", f"base-{b}_s{SEED}_random49")]) for b, lab in BASELINES.items()]
    named += [(f"Qwen3-4B {MODE_NAME[m]}", runs[("beauty", f"4B_{m}_s{SEED}_random49")]) for m in ("text", "caption")]
    ref, rows = named[-1], []
    for n, r in named[:-1]:
        rows += compare(ref[1], r, f"{ref[0]} vs {n}", "baselines_beauty_random49")
    tests += finish(rows)
    save("baselines_beauty_random49_ties.tex", metric_tex(named, "Method") + "\n\n" + paired_tex(rows) + "\n\n" + bounds_tex(named)
         + "\n" + NOTE + NOTE_P + "% Random and VIP5: the few ties come only from the 5-decimal rounding of the stored scores.\n")
    length_tables(runs, root, out_dirs)

    (res / "runs.json").write_text(json.dumps(S, indent=1), newline="\n")
    with open(res / "runs.csv", "w", newline="") as fh:
        cols = [f"{m}@{k}" for m in ("Recall", "NDCG") for k in (1, 5, 10, 20)]
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["run", "tied_user_rate", "mean_tied_cands_if_tied"] + [f"{c}_{k}" for c in cols for k in ("old",) + KINDS])
        for n, s in S.items():
            w.writerow([n, f"{s['tied_user_rate']:.4f}", f"{s['mean_tied_cands_if_tied']:.3f}"] + [f"{s[k][c]:.5f}" for c in cols for k in ("old",) + KINDS])
    with open(res / "paired_tests.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(tests[0]), lineterminator="\n")
        w.writeheader()
        w.writerows({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in r.items()} for r in tests)

    for n, s in S.items():
        print(f"{n:52} tied {100 * s['tied_user_rate']:5.1f}%  R@10 old {s['old']['Recall@10']:.4f} exp {s['expected']['Recall@10']:.4f} "
              f"[{s['pessimistic']['Recall@10']:.4f},{s['optimistic']['Recall@10']:.4f}]  N@10 old {s['old']['NDCG@10']:.4f} "
              f"exp {s['expected']['NDCG@10']:.4f} [{s['pessimistic']['NDCG@10']:.4f},{s['optimistic']['NDCG@10']:.4f}]")
    for r in tests:
        print(f"{r['table'][:26]:26} {r['comparison']:34} {r['metric']:9} old {r['old_diff']:+.4f} pb {r['old_p_bootstrap']:.4f} pw {r['old_p_wilcoxon']:.4f} | "
              f"new {r['diff']:+.4f} [{r['ci_lo']:+.4f},{r['ci_hi']:+.4f}] pb {r['p_bootstrap']:.4f}/{r['p_bootstrap_holm']:.4f} "
              f"pw {r['p_wilcoxon']:.4f}/{r['p_wilcoxon_holm']:.4f} | pess {r['diff_pessimistic']:+.4f} opt {r['diff_optimistic']:+.4f}")


if __name__ == "__main__":
    main()
