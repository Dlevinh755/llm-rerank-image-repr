"""Post hoc subgroup analysis, exactly as fixed in results/subgroups/PLAN.md (CPU, reads stored rankings only).
Groups: popularity of the held-out item and history length, both from the train split (llm_rerank/subgroups.py).
Metrics and tests: expected values under random tie-breaking, as scripts/analyze_ties.py.
Usage: python scripts/analyze_subgroups.py   (after compare_e5_lrurec.py / compare_vbpr_full.py inputs exist)
Output: results/subgroups/{groups.json,metrics.csv,tests.csv,tables/*.tex,figures/*.png|pdf}; old files are not touched."""
import argparse, csv, json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_ties import MODE_NAME, MODES, NOTE, SEED, SIZES, delta, pv
from llm_rerank.stats import bootstrap_ci
from llm_rerank.store import load_splits
from llm_rerank.subgroups import GROUPS, assign, cuts, gain_contrast, group_values
from llm_rerank.ties import add_holm, holm, load_tie_run, make_run, paired_test

METRICS = ["NDCG@10", "Recall@10"]
FAMILY_SIZE = {"LLM vs LRURec": 54, "image vs Text": 36, "LLM vs MGCN/VBPR": 108, "E5 LLM vs LRURec": 9, "Sports image vs Text": 12}


def group_tests(a, b, label, family, dataset, masks):
    """a - b inside every group, plus the contrast (group gain minus the gain of the other users)."""
    rows = []
    for (split, k, name), mask in masks.items():
        for m in METRICS:
            x, y = a[m], b[m]
            r = {"family": family, "dataset": dataset, "comparison": label, "split": split, "group": name, "metric": m,
                 "n_users": int(mask.sum()), **paired_test(x[mask], y[mask], seed=SEED)}
            c = gain_contrast(x - y, mask, seed=SEED)
            r.update({f"vs_rest_{q}": v for q, v in c.items()})
            rows.append(r)
    return rows


def correct(rows):
    """Holm per family and metric, for the two paired tests and for the contrast; then the pre-set decision rule."""
    for fam, n in FAMILY_SIZE.items():
        for m in METRICS:
            R = [r for r in rows if r["family"] == fam and r["metric"] == m]
            assert len(R) == n, f"{fam}: {len(R)} tests, plan says {n}"
            add_holm(R)
            for r, q in zip(R, holm([r["vs_rest_p_bootstrap"] for r in R])):
                r["vs_rest_p_holm"] = q
                k = (r["p_bootstrap_holm"] < .05) + (r["p_wilcoxon_holm"] < .05)
                r["verdict"] = ("ns", "inconsistent", "higher" if r["diff"] > 0 else "lower")[k]
    return rows


def metric_rows(runs, dataset, masks):
    out = []
    for (split, k, name), mask in masks.items():
        for n, pu in runs.items():
            for m in METRICS:
                v, lo, hi = bootstrap_ci(pu[m][mask], 1000, seed=SEED)
                out.append({"dataset": dataset, "split": split, "group": name, "method": n, "metric": m,
                            "n_users": int(mask.sum()), "value": v, "ci_lo": lo, "ci_hi": hi})
    return out


def metric_tex(M, ds, split, names):
    G = GROUPS[split]
    n = {r["group"]: r["n_users"] for r in M if r["dataset"] == ds and r["split"] == split}
    by = {(r["method"], r["group"], r["metric"]): r for r in M if r["dataset"] == ds and r["split"] == split}
    L = ["\\begin{tabular}{l" + "c" * 6 + "}", "\\toprule",
         " & \\multicolumn{3}{c}{Recall@10} & \\multicolumn{3}{c}{NDCG@10} \\\\",
         "Method & " + " & ".join(f"{g} ({n[g]})" for _ in METRICS for g in G) + " \\\\", "\\midrule"]
    for x in names:
        c = [by[(x, g, m)] for m in ("Recall@10", "NDCG@10") for g in G]
        L.append(f"{x} & " + " & ".join(f"{r['value']:.4f} \\scriptsize[{r['ci_lo']:.4f},{r['ci_hi']:.4f}]" for r in c) + " \\\\")
    return "\n".join(L + ["\\bottomrule", "\\end{tabular}"])


def tests_tex(T, fams, split):
    L = ["\\begin{tabular}{llccccc}", "\\toprule",
         "Comparison & Group & $\\Delta$NDCG@10 [95\\% CI] & Holm $p_{boot}$ / $p_W$ & $\\Delta$R@10 [95\\% CI] & Holm $p_{boot}$ / $p_W$ "
         "& $\\Delta$NDCG@10 vs other users (Holm $p$) \\\\", "\\midrule"]
    R = [r for r in T if r["family"] in fams and r["split"] == split]
    for n in [r for r in R if r["metric"] == "NDCG@10"]:
        k = next(r for r in R if r["metric"] == "Recall@10" and (r["comparison"], r["group"], r["family"]) == (n["comparison"], n["group"], n["family"]))
        h = lambda r: f"{pv(r['p_bootstrap_holm'])} / {pv(r['p_wilcoxon_holm'])}"
        L.append(f"{n['comparison']} & {n['group']} & {delta(n)} & {h(n)} & {delta(k)} & {h(k)} & "
                 f"{n['vs_rest_diff']:+.4f} ({pv(n['vs_rest_p_holm'])}) \\\\")
    return "\n".join(L + ["\\bottomrule", "\\end{tabular}"])


# three validated colours carry the focus; the two other baselines are grey with their own markers
STYLE = {"LRURec": ("#257de0", "o"), "Qwen3-4B Text": ("#f47230", "s"), "Qwen3-4B CAP": ("#00b894", "D"),
         "MGCN": ("#666666", "^"), "VBPR (full)": ("#9c9c9c", "v")}


def figure(M, split, cut, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    G = GROUPS[split]
    by = {(r["method"], r["group"], r["metric"]): r for r in M if r["dataset"] == "beauty" and r["split"] == split}
    n = [by[("LRURec", g, "NDCG@10")]["n_users"] for g in G]
    rng = [f"≤ {cut[0]}", f"{cut[0] + 1}–{cut[1]}", f"≥ {cut[1] + 1}"]
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.7))
    for ax, m in zip(axes, ("Recall@10", "NDCG@10")):
        for k, (name, (col, mk)) in enumerate(STYLE.items()):
            R = [by[(name, g, m)] for g in G]
            y = np.array([r["value"] for r in R])
            err = np.array([[r["value"] - r["ci_lo"] for r in R], [r["ci_hi"] - r["value"] for r in R]])
            ax.errorbar(np.arange(3) + (k - 2) * 0.13, y, yerr=err, fmt=mk, color=col, ms=4.2, lw=1.4, capsize=2.5, label=name)
        ax.set_xticks(range(3), [f"{g}\n{r}\nn = {c:,}" for g, r, c in zip(G, rng, n)])
        ax.set_title(m, fontsize=10, loc="left"); ax.set_xlim(-.5, 2.5)
        ax.grid(axis="y", color="#e6e6e6", lw=.8); ax.set_axisbelow(True); ax.tick_params(length=0, labelsize=8.5)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
    xl = {"popularity": "train interactions of the held-out item", "history": "train interactions of the user"}[split]
    fig.supxlabel(xl, fontsize=9)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=5, frameon=False, fontsize=8.5)
    fig.tight_layout(rect=(0, 0, 1, .93))
    for ext in ("png", "pdf"):
        fig.savefig(f"{path}.{ext}", dpi=200)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outputs", default="outputs")
    ap.add_argument("--results", default="results/subgroups")
    a = ap.parse_args()
    root, out = Path(a.outputs), Path(a.results)
    for d in ("tables", "figures"):
        (out / d).mkdir(parents=True, exist_ok=True)
    e = lambda r: r["pu"]["expected"]
    llm = [(s, m) for s in SIZES for m in MODES]
    name = lambda s, m: f"Qwen3-{s} {MODE_NAME[m]}"

    def masks_for(ds, users, info):
        val = group_values(load_splits(f"data/processed/{ds}"), users)
        out_ = {}
        for split, x in val.items():
            c = cuts(x)
            g = assign(x, c)
            info[f"{ds}/{split}"] = {"cuts": c, "groups": {n: {"n_users": int((g == k).sum()), "min": int(x[g == k].min()),
                                     "max": int(x[g == k].max()), "median": float(np.median(x[g == k]))} for k, n in enumerate(GROUPS[split])}}
            out_.update({(split, k, n): g == k for k, n in enumerate(GROUPS[split])})
        return out_

    info, M, T = {}, [], []
    # ---- Beauty, random49 ----
    raw = {"LRURec": load_tie_run(root / f"beauty/base-lrurec_s{SEED}_random49"), "MGCN": load_tie_run(root / f"beauty/base-mgcn_s{SEED}_random49"),
           "VBPR (full)": load_tie_run(f"results/vbpr_full/runs_cpu/beauty/base-vbpr_full_s{SEED}_random49"),
           "VBPR (no bias)": load_tie_run(root / f"beauty/base-vbpr_s{SEED}_random49")}
    raw.update({name(s, m): load_tie_run(root / f"beauty/{s}_{m}_s{SEED}_random49") for s, m in llm})
    key = [(x["user_id"], x["candidates"], x["target_pos"]) for x in raw["LRURec"]["rows"]]
    for n, r in raw.items():
        assert [(x["user_id"], x["candidates"], x["target_pos"]) for x in r["rows"]] == key, n
    B, users = {n: e(r) for n, r in raw.items()}, raw["LRURec"]["users"]
    bm = masks_for("beauty", users, info)
    M += metric_rows(B, "beauty", bm)
    for s, m in llm:
        T += group_tests(B[name(s, m)], B["LRURec"], f"{name(s, m)} vs LRURec", "LLM vs LRURec", "beauty", bm)
    for s in SIZES:
        for m in ("caption", "viu"):
            T += group_tests(B[name(s, m)], B[name(s, "text")], f"{name(s, m)} vs Text", "image vs Text", "beauty", bm)
    for b in ("MGCN", "VBPR (full)"):
        for s, m in llm:
            T += group_tests(B[name(s, m)], B[b], f"{name(s, m)} vs {b}", "LLM vs MGCN/VBPR", "beauty", bm)
    # ---- E5: Beauty popularity cuts, only users whose target is in the top-50 ----
    from compare_e5_lrurec import lrurec_scores
    from llm_rerank import candidates as C
    rows = sorted(C.read_jsonl("data/processed/beauty/candidates/test_lrurec50.jsonl"), key=lambda r: r["user_id"])
    assert [r["user_id"] for r in rows] == users
    pos = np.array([r["target_pos"] for r in rows])
    E = {"LRURec order": e(make_run(users, lrurec_scores(Path("data/processed/beauty"), rows), pos))}
    for m in MODES:
        r = load_tie_run(root / f"beauty/1.7B_{m}_s{SEED}_lrurec50")
        assert r["users"] == users and all(x["candidates"] == y["candidates"] for x, y in zip(r["rows"], rows))
        E[name("1.7B", m)] = e(r)
    hit = pos >= 0
    E = {n: {m: v[hit] for m, v in pu.items()} for n, pu in E.items()}
    em = {k: v[hit] for k, v in bm.items() if k[0] == "popularity"}
    info["beauty_e5/popularity"] = {"cuts": info["beauty/popularity"]["cuts"],
                                    "groups": {k[2]: {"n_users": int(v.sum()), "share_of_group_in_top50": float(v.sum() / bm[k].sum())} for k, v in em.items()}}
    M += metric_rows(E, "beauty_e5", em)
    for m in MODES:
        T += group_tests(E[name("1.7B", m)], E["LRURec order"], f"{name('1.7B', m)} vs LRURec order", "E5 LLM vs LRURec", "beauty_e5", em)
    # ---- Sports 0.6B ----
    sr = {name("0.6B", m): load_tie_run(root / f"sports/0.6B_{m}_s{SEED}_random49") for m in MODES}
    su = sr[name("0.6B", "text")]["users"]
    assert all(r["users"] == su for r in sr.values())
    S, sm = {n: e(r) for n, r in sr.items()}, masks_for("sports", su, info)
    M += metric_rows(S, "sports", sm)
    for m in ("caption", "viu"):
        T += group_tests(S[name("0.6B", m)], S[name("0.6B", "text")], f"{name('0.6B', m)} vs Text", "Sports image vs Text", "sports", sm)
    correct(T)

    (out / "groups.json").write_text(json.dumps(info, indent=1), newline="\n")
    for f, R in (("metrics.csv", M), ("tests.csv", T)):
        with open(out / f, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(R[0]), lineterminator="\n"); w.writeheader()
            w.writerows({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in r.items()} for r in R)
    foot = (NOTE + "% Post hoc analysis; groups fixed in advance (results/subgroups/PLAN.md). CI: bootstrap over users in the group (1000 for metrics, 10000 for\n"
            "% differences). Holm inside each family over both splits, per metric: " + ", ".join(f"{k} {v}" for k, v in FAMILY_SIZE.items()) + ".\n")
    for split in GROUPS:
        c = info[f"beauty/{split}"]["cuts"]
        P = [f"% Beauty, random49; cuts {c}", metric_tex(M, "beauty", split, list(B)), "% LLM minus LRURec, Beauty", tests_tex(T, ["LLM vs LRURec"], split),
             "% image text minus Text, Beauty", tests_tex(T, ["image vs Text"], split), "% LLM minus MGCN / VBPR with biases, Beauty", tests_tex(T, ["LLM vs MGCN/VBPR"], split)]
        if split == "popularity":
            P += ["% E5 (lrurec50), Beauty, only users whose target is in the top-50", metric_tex(M, "beauty_e5", split, list(E)), tests_tex(T, ["E5 LLM vs LRURec"], split)]
        P += [f"% Sports, 0.6B, random49; cuts {info[f'sports/{split}']['cuts']}", metric_tex(M, "sports", split, list(S)), tests_tex(T, ["Sports image vs Text"], split)]
        (out / "tables" / f"subgroups_{split}.tex").write_text("\n\n".join(P) + "\n" + foot, newline="\n", encoding="utf-8")
        figure(M, split, c, out / "figures" / f"subgroups_{split}")
    print(json.dumps(info))
    for r in M:
        if r["metric"] == "NDCG@10":
            q = next(x for x in M if x["metric"] == "Recall@10" and all(x[k] == r[k] for k in ("dataset", "split", "group", "method")))
            print(f"{r['dataset']:9} {r['split'][:4]} {r['group']:6} {r['method']:16} R {q['value']:.4f} N {r['value']:.4f}")
    for r in T:
        if r["family"] != "LLM vs MGCN/VBPR" or "4B" in r["comparison"]:
            print(f"{r['family'][:10]:10} {r['comparison'][6:]:26} {r['split'][:4]} {r['group']:6} {r['metric'][:6]:6} {r['diff']:+.4f} [{r['ci_lo']:+.4f},{r['ci_hi']:+.4f}] "
                  f"raw {r['p_bootstrap']:.4f}/{r['p_wilcoxon']:.4f} holm {r['p_bootstrap_holm']:.4f}/{r['p_wilcoxon_holm']:.4f} {r['verdict']:12} rest {r['vs_rest_diff']:+.4f} "
                  f"p {r['vs_rest_p_bootstrap']:.4f}/{r['vs_rest_p_holm']:.4f}")


if __name__ == "__main__":
    main()
