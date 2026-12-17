"""E1-len (reply to R3.1): does the benefit of image descriptions depend on prompt length, and differently for small
and large models? Descriptive, NOT an intervention on length; 1 seed; ~1,250 users per tertile -> wide CIs.

Users are split ONCE into equal tertiles (short / medium / long) by their prompt length in VIU mode. The Qwen3
tokenizer is shared by the three sizes, so the token count of a user must be identical across sizes (asserted); the
same groups are used for every size and mode, so all comparisons are paired by user.
Reports per size x tertile: Recall@10 / NDCG@10 of Text, CAP, VD (bootstrap 95% CI, 1000 resamples by user);
gains CAP-Text and VD-Text (paired bootstrap 95% CI + Wilcoxon p); interaction = gain(long) - gain(short) per size
with a bootstrap CI that resamples users separately inside each tertile (only when >1 size).
Runs written before prompt_tokens existed get it recomputed on CPU (tokenizer + build_examples, no model) and checked
against efficiency.json score_prompt_tokens (mean, max).
Usage: python scripts/analyze_length.py --dataset beauty --candidates random49        (3 sizes)
       python scripts/analyze_length.py --dataset sports --candidates random49        (0.6B only, no size comparison)
Output: outputs/tables/length_<dataset>_<candidates>.{tex,csv,png}"""
import argparse, csv, json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from llm_rerank.metrics import per_user_metrics
from llm_rerank.stats import bootstrap_ci, paired_bootstrap, wilcoxon_p

MODES = ["text", "caption", "viu"]
MODE_NAME = {"text": "Text", "caption": "CAP", "viu": "VD"}
GROUPS = ["short", "medium", "long"]
METRICS = ["Recall@10", "NDCG@10"]
DEFAULT_SIZES = {"beauty": ["0.6B", "1.7B", "4B"], "sports": ["0.6B"]}


class MissingRun(RuntimeError):
    pass


def recompute_tokens(run_dir: Path, rows):
    """prompt_tokens for an old run: rebuild the scored prompts on CPU and check them against efficiency.json."""
    from transformers import AutoTokenizer
    from llm_rerank import candidates as C
    from llm_rerank.config import load_config
    from llm_rerank.examples import build_examples
    from llm_rerank.prompt import PromptCfg, label_token_ids
    from llm_rerank.store import ItemStore
    cfg = load_config(run_dir / "config.yaml")
    tok = AutoTokenizer.from_pretrained(cfg.model_id)
    store = ItemStore.load(cfg.data_dir, cfg.viu_version)
    byu = {r["user_id"]: r for r in C.read_jsonl(Path(cfg.data_dir) / "candidates" / cfg.candidate_file())}
    recs = [byu[r["user_id"]] for r in rows]
    ex = build_examples(recs, cfg.mode, store, tok, PromptCfg(cfg.item_format, cfg.image_max_chars, cfg.max_history),
                        cfg.train.max_seq_length, label_token_ids(tok))
    toks = [len(e["ids"]) for e in ex]
    ref = json.loads((run_dir / "efficiency.json").read_text()).get("score_prompt_tokens", {})
    if ref and (abs(np.mean(toks) - ref["mean"]) > 0.5 or max(toks) != ref["max"]):
        raise RuntimeError(f"{run_dir}: recomputed tokens (mean {np.mean(toks):.1f}, max {max(toks)}) != "
                           f"efficiency.json ({ref['mean']:.1f}, {ref['max']})")
    return toks


def load_run(root, dataset, size, mode, seed, cand, allow_recompute=True):
    d = Path(root) / dataset / f"{size}_{mode}_s{seed}_{cand}"
    f = d / "rankings.jsonl"
    if not f.exists():
        raise MissingRun(f"missing E1 run {d} (rankings.jsonl); E1-len needs all {mode}/{size} runs")
    rows = sorted((json.loads(l) for l in open(f)), key=lambda r: r["user_id"])
    if all("prompt_tokens" in r for r in rows):
        toks = [r["prompt_tokens"] for r in rows]
    elif allow_recompute:
        print(f"{d.name}: no prompt_tokens in rankings.jsonl -> recomputing on CPU")
        toks = recompute_tokens(d, rows)
    else:
        raise MissingRun(f"{f} has no prompt_tokens")
    pu = per_user_metrics([r["rank"] for r in rows])
    return {"users": [r["user_id"] for r in rows], "tokens": np.asarray(toks), "pu": {m: np.asarray(pu[m]) for m in METRICS}}


def tertiles(tokens: np.ndarray, users) -> np.ndarray:
    """Group index 0/1/2 per user: equal-size thirds by token count (ties broken by user id, deterministic)."""
    order = np.lexsort((np.asarray(users), tokens))
    g = np.empty(len(tokens), dtype=int)
    for k, part in enumerate(np.array_split(order, 3)):
        g[part] = k
    return g


def interaction(a_long, b_long, a_short, b_short, n_boot=10000, seed=0):
    """(mean(a-b) on long) - (mean(a-b) on short); bootstrap resampling users separately in each group."""
    dl, ds = np.asarray(a_long, float) - np.asarray(b_long, float), np.asarray(a_short, float) - np.asarray(b_short, float)
    rng = np.random.default_rng(seed)
    bl = dl[rng.integers(0, len(dl), size=(n_boot, len(dl)))].mean(1)
    bs = ds[rng.integers(0, len(ds), size=(n_boot, len(ds)))].mean(1)
    diff = bl - bs
    p = 2 * min((diff <= 0).mean(), (diff >= 0).mean())
    return {"diff": float(dl.mean() - ds.mean()), "ci_lo": float(np.quantile(diff, .025)),
            "ci_hi": float(np.quantile(diff, .975)), "p_bootstrap": float(min(1.0, p))}


def analyze(runs, sizes, seed=42, n_boot_ci=1000, n_boot_pair=10000):
    """runs[(size, mode)] = load_run(...). -> dict with groups and all result rows."""
    ref = runs[(sizes[0], "viu")]
    users = ref["users"]
    for (s, m), r in runs.items():
        if r["users"] != users:
            raise RuntimeError(f"{s}/{m}: different users from {sizes[0]}/viu; runs must cover the same users")
    for m in MODES:
        for s in sizes[1:]:
            if not np.array_equal(runs[(s, m)]["tokens"], runs[(sizes[0], m)]["tokens"]):
                raise RuntimeError(f"prompt tokens of {m} differ between {sizes[0]} and {s}: tokenizer/prompt not shared")
    g = tertiles(ref["tokens"], users)
    rows = []
    for k, name in enumerate(GROUPS):
        sel = g == k
        for m in MODES:
            rows.append({"section": "tokens", "group": name, "mode": MODE_NAME[m], "n_users": int(sel.sum()),
                         "value": float(runs[(sizes[0], m)]["tokens"][sel].mean())})
    for s in sizes:
        for k, name in enumerate(GROUPS):
            sel = g == k
            for met in METRICS:
                for m in MODES:
                    v, lo, hi = bootstrap_ci(runs[(s, m)]["pu"][met][sel], n_boot_ci, seed=seed)
                    rows.append({"section": "metric", "size": s, "group": name, "mode": MODE_NAME[m], "metric": met,
                                 "value": v, "ci_lo": lo, "ci_hi": hi, "n_users": int(sel.sum())})
                for m in ("caption", "viu"):
                    a, b = runs[(s, m)]["pu"][met][sel], runs[(s, "text")]["pu"][met][sel]
                    pb = paired_bootstrap(a, b, n_boot_pair, seed)
                    rows.append({"section": "gain", "size": s, "group": name, "mode": f"{MODE_NAME[m]}-Text", "metric": met,
                                 "value": pb["diff"], "ci_lo": pb["ci_lo"], "ci_hi": pb["ci_hi"],
                                 "p_bootstrap": pb["p_bootstrap"], "p_wilcoxon": wilcoxon_p(a, b), "n_users": int(sel.sum())})
    if len(sizes) > 1:
        lo_, hi_ = g == 0, g == 2
        for s in sizes:
            for met in METRICS:
                for m in ("caption", "viu"):
                    A, T = runs[(s, m)]["pu"][met], runs[(s, "text")]["pu"][met]
                    it = interaction(A[hi_], T[hi_], A[lo_], T[lo_], n_boot_pair, seed)
                    rows.append({"section": "interaction", "size": s, "mode": f"{MODE_NAME[m]}-Text", "metric": met,
                                 "value": it["diff"], "ci_lo": it["ci_lo"], "ci_hi": it["ci_hi"], "p_bootstrap": it["p_bootstrap"]})
    return {"groups": g, "users": users, "rows": rows}


def to_tex(res, sizes, dataset, cand):
    R = res["rows"]
    f = lambda r: f"{r['value']:+.4f} \\scriptsize[{r['ci_lo']:+.4f},{r['ci_hi']:+.4f}]"
    L = ["% E1-len: descriptive analysis by prompt-length tertile (VIU-mode tokens), NOT an intervention on length.",
         f"% 1 seed; ~{len(res['users']) // 3} users per tertile, so CIs are wide. Dataset {dataset}, candidates {cand}.",
         "\\begin{tabular}{l" + "r" * 3 + "}", "\\toprule", "Tertile & Text & CAP & VD \\\\ \\midrule"]
    for gname in GROUPS:
        t = {r["mode"]: r["value"] for r in R if r["section"] == "tokens" and r["group"] == gname}
        L.append(f"{gname} & {t['Text']:.0f} & {t['CAP']:.0f} & {t['VD']:.0f} \\\\")
    L += ["\\bottomrule", "\\end{tabular}", "% mean prompt tokens per tertile", ""]
    for met in METRICS:
        L += ["\\begin{tabular}{llccc}", "\\toprule", f"Model & Tertile & Text {met} & CAP & VD \\\\ \\midrule"]
        for s in sizes:
            for gname in GROUPS:
                c = {r["mode"]: r for r in R if r["section"] == "metric" and r["size"] == s and r["group"] == gname and r["metric"] == met}
                L.append(f"Qwen3-{s} & {gname} & " + " & ".join(
                    f"{c[m]['value']:.4f} \\scriptsize[{c[m]['ci_lo']:.4f},{c[m]['ci_hi']:.4f}]" for m in ("Text", "CAP", "VD")) + " \\\\")
        L += ["\\bottomrule", "\\end{tabular}", ""]
        L += ["\\begin{tabular}{llcccc}", "\\toprule",
              f"Model & Tertile & $\\Delta${met} CAP$-$Text & $p_W$ & $\\Delta$ VD$-$Text & $p_W$ \\\\ \\midrule"]
        for s in sizes:
            for gname in GROUPS:
                c = {r["mode"]: r for r in R if r["section"] == "gain" and r["size"] == s and r["group"] == gname and r["metric"] == met}
                L.append(f"Qwen3-{s} & {gname} & {f(c['CAP-Text'])} & {c['CAP-Text']['p_wilcoxon']:.3f} & "
                         f"{f(c['VD-Text'])} & {c['VD-Text']['p_wilcoxon']:.3f} \\\\")
        L += ["\\bottomrule", "\\end{tabular}", "% paired bootstrap (10000) by user + Wilcoxon", ""]
        if len(sizes) > 1:
            L += ["\\begin{tabular}{lcc}", "\\toprule", f"Model & long$-$short gain CAP$-$Text ({met}) & VD$-$Text \\\\ \\midrule"]
            for s in sizes:
                c = {r["mode"]: r for r in R if r["section"] == "interaction" and r["size"] == s and r["metric"] == met}
                L.append(f"Qwen3-{s} & {f(c['CAP-Text'])} & {f(c['VD-Text'])} \\\\")
            L += ["\\bottomrule", "\\end{tabular}", "% interaction: bootstrap resampling users separately in each tertile", ""]
    return "\n".join(L) + "\n"


def plot(res, sizes, path, metric="NDCG@10"):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed: no PNG"); return False
    fig, ax = plt.subplots(figsize=(5, 3.4))
    x = np.arange(len(GROUPS))
    for k, s in enumerate(sizes):
        c = [next(r for r in res["rows"] if r["section"] == "gain" and r["size"] == s and r["group"] == g
                  and r["metric"] == metric and r["mode"] == "VD-Text") for g in GROUPS]
        y = np.array([r["value"] for r in c])
        err = np.array([[r["value"] - r["ci_lo"] for r in c], [r["ci_hi"] - r["value"] for r in c]])
        ax.errorbar(x + (k - (len(sizes) - 1) / 2) * 0.06, y, yerr=err, marker="o", capsize=3, label=f"Qwen3-{s}")
    ax.axhline(0, color="grey", lw=0.8)
    ax.set_xticks(x, GROUPS); ax.set_xlabel("prompt-length tertile (VIU-mode tokens)")
    ax.set_ylabel(f"VD - Text {metric}"); ax.legend(frameon=False)
    fig.tight_layout(); fig.savefig(path, dpi=200); plt.close(fig)
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outputs", default="outputs")
    ap.add_argument("--dataset", default="beauty")
    ap.add_argument("--candidates", default="random49")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--sizes", nargs="+", default=None)
    ap.add_argument("--no-recompute", action="store_true")
    a = ap.parse_args()
    sizes = a.sizes or DEFAULT_SIZES.get(a.dataset, ["0.6B"])
    try:
        runs = {(s, m): load_run(a.outputs, a.dataset, s, m, a.seed, a.candidates, not a.no_recompute)
                for s in sizes for m in MODES}
    except MissingRun as e:
        sys.exit(f"ERROR: {e}")
    res = analyze(runs, sizes, a.seed)
    out = Path(a.outputs) / "tables"; out.mkdir(parents=True, exist_ok=True)
    stem = out / f"length_{a.dataset}_{a.candidates}"
    keys = ["section", "size", "group", "mode", "metric", "value", "ci_lo", "ci_hi", "p_bootstrap", "p_wilcoxon", "n_users"]
    with open(f"{stem}.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys); w.writeheader()
        for r in res["rows"]:
            w.writerow({k: r.get(k, "") for k in keys})
    Path(f"{stem}.tex").write_text(to_tex(res, sizes, a.dataset, a.candidates))
    plot(res, sizes, f"{stem}.png")
    for r in res["rows"]:
        if r["section"] == "tokens":
            print(f"tokens  {r['group']:6} {r['mode']:4} mean {r['value']:.0f} (n={r['n_users']})")
    for r in res["rows"]:
        if r["section"] in ("gain", "interaction") and r["metric"] == "NDCG@10":
            print(f"{r['section']:11} {r['size']:4} {r.get('group', '-'):6} {r['mode']:8} {r['value']:+.4f} "
                  f"[{r['ci_lo']:+.4f},{r['ci_hi']:+.4f}]")
    print("written", stem.with_suffix(".tex"), stem.with_suffix(".csv"))


if __name__ == "__main__":
    main()
