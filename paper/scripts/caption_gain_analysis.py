"""Where does the 0.6B CAP-over-Text gain come from? (CPU only, reads rerun rankings.jsonl and item metadata.)

Per test user: tie-aware expected NDCG@10 of the Text and CAP runs (llm_rerank/ties.py), and simple features of the
user's target item and history items, computed from the item text (title + start of description, as in the prompt) and
the BLIP-2 caption.

Tokens: lowercase [a-z0-9]+, a crude plural strip (trailing 's' on words longer than 3), minus a small stop list and
caption boilerplate words (background, white, image, ...). "Content tokens" are what is left.

Item features
  text_len      number of word tokens of the item text (length / noise proxy: long Amazon titles are mostly marketing)
  cap_in_text   share of the caption's content tokens that also appear in the item text (1 = caption only repeats)
  cap_new       number of caption content tokens not in the item text (0 = caption adds no new word)
User features
  hist_*        mean of the item feature over the (at most 5) history items shown in the prompt
  match_gain    max Jaccard(target, history item) on caption tokens minus the same on text tokens: how much more the
                caption makes the target look like something in the history than the text does
  match_gain_rel match_gain of the target minus the mean match_gain of the 49 other candidates: does the caption bring
                the right item closer to the history than it brings the distractors (0 = it helps all items alike)
  truncated     the item text was cut at the length limit (ends in "...") -- shown in the bins table, not in the OLS

Each feature is cut into tertiles of users; per bin: n, Text and CAP NDCG@10, CAP-Text with a paired bootstrap 95% CI
(10,000 resamples over users), and the top-minus-bottom tertile difference with a bootstrap CI. Then one OLS of the
per-user CAP-Text difference on the standardized features, with HC3 robust standard errors.
For Beauty, the per-user difference is the mean over seeds 42/43/44 (same users, same candidates).

Usage:
    python scripts/caption_gain_analysis.py --repo <checkout @ 66dc6b6> --outputs <dir with outputs/> --data <dir with data/processed>
Writes generated/caption_gain_{bins,regression,users_<ds>}.csv and assets/fig_caption_gain.{pdf,png}.
"""
import argparse
import json
import os
import re
import sys

import numpy as np
import pandas as pd
from scipy import stats as sst

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
N_BOOT = 10000
STOP = set("""a an the and or of for to in on with by at from as is are be this that it its your you our
new set pack count piece pcs oz ounce fl ml inch x 1 2 3 4 5 6 7 8 9 0""".split())
BOILER = set("background white black image picture photo close up view front shown showing top side".split())
RUNS = {
    "beauty": [("beauty/0.6B_text_s%d_random49_rerun" % s, "beauty/0.6B_caption_s%d_random49_rerun" % s)
               for s in (42, 43, 44)],
    "sports": [("sports/0.6B_text_s42_random49_rerun_cap5", "sports/0.6B_caption_s42_random49_rerun_cap5")],
}
FEATURES = ["text_len", "cap_in_text", "cap_new", "hist_text_len", "hist_cap_new", "match_gain", "match_gain_rel"]
LABEL = {"text_len": "target text length (words)", "cap_in_text": "target: share of caption words already in text",
         "cap_new": "target: new caption words", "hist_text_len": "history: mean text length",
         "hist_cap_new": "history: mean new caption words", "match_gain": "caption-vs-text history match gain",
         "match_gain_rel": "match gain, target minus distractors"}


def toks(s):
    out = []
    for w in re.findall(r"[a-z0-9]+", s.lower()):
        if len(w) > 3 and w.endswith("s") and not w.endswith("ss"):
            w = w[:-1]
        out.append(w)
    return out


def content(s):
    return {w for w in toks(s) if w not in STOP and w not in BOILER and not w.isdigit() and len(w) > 1}


def jacc(a, b):
    return len(a & b) / len(a | b) if a | b else 0.0


def item_table(data_dir, ds):
    items = json.load(open(os.path.join(data_dir, ds, "items.json"), encoding="utf-8"))
    cap = json.load(open(os.path.join(data_dir, ds, "features", "blip2_caption.json"), encoding="utf-8"))
    rows = {}
    for k, v in items.items():
        t, c = v["text"].rstrip(". "), cap[v["asin"]]
        tc, cc = content(t), content(c)
        rows[int(k)] = {"text_len": len(toks(t)), "cap_in_text": len(cc & tc) / len(cc) if cc else np.nan,
                        "cap_new": len(cc - tc), "tset": tc, "cset": cc, "truncated": v["text"].endswith("...")}
    return rows


def match_gain(item, hist):
    return max(jacc(item["cset"], h["cset"]) for h in hist) - max(jacc(item["tset"], h["tset"]) for h in hist)


def boot_mean(d, rng):
    idx = rng.integers(0, len(d), size=(N_BOOT, len(d)))
    return d[idx].mean(axis=1)


def ols_hc3(y, X):
    X = np.column_stack([np.ones(len(y)), X])
    XtXi = np.linalg.inv(X.T @ X)
    b = XtXi @ X.T @ y
    e = y - X @ b
    h = np.einsum("ij,jk,ik->i", X, XtXi, X)
    V = XtXi @ (X.T * (e / (1 - h)) ** 2) @ X @ XtXi
    se = np.sqrt(np.diag(V))
    p = 2 * sst.norm.sf(np.abs(b / se))
    r2 = 1 - (e @ e) / ((y - y.mean()) @ (y - y.mean()))
    return b, se, p, r2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--outputs", required=True)
    ap.add_argument("--data", required=True)
    a = ap.parse_args()
    sys.path.insert(0, os.path.join(a.repo, "src"))
    from llm_rerank.ties import load_tie_run

    bins_rows, reg_rows, per_ds = [], [], {}
    for d in ("assets", "generated"):
        os.makedirs(os.path.join(HERE, d), exist_ok=True)
    for ds, pairs in RUNS.items():
        it = item_table(a.data, ds)
        test = {json.loads(l)["user_id"]: json.loads(l)
                for l in open(os.path.join(a.data, ds, "candidates", "test_random49.jsonl"), encoding="utf-8")}
        diffs, tx, cp, users = [], [], [], None
        for t_run, c_run in pairs:
            T, C = load_tie_run(os.path.join(a.outputs, t_run)), load_tie_run(os.path.join(a.outputs, c_run))
            assert T["users"] == C["users"] and (users is None or users == T["users"])
            users = T["users"]
            tx.append(T["pu"]["expected"]["NDCG@10"]); cp.append(C["pu"]["expected"]["NDCG@10"])
        tx, cp = np.mean(tx, axis=0), np.mean(cp, axis=0)
        recs = []
        for u in users:
            r = test[u]
            tg, hist = it[r["target"]], [it[h] for h in r["history"][-5:]]
            recs.append({"user": u, "text_len": tg["text_len"], "cap_in_text": tg["cap_in_text"], "cap_new": tg["cap_new"],
                         "hist_text_len": np.mean([h["text_len"] for h in hist]),
                         "hist_cap_new": np.mean([h["cap_new"] for h in hist]),
                         "match_gain": match_gain(tg, hist),
                         "match_gain_rel": match_gain(tg, hist) - np.mean([match_gain(it[c], hist)
                                                                         for c in r["candidates"] if c != r["target"]]),
                         "truncated": tg["truncated"]})
        df = pd.DataFrame(recs)
        df["ndcg_text"], df["ndcg_cap"] = tx, cp
        df["diff"] = cp - tx
        per_ds[ds] = df
        df.to_csv(os.path.join(HERE, "generated", f"caption_gain_users_{ds}.csv"), index=False)
        rng = np.random.default_rng(42)
        print(f"\n== {ds}: n={len(df)} users, seeds={len(pairs)}, mean diff {df['diff'].mean():+.4f}; "
              f"target caption adds no new word for {np.mean(df['cap_new'] == 0):.1%} of users")
        for f in FEATURES:
            q = pd.qcut(df[f].rank(method="average"), 3, labels=False, duplicates="drop")
            groups = []
            for b in sorted(q.dropna().unique()):
                sub = df[q == b]
                dm = boot_mean(sub["diff"].to_numpy(), rng)
                groups.append((b, sub, dm))
                bins_rows.append({"dataset": ds, "feature": f, "bin": int(b) + 1, "range": f"{sub[f].min():.3g}-{sub[f].max():.3g}",
                                  "n": len(sub), "ndcg_text": sub["ndcg_text"].mean(), "ndcg_cap": sub["ndcg_cap"].mean(),
                                  "diff": sub["diff"].mean(), "ci_lo": np.quantile(dm, .025), "ci_hi": np.quantile(dm, .975)})
            hi_lo = groups[-1][2] - groups[0][2]
            p = min(1.0, max(2 / N_BOOT, 2 * min((hi_lo <= 0).mean(), (hi_lo >= 0).mean())))
            bins_rows.append({"dataset": ds, "feature": f, "bin": "top-bottom", "range": "", "n": "",
                              "ndcg_text": "", "ndcg_cap": "", "diff": hi_lo.mean(),
                              "ci_lo": np.quantile(hi_lo, .025), "ci_hi": np.quantile(hi_lo, .975), "p_bootstrap": p})
            line = " | ".join(f"T{r['bin']} [{r['range']}] n={r['n']} {r['diff']:+.4f} ({r['ci_lo']:+.4f},{r['ci_hi']:+.4f})"
                              for r in bins_rows[-4:-1])
            print(f"{f:14} {line} | top-bottom {hi_lo.mean():+.4f} p={p:.3f}")
        for v in (False, True):
            sub = df[df["truncated"] == v]
            dm = boot_mean(sub["diff"].to_numpy(), rng)
            bins_rows.append({"dataset": ds, "feature": "truncated", "bin": int(v) + 1, "range": str(v), "n": len(sub),
                              "ndcg_text": sub["ndcg_text"].mean(), "ndcg_cap": sub["ndcg_cap"].mean(), "diff": sub["diff"].mean(),
                              "ci_lo": np.quantile(dm, .025), "ci_hi": np.quantile(dm, .975)})
            r = bins_rows[-1]
            print(f"truncated={v!s:5} n={r['n']} text {r['ndcg_text']:.4f} cap {r['ndcg_cap']:.4f} diff {r['diff']:+.4f} ({r['ci_lo']:+.4f},{r['ci_hi']:+.4f})")
        X = df[FEATURES].fillna(df[FEATURES].mean())
        Xs = ((X - X.mean()) / X.std()).to_numpy()
        b, se, p, r2 = ols_hc3(df["diff"].to_numpy(), Xs)
        for name, bb, s, pp in zip(["intercept"] + FEATURES, b, se, p):
            reg_rows.append({"dataset": ds, "term": name, "coef_per_sd": bb, "se_hc3": s, "p": pp, "r2": r2, "n": len(df)})
            print(f"  OLS {name:14} {bb:+.4f} (se {s:.4f}, p {pp:.3f})")
        print(f"  R2 = {r2:.4f}")
    pd.DataFrame(bins_rows).to_csv(os.path.join(HERE, "generated", "caption_gain_bins.csv"), index=False)
    pd.DataFrame(reg_rows).to_csv(os.path.join(HERE, "generated", "caption_gain_regression.csv"), index=False)
    figure(pd.DataFrame(bins_rows))


def figure(bins):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
    feats = ["text_len", "match_gain_rel"]
    colors = {"beauty": "#257de0", "sports": "#f47230"}
    fig, axes = plt.subplots(1, len(feats), figsize=(5.0, 2.3), sharey=True)
    for ax, f in zip(axes, feats):
        for k, ds in enumerate(("beauty", "sports")):
            s = bins[(bins.dataset == ds) & (bins.feature == f) & (bins.bin != "top-bottom")]
            x = np.arange(len(s)) + (k - 0.5) * 0.18
            y = s["diff"].astype(float).to_numpy()
            ax.errorbar(x, y, yerr=[y - s["ci_lo"].astype(float), s["ci_hi"].astype(float) - y], fmt="o", ms=4,
                        color=colors[ds], capsize=2, lw=1, label=ds.capitalize())
        ax.axhline(0, color="#888888", lw=0.8)
        ax.set_xticks(range(3), ["low", "mid", "high"])
        ax.set_title(LABEL[f], fontsize=8)
        ax.grid(axis="y", color="#e5e5e5", lw=0.6)
    axes[0].set_ylabel("CAP $-$ Text, NDCG@10")
    axes[0].legend(frameon=False, loc="lower left")
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(HERE, "assets", f"fig_caption_gain.{ext}"), dpi=200)


if __name__ == "__main__":
    main()
