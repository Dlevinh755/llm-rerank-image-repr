"""Figure 4: test NDCG@10 of every method of Table 10 (Beauty, Sports), grouped by research direction.

If the manuscript source (main.tex) is next to this folder, the values are read from its Table 10 and saved to
data/table10_baselines.csv; otherwise they are read from that CSV file.
Usage: python scripts/make_baseline_figure.py   ->  assets/fig_baselines.pdf / .png
"""
import csv
import os
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
INK, MUTED, GREY, BLUE = "#191919", "#666666", "#b5b5b5", "#257de0"
GROUPS = [("Non-personalized", ["Random", "Popularity"]),
          ("Multimodal CF / graph", ["VBPR", "MMGCN", "MGCN"]),
          ("Sequential", ["LRURec"]),
          ("Multimodal language model", ["VIP5 (ASIN-ordered ids)", "VIP5 (shuffled ids)"]),
          ("LLM re-rankers (this work)", ["Qwen3-0.6B Text", "Qwen3-0.6B CAP-BLIP2", "Qwen3-4B Text",
                                          "Qwen3-4B CAP-BLIP2", "Qwen3-4B MLLM-VD"])]


CSV = os.path.join(HERE, "data", "table10_baselines.csv")


def table():
    if not os.path.exists(os.path.join(HERE, "main.tex")):
        with open(CSV, encoding="utf-8", newline="") as fh:
            return {r["method"]: [float(r[c]) if r[c] else None for c in ("beauty_ndcg10", "sports_ndcg10")]
                    for r in csv.DictReader(fh)}
    t = open(os.path.join(HERE, "main.tex"), encoding="utf-8").read()
    t = t[t.index(r"\label{tab:main_results}"):]
    t = t[:t.index(r"\end{tabular}")]
    out = {}
    for line in t.splitlines():
        c = [re.sub(r"\\textbf\{([^}]*)\}", r"\1", re.sub(r"~\\cite\{[^}]*\}", "", x)).strip(" \\") for x in line.split("&")]
        if len(c) == 5 and re.fullmatch(r"0\.\d+", c[1]):
            out[c[0]] = [None if v == "--" else v for v in c[1:]]
    os.makedirs(os.path.dirname(CSV), exist_ok=True)
    with open(CSV, "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["method", "beauty_recall10", "beauty_ndcg10", "sports_recall10", "sports_ndcg10"])
        w.writerows([k] + [x or "" for x in v] for k, v in out.items())
    return {k: [float(v[i]) if v[i] else None for i in (1, 3)] for k, v in out.items()}


T = table()
assert sorted(T) == sorted(m for _, ms in GROUPS for m in ms), sorted(T)
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8})
fig, axes = plt.subplots(1, 2, figsize=(7.4, 4.5), dpi=200, sharey=True)
for k, (ax, name) in enumerate(zip(axes, ["Beauty", "Sports and Outdoors"])):
    y, ticks = 0.0, []
    for g, ms in GROUPS:
        ax.text(0, y, g if k == 0 else "", fontsize=7, color=MUTED, style="italic", va="center")
        y += 0.95
        for m in ms:
            v = T[m][k]
            if v is None:
                ax.text(0.006, y, "not run", fontsize=7, color=MUTED, va="center")
            else:
                ax.barh(y, v, height=0.68, color=BLUE if "this work" in g else GREY, zorder=2)
                ax.text(v + 0.006, y, f"{v:.3f}", fontsize=7, color=INK, va="center")
            ticks.append((y, m))
            y += 1
        y += 0.25
    ax.set_yticks([t[0] for t in ticks], [t[1] for t in ticks])
    ax.set_ylim(y - 0.5, -0.7)
    ax.set_xlim(0, 0.62)
    ax.set_title(name, fontsize=9, color=INK)
    ax.set_xlabel("Test NDCG@10")
    ax.grid(axis="x", color="#e5e5e5", lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    for sp in ("top", "right", "bottom"):
        ax.spines[sp].set_visible(False)
    ax.spines["left"].set_color("#cfcfcf")
fig.tight_layout()
os.makedirs(os.path.join(HERE, "assets"), exist_ok=True)
for ext in ("pdf", "png"):
    fig.savefig(os.path.join(HERE, "assets", f"fig_baselines.{ext}"))
print("written assets/fig_baselines.pdf/.png")
