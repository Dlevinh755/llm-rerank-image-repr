"""Figure 1 (framework overview), drawn programmatically so it can be regenerated.

Usage: python scripts/make_pipeline_figure.py   ->  assets/pipeline_recommend_v2.pdf / .png
"""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle  # noqa: E402

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
INK, MUTED, PANEL, EDGE = "#191919", "#666666", "#f4f4f4", "#cfcfcf"
BLUE, ORANGE, TEAL = "#257de0", "#f47230", "#00b894"
POS, NEG = "#d9f2d0", "#f9d4d2"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8})

fig = plt.figure(figsize=(12, 5.6), dpi=200)
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, 120)
ax.set_ylim(0, 56)
ax.axis("off")


def panel(x, y, w, h, title, color=PANEL, edge=EDGE, tcolor=INK):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.2", fc=color, ec=edge, lw=0.8))
    ax.text(x + w / 2, y + h - 2.2, title, ha="center", va="center", fontsize=9.5, weight="bold", color=tcolor)


def box(x, y, w, h, fc="white", ec=EDGE, lw=0.8):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.6", fc=fc, ec=ec, lw=lw))


def arrow(p, q, text=None, rad=0.0, dy=1.2):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=11, lw=1.3, color=INK,
                                 connectionstyle=f"arc3,rad={rad}"))
    if text:
        ax.text((p[0] + q[0]) / 2, (p[1] + q[1]) / 2 + dy, text, ha="center", va="bottom", fontsize=7.5, color=MUTED)


def item_card(x, y, label, fc="white"):
    box(x, y, 4.2, 5.2, fc=fc)
    ax.add_patch(Rectangle((x + 0.6, y + 1.9), 3.0, 2.7, fc="#dfe8f3", ec="none"))
    ax.text(x + 2.1, y + 0.9, label, ha="center", va="center", fontsize=7, color=INK)


# ---------------- row 1 ----------------
panel(1, 32, 24, 22, "User history $H_u$")
ax.text(13, 49.2, "chronological interactions", ha="center", fontsize=7.5, color=MUTED)
for i, lab in enumerate(["$v_1$", "$v_2$", "$\\cdots$", "$v_{T_u}$"]):
    item_card(2.6 + i * 5.4, 40.5, lab)
ax.text(13, 37.6, "last 5 items enter the prompt", ha="center", fontsize=7.5, color=MUTED)
ax.text(13, 35.0, "test: history includes the validation item", ha="center", fontsize=7, color=MUTED, style="italic")

panel(31, 32, 42, 22, "Stage 1: candidate construction  $f_{\\mathrm{cand}}: H_u \\to C_u$")
box(33, 39.5, 18.5, 10.5, fc="white", ec=BLUE, lw=1.2)
ax.text(42.25, 47.6, "Main setting", ha="center", fontsize=8, weight="bold", color=BLUE)
ax.text(42.25, 43.2, "held-out item\n+ 49 negatives sampled\nuniformly from unseen items", ha="center", va="center",
        fontsize=7.3, color=INK, linespacing=1.3)
ax.text(42.25, 40.4, "fixed seed, shared by all runs", ha="center", fontsize=6.8, color=MUTED)
box(52.5, 39.5, 18.5, 10.5, fc="white", ec=MUTED, lw=0.9)
ax.add_patch(FancyBboxPatch((52.5, 39.5), 18.5, 10.5, boxstyle="round,pad=0,rounding_size=0.6", fc="none",
                            ec=MUTED, lw=0.9, ls=(0, (3, 2))))
ax.text(61.75, 47.6, "Additional experiment", ha="center", fontsize=8, weight="bold", color=MUTED)
ax.text(61.75, 43.2, "top-50 items of a\ntrained LRURec retriever\n(held-out item may be absent)",
        ha="center", va="center", fontsize=7.3, color=INK, linespacing=1.3)
ax.text(61.75, 40.4, "used only in this experiment", ha="center", fontsize=6.8, color=MUTED)
ax.text(52, 35.0, "candidates are shuffled; $M = 50$", ha="center", fontsize=7.5, color=MUTED)

panel(79, 32, 40, 22, "Candidate set $C_u$  ($M = 50$)")
box(81, 37.5, 9.5, 11.5, fc=POS, ec="#8cc97a")
ax.text(85.75, 47.0, "held-out", ha="center", fontsize=7.5, weight="bold", color=INK)
item_card(83.65, 39.0, "$c_j$", fc="white")
box(92, 37.5, 25, 11.5, fc=NEG, ec="#e59a95")
ax.text(104.5, 47.0, "other candidates (49)", ha="center", fontsize=7.5, weight="bold", color=INK)
for i in range(4):
    item_card(93.3 + i * 5.3, 39.0, ["$c_1$", "$c_2$", "$\\cdots$", "$c_{50}$"][i])
ax.text(99, 35.0, "each candidate gets a one-token label $l_j \\in$ {A..Z, a..x}", ha="center", fontsize=7.5,
        color=MUTED)

arrow((25.2, 42.5), (30.8, 42.5))
arrow((73.2, 42.5), (78.8, 42.5))

# ---------------- row 2 ----------------
panel(1, 2, 26, 26, "Item representation $\\phi(\\cdot)$")
reps = [("Text", "title + metadata", BLUE),
        ("CAP-BLIP2", "text (Image: short BLIP-2 caption)", ORANGE),
        ("MLLM-VD", "text (VIU: reduced Qwen3-VL\ndescription: brand, name, type,\nsize, container, claims)", TEAL)]
ys = [19.5, 13.3, 4.0]
hs = [4.6, 4.6, 7.8]
for (name, desc, col), y, h in zip(reps, ys, hs):
    box(2.5, y, 23, h, fc="white", ec=col, lw=1.2)
    ax.text(3.6, y + h - 1.4, name, ha="left", va="center", fontsize=8, weight="bold", color=col)
    ax.text(3.6, y + h - 2.9, desc, ha="left", va="top", fontsize=6.9, color=INK, linespacing=1.25)

panel(31, 2, 25, 26, "Prompt $P_u$")
prompt = ("You are a recommendation ranking\nassistant.\nChoose exactly ONE item the user is\n"
          "most likely to interact with next.\n\nUser history:\n- {history item 1}\n  ...\n- {history item 5}\n\n"
          "Candidate items:\nA. {ItemRepresentation(1)}\n  ...\nx. {ItemRepresentation(50)}\n\n"
          "Answer with only one letter (A-Z, a-x).")
box(32.3, 3.3, 22.4, 21.8, fc="white")
ax.text(33.2, 24.3, prompt, ha="left", va="top", fontsize=6.0, family="DejaVu Sans Mono", color=INK, linespacing=1.18)

panel(60, 2, 23, 26, "Stage 2: LLM re-ranker")
box(62, 17.5, 19, 6.5, fc="white", ec=INK, lw=1.0)
ax.text(71.5, 21.9, "Qwen3 (0.6B / 1.7B / 4B)", ha="center", fontsize=7.6, weight="bold", color=INK)
ax.text(71.5, 19.3, "+ LoRA, one forward pass", ha="center", fontsize=7.2, color=INK)
ax.text(71.5, 15.2, "logits $z_{l_j}$ of the 50 label tokens\nat the last position", ha="center", va="center",
        fontsize=7.0, color=INK, linespacing=1.3)
bars = [0.9, 0.35, 0.55, 0.2, 0.7, 0.3]
for i, b in enumerate(bars):
    ax.add_patch(Rectangle((63.5 + i * 2.7, 4.5), 1.9, 7.5 * b, fc=ORANGE if i == 0 else "#c9c9c9", ec="none"))
ax.text(71.5, 3.3, "softmax over the 50 labels", ha="center", fontsize=7.0, color=MUTED)

panel(87, 2, 15, 26, "Scores")
ax.text(94.5, 22.4, "$s(u,c_j)=$\n$\\log P_\\theta(l_j \\mid P_u)$", ha="center", va="center", fontsize=8, color=INK,
        linespacing=1.4)
vals = [0.88, 0.80, 0.75, 0.68, 0.58]
for i, v in enumerate(vals):
    y = 16.0 - i * 2.6
    ax.text(88.2, y, f"$c_{{{i + 1}}}$", ha="left", va="center", fontsize=7.5, color=INK)
    ax.add_patch(FancyBboxPatch((91, y - 0.7), 9.5 * v, 1.4, boxstyle="round,pad=0,rounding_size=0.5",
                                fc=ORANGE, ec="none"))
ax.text(94.5, 3.3, "sort in descending order", ha="center", fontsize=7.0, color=MUTED)

panel(106, 2, 13, 26, "Top-$N$ list $R_u$")
for i in range(5):
    ax.text(108, 21.5 - i * 3.3, f"{i + 1}.  $c_{{({i + 1})}}$", ha="left", va="center", fontsize=8, color=INK)
ax.text(112.5, 3.3, "Recall@K, NDCG@K", ha="center", fontsize=7.0, color=MUTED)

arrow((27.2, 15), (30.8, 15))
arrow((56.2, 15), (59.8, 15))
arrow((83.2, 15), (86.8, 15))
arrow((102.2, 15), (105.8, 15))
# candidate set -> representation (row 1 to row 2)
ax.plot([99, 99, 18], [32, 29.6, 29.6], color=INK, lw=1.3, solid_capstyle="butt")
ax.add_patch(FancyArrowPatch((18, 29.65), (18, 28.1), arrowstyle="-|>", mutation_scale=11, lw=1.3, color=INK))
ax.add_patch(FancyArrowPatch((8, 32), (8, 28.1), arrowstyle="-|>", mutation_scale=11, lw=1.3, color=INK))
ax.text(58.5, 29.9, "history items and candidates are rendered as text", ha="center", va="bottom", fontsize=7.3,
        color=MUTED, bbox=dict(fc="white", ec="none", pad=0.6))

os.makedirs(os.path.join(HERE, "assets"), exist_ok=True)
for ext in ("pdf", "png"):
    fig.savefig(os.path.join(HERE, "assets", f"pipeline_recommend_v2.{ext}"))
print("written assets/pipeline_recommend_v2.pdf/.png")
