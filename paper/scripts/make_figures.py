"""Regenerate the figures and the LaTeX table bodies of the revised manuscript.

Every number is read from the result files of the rerun (branch claude/rerun of
Dlevinh755/llm-rerank-image-repr, commit 66dc6b6). Nothing is typed by hand.

Usage:
    python scripts/make_figures.py --results <checkout of llm-rerank-image-repr @ 66dc6b6>/results

Outputs (relative to the paper folder):
    assets/fig_scale_beauty.pdf / .png     NDCG@10 vs. model size, Beauty (Figure a)
    assets/fig_delta_cap_text.pdf / .png   CAP - Text by size and dataset (Figure b)
    generated/numbers.csv                  every metric used in the paper, with its source file
    generated/tables.tex                   table bodies pasted into main.tex
"""
import argparse
import csv
import json
import os
import statistics as st

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
USD_PER_HOUR = 0.54  # RTX 5090 rental price used by scripts/rerun_lib.sh
COL = {"Text": "#257de0", "CAP": "#f47230", "VD": "#00b894"}  # validated categorical slots 1-3
MODE_DIR = {"Text": "text", "CAP": "caption", "VD": "viu"}
MACHINE = {("beauty", "0.6B"): "D", ("beauty", "1.7B"): "C", ("beauty", "4B"): "B"}


def load(results, machine, dataset, run):
    d = os.path.join(results, "rerun", machine, dataset, run)
    m = json.load(open(os.path.join(d, "metrics_ties.json")))
    eff = os.path.join(d, "efficiency.json")
    m["_eff"] = json.load(open(eff)) if os.path.exists(eff) else {}
    ep = os.path.join(d, "epochs.json")
    m["_epochs"] = json.load(open(ep)) if os.path.exists(ep) else {}
    m["_src"] = os.path.relpath(os.path.join(d, "metrics_ties.json"), os.path.dirname(results)).replace("\\", "/")
    return m


def beauty(results, size, mode, seed=42, suffix=""):
    return load(results, MACHINE[("beauty", size)], "beauty",
                f"{size}_{MODE_DIR[mode]}_s{seed}_random49_rerun{suffix}")


def gpu_hours(m):
    """Train time + validation scoring after every epoch + one test scoring."""
    e = m["_epochs"]
    if not e:
        return None
    s = m["_eff"].get("train_seconds", 0.0)
    for ep in e["epochs"]:
        s += ep.get("val_seconds", 0.0) + ep.get("test_seconds", 0.0)
    return s / 3600


def f4(x):
    return f"{x:.4f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    a = ap.parse_args()
    R = a.results
    os.makedirs(os.path.join(HERE, "assets"), exist_ok=True)
    os.makedirs(os.path.join(HERE, "generated"), exist_ok=True)
    rows = []  # numbers.csv

    def rec(label, m):
        rows.append([label, f4(m["NDCG@10"]), f4(m["Recall@10"]), f4(m["MRR"]), f4(m["Recall@5"]),
                     f4(m["NDCG@5"]), f4(m["Recall@1"]), f4(m["Recall@20"]), f4(m["NDCG@20"]),
                     m.get("epoch"), m["_epochs"].get("ceiling") if m["_epochs"] else None, m["_src"]])

    # ---------------- Beauty main grid ----------------
    sizes = ["0.6B", "1.7B", "4B"]
    B = {}
    for s in sizes:
        for mo in ["Text", "CAP", "VD"]:
            B[(s, mo)] = beauty(R, s, mo)
            rec(f"beauty {s} {mo} s42", B[(s, mo)])
    seeds = {mo: [beauty(R, "0.6B", mo, sd) for sd in (42, 43, 44)] for mo in ["Text", "CAP"]}
    for mo in seeds:
        for sd, m in zip((43, 44), seeds[mo][1:]):
            rec(f"beauty 0.6B {mo} s{sd}", m)
    var = {
        "VD full structured (E3)": beauty(R, "0.6B", "VD", suffix="_viu-structured"),
        "VD fields (E4)": beauty(R, "0.6B", "VD", suffix="_viu-fields"),
        "VD cut to caption length (E2)": load(R, "A", "beauty", "0.6B_viu_s42_random49_rerun_viu-len-matched"),
        "VD sentence (E3)": load(R, "A", "beauty", "0.6B_viu_s42_random49_rerun_viu-sentence_v1"),
    }
    for k, m in var.items():
        rec(f"beauty 0.6B {k}", m)
    zs = {(s, mo): load(R, "D", "beauty", f"{s}_{MODE_DIR[mo]}_s42_random49_rerun_zeroshot")
          for s in sizes for mo in ["Text", "CAP"]}
    for k, m in zs.items():
        rec(f"beauty {k[0]} {k[1]} zero-shot", m)
    e5 = {mo: load(R, "C", "beauty", f"1.7B_{MODE_DIR[mo]}_s42_lrurec50_rerun") for mo in ["Text", "CAP", "VD"]}
    for k, m in e5.items():
        rec(f"beauty 1.7B {k} E5 lrurec50", m)
    S = {
        ("0.6B", "Text"): load(R, "A", "sports", "0.6B_text_s42_random49_rerun_cap5"),
        ("0.6B", "CAP"): load(R, "A", "sports", "0.6B_caption_s42_random49_rerun_cap5"),
        ("4B", "CAP"): load(R, "A", "sports", "4B_caption_s42_random49_rerun"),
        ("0.6B ceil3", "Text"): load(R, "C", "sports", "0.6B_text_s42_random49_rerun"),
        ("0.6B ceil3", "CAP"): load(R, "C", "sports", "0.6B_caption_s42_random49_rerun"),
    }
    for k, m in S.items():
        rec(f"sports {k[0]} {k[1]}", m)

    # ---------------- Figure (a): NDCG@10 vs model size ----------------
    fig, ax = plt.subplots(figsize=(5.2, 3.4), dpi=200)
    x = [0, 1, 2]
    for i, mo in enumerate(["Text", "CAP", "VD"]):
        off = (i - 1) * 0.06
        ys = [B[(s, mo)]["NDCG@10"] for s in sizes]
        if mo in seeds:
            v = [m["NDCG@10"] for m in seeds[mo]]
            ys[0] = st.mean(v)
            ax.errorbar([x[0] + off], [ys[0]], yerr=[[ys[0] - min(v)], [max(v) - ys[0]]], fmt="none",
                        ecolor=COL[mo], elinewidth=1.5, capsize=3, zorder=2)
        ax.plot([xx + off for xx in x], ys, "-o", color=COL[mo], lw=2, ms=6, label=mo, zorder=3,
                markeredgecolor="white", markeredgewidth=1)
    ax.set_xticks(x, ["Qwen3-0.6B", "Qwen3-1.7B", "Qwen3-4B"])
    ax.set_ylabel("Test NDCG@10 (Beauty)")
    ax.grid(axis="y", color="#e5e5e5", lw=0.8)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.legend(frameon=False, loc="lower right")
    ax.set_title("0.6B Text/CAP: mean of 3 seeds, bar = min-max; other points: seed 42",
                 fontsize=7, color="#666666")
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(HERE, "assets", f"fig_scale_beauty.{ext}"))
    plt.close(fig)

    # ---------------- Figure (b): CAP - Text ----------------
    seed_d = [c["NDCG@10"] - t["NDCG@10"] for c, t in zip(seeds["CAP"], seeds["Text"])]
    bars = [
        ("Beauty\n0.6B", st.mean(seed_d), seed_d),
        ("Beauty\n1.7B", B[("1.7B", "CAP")]["NDCG@10"] - B[("1.7B", "Text")]["NDCG@10"], None),
        ("Beauty\n4B", B[("4B", "CAP")]["NDCG@10"] - B[("4B", "Text")]["NDCG@10"], None),
        ("Sports\n0.6B", S[("0.6B", "CAP")]["NDCG@10"] - S[("0.6B", "Text")]["NDCG@10"], None),
    ]
    fig, ax = plt.subplots(figsize=(4.8, 3.2), dpi=200)
    for i, (lab, v, pts) in enumerate(bars):
        ax.bar(i, v, width=0.55, color=COL["CAP"], zorder=2)
        if pts:
            ax.scatter([i] * len(pts), pts, s=14, color="#191919", zorder=3,
                       label="Beauty 0.6B: seeds 42/43/44 (bar = mean)")
    ax.axhline(0, color="#666666", lw=0.8)
    ax.set_xticks(range(len(bars)), [f"{b[0]}\n{b[1]:+.4f}" for b in bars], fontsize=8)
    ax.set_ylim(min(b[1] for b in bars) - 0.004, 0.032)
    ax.set_ylabel(r"$\Delta$ NDCG@10 (CAP $-$ Text)")
    ax.grid(axis="y", color="#e5e5e5", lw=0.8)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.legend(frameon=False, fontsize=7, loc="upper right")
    ax.set_title("Other bars: one seed (42); Sports 0.6B with epoch ceiling 5", fontsize=7, color="#666666")
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(HERE, "assets", f"fig_delta_cap_text.{ext}"))
    plt.close(fig)

    # ---------------- Table bodies ----------------
    out = []
    out.append("% --- Beauty main table (R@10, NDCG@10, selected epoch / ceiling) ---")
    for s in sizes:
        for mo in ["Text", "CAP", "VD"]:
            m = B[(s, mo)]
            line = f"Qwen3-{s} & {mo} & {f4(m['Recall@10'])} & {f4(m['NDCG@10'])} & {m['epoch']}/{m['_epochs']['ceiling']}"
            if s == "0.6B" and mo in seeds:
                v = [x["NDCG@10"] for x in seeds[mo]]
                r = [x["Recall@10"] for x in seeds[mo]]
                line += f" & {st.mean(r):.4f} $\\pm$ {st.stdev(r):.4f} & {st.mean(v):.4f} $\\pm$ {st.stdev(v):.4f}"
            else:
                line += " & -- & --"
            out.append(line + r" \\")
    out.append("% --- seeds, 0.6B Beauty (NDCG@10 per seed) ---")
    for mo in seeds:
        out.append(mo + " & " + " & ".join(f4(m["NDCG@10"]) for m in seeds[mo])
                   + f" & {st.mean([m['NDCG@10'] for m in seeds[mo]]):.4f} \\\\")
    out.append("% CAP - Text per seed: " + ", ".join(f"{d:+.4f}" for d in seed_d))
    out.append("% --- VD variants, 0.6B Beauty ---")
    vrows = [("VD structured\\_reduced (main)", B[("0.6B", "VD")])] + list(var.items())
    for k, m in vrows:
        tok = m["_eff"].get("score_prompt_tokens", {}).get("mean")
        out.append(f"{k} & {f4(m['Recall@10'])} & {f4(m['NDCG@10'])} & {tok:,.0f} \\\\")
    out.append("% --- zero-shot vs fine-tuned (seed 42) ---")
    for s in sizes:
        for mo in ["Text", "CAP"]:
            z, f = zs[(s, mo)], B[(s, mo)]
            out.append(f"Qwen3-{s} & {mo} & {f4(z['Recall@10'])} & {f4(z['NDCG@10'])} & "
                       f"{f4(f['Recall@10'])} & {f4(f['NDCG@10'])} \\\\")
    out.append("% --- cost (Beauty, seed 42): GPU hours = train + val after every epoch + one test scoring ---")
    for s in sizes:
        for mo in ["Text", "CAP", "VD"]:
            m = B[(s, mo)]
            e = m["_eff"]
            h = gpu_hours(m)
            ms = e["score_seconds"] / e["score_prompt_tokens"]["n"] * 1000
            # peak VRAM: torch.cuda.max_memory_allocated during training / during scoring (GB)
            out.append(f"Qwen3-{s} & {mo} & {e['score_prompt_tokens']['mean']:,.0f} & {e['train_seconds']/60:.1f} & "
                       f"{h*60:.1f} & {h*USD_PER_HOUR:.2f} & {ms:.0f} & {e['train_peak_vram_gb']:.1f} / "
                       f"{e['score_peak_vram_gb']:.1f} & {f4(m['NDCG@10'])} \\\\")
    out.append("% --- Sports ---")
    for k, m in S.items():
        tok = m["_eff"].get("score_prompt_tokens", {}).get("mean")
        h = gpu_hours(m)
        out.append(f"Qwen3-{k[0]} & {k[1]} & {f4(m['Recall@10'])} & {f4(m['NDCG@10'])} & "
                   f"{m['epoch']}/{m['_epochs']['ceiling']} & {tok:,.0f} & {h*60:.0f} min \\\\")
    out.append("% --- E5 (LRURec top-50, 1.7B) ---")
    for k, m in e5.items():
        out.append(f"1.7B {k} & {f4(m['Recall@10'])} & {f4(m['NDCG@10'])} & {f4(m['Recall@1'])} \\\\")
    out.append("% --- appendix: all metrics ---")
    for r in rows:
        out.append(" & ".join(str(c) for c in r[:9]) + r" \\")
    open(os.path.join(HERE, "generated", "tables.tex"), "w", encoding="utf-8").write("\n".join(out) + "\n")
    with open(os.path.join(HERE, "generated", "numbers.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["run", "NDCG@10", "Recall@10", "MRR", "Recall@5", "NDCG@5", "Recall@1", "Recall@20",
                    "NDCG@20", "selected_epoch", "ceiling", "source"])
        w.writerows(rows)
    print("\n".join(out))


if __name__ == "__main__":
    main()
