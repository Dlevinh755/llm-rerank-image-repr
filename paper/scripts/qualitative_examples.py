"""Two qualitative examples of how captions change the ranking of Qwen3-0.6B on Beauty (seed 42), chosen by a fixed rule.

Rule: among test users whose held-out item has a short (not truncated) text -- the group in which the caption gain
concentrates (Figure 5) -- take the user whose held-out item gains the most ranks with CAP compared with Text, and the
user whose held-out item loses the most. Ranks are expected ranks under random tie-breaking (1 + number of
higher-scored candidates + half the number of tied ones); ties of the rule are broken by the smaller user id.

For each example the table lists the five history items, the held-out item and the top-3 candidates of each run, with
the start of the item text and the BLIP-2 caption.

Usage:
    python paper/scripts/qualitative_examples.py --outputs artifacts/outputs --data artifacts/data/processed
Writes generated/qualitative_examples.tex (table bodies) and generated/qualitative_examples.csv.
"""
import argparse
import csv
import json
import os
import unicodedata

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNS = {"Text": "beauty/0.6B_text_s42_random49_rerun", "CAP": "beauty/0.6B_caption_s42_random49_rerun"}


def load(path):
    with open(path, encoding="utf-8") as fh:
        return {r["user_id"]: r for r in map(json.loads, fh)}


def exp_rank(scores, pos):
    s = scores[pos]
    return 1 + sum(x > s for x in scores) + (sum(x == s for x in scores) - 1) / 2


def order(row):
    return [c for _, c in sorted(zip(row["scores"], row["candidates"]), key=lambda t: -t[0])]


def tex(s, n):
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode()
    s = s if len(s) <= n else s[: s.rfind(" ", 0, n)] + " ..."
    for a, b in [("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"), ("$", r"\$"), ("#", r"\#"), ("_", r"\_"),
                 ("{", r"\{"), ("}", r"\}"), ("~", r"\textasciitilde{}"), ("^", r"\textasciicircum{}")]:
        s = s.replace(a, b)
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outputs", required=True)
    ap.add_argument("--data", required=True)
    a = ap.parse_args()
    d = os.path.join(a.data, "beauty")
    items = {int(k): v for k, v in json.load(open(os.path.join(d, "items.json"), encoding="utf-8")).items()}
    cap = json.load(open(os.path.join(d, "features", "blip2_caption.json"), encoding="utf-8"))
    test = load(os.path.join(d, "candidates", "test_random49.jsonl"))
    runs = {k: load(os.path.join(a.outputs, v, "rankings.jsonl")) for k, v in RUNS.items()}
    rows = []
    for u, rec in test.items():
        if items[rec["target"]]["text"].endswith("..."):
            continue
        rt, rc = runs["Text"][u], runs["CAP"][u]
        assert rt["candidates"] == rc["candidates"] == rec["candidates"]
        rows.append((u, exp_rank(rt["scores"], rt["target_pos"]), exp_rank(rc["scores"], rc["target_pos"])))
    up = min(rows, key=lambda r: (-(r[1] - r[2]), r[0]))
    down = min(rows, key=lambda r: (-(r[2] - r[1]), r[0]))
    os.makedirs(os.path.join(HERE, "generated"), exist_ok=True)
    out, flat = [], []
    for name, (u, r_text, r_cap) in [("gain", up), ("loss", down)]:
        rec = test[u]
        txt = lambda i: items[i]["text"]
        line = lambda role, i: f"{role} & {tex(txt(i), 58)} & {tex(cap[items[i]['asin']], 46)} \\\\"
        out.append(f"% --- example {name}: user {u}, held-out rank Text {r_text:g} -> CAP {r_cap:g} "
                   f"(short-text users: {len(rows)}) ---")
        for k, h in enumerate(rec["history"][-5:], 1):
            out.append(line(f"History {k}", h))
        out.append(r"\hline")
        out.append(line(f"\\textbf{{Held-out}} (Text {r_text:g}, CAP {r_cap:g})", rec["target"]))
        out.append(r"\hline")
        for run in ("Text", "CAP"):
            for k, c in enumerate(order(runs[run][u])[:3], 1):
                mark = "$^{*}$" if c == rec["target"] else ""
                out.append(line(f"{run} top-{k}{mark}", c))
        flat.append({"example": name, "user": u, "rank_text": r_text, "rank_cap": r_cap, "n_short_text_users": len(rows)})
        print(f"{name}: user {u}, rank Text {r_text:g} -> CAP {r_cap:g}")
    open(os.path.join(HERE, "generated", "qualitative_examples.tex"), "w", encoding="utf-8").write("\n".join(out) + "\n")
    with open(os.path.join(HERE, "generated", "qualitative_examples.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(flat[0]))
        w.writeheader()
        w.writerows(flat)


if __name__ == "__main__":
    main()
