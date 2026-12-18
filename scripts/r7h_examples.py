"""R7(h): qualitative examples on Beauty (random49 candidates, seed 42 runs). CPU only, reads rankings.jsonl.

Selection rule (fixed before looking at any example; ranks are 1-based, 50 candidates):
  image-helps : Qwen3-0.6B, Text rank >= 10 while BOTH CAP and VD rank the target in the top 3
  text-helps  : Qwen3-0.6B, Text rank <= 3 while BOTH CAP and VD rank the target at 10 or worse
From each pool, K users are drawn with random.Random(42) (no hand-picking). 0.6B is used because it is the size
where the image modes change the ranking most (Table main_beauty_random49); ranks at 1.7B / 4B are shown too.

Writes results/r7/r7h_pools.json (pool sizes, win/tie/loss counts per size) and results/r7/r7h_examples_data.md
(history, target, top-1 candidate per mode, ranks), from which results/r7/R7h_qualitative_examples.md is written."""
import argparse, ast, gzip, json, random, re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SIZES, MODES = ["0.6B", "1.7B", "4B"], ["text", "caption", "viu"]
NAME = {"text": "Text", "caption": "CAP", "viu": "VD"}


def load_rank(ds, sz, m, cand):
    out = {}
    for line in open(ROOT / f"outputs/{ds}/{sz}_{m}_s42_{cand}/rankings.jsonl"):
        r = json.loads(line)
        top = max(range(len(r["scores"])), key=lambda i: r["scores"][i])
        out[r["user_id"]] = {"rank": r["rank"] + 1, "top1": r["candidates"][top], "target": r["target"]}
    return out


def clean(s):
    return re.sub(r"\s+", " ", s.replace("&amp;", "&").replace("&quot;", '"').replace("&#39;", "'")).strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="beauty")
    ap.add_argument("--cand", default="random49")
    ap.add_argument("--k", type=int, default=3)
    a = ap.parse_args()
    d = ROOT / "data/processed" / a.dataset
    items = {int(k): v for k, v in json.loads((d / "items.json").read_text(encoding="utf-8")).items()}
    cap = json.loads((d / "features/blip2_caption.json").read_text(encoding="utf-8"))
    vd = json.loads((d / "features/viu_structured_reduced.json").read_text(encoding="utf-8"))
    recs = {json.loads(l)["user_id"]: json.loads(l) for l in open(d / f"candidates/test_{a.cand}.jsonl")}
    R = {(s, m): load_rank(a.dataset, s, m, a.cand) for s in SIZES for m in MODES}
    users = sorted(R[("0.6B", "text")])
    for k, v in R.items():
        assert sorted(v) == users and all(v[u]["target"] == recs[u]["target"] for u in users), k

    stats = {}
    for s in SIZES:
        t = R[(s, "text")]
        for m in ("caption", "viu"):
            x = R[(s, m)]
            stats[f"{s}_{NAME[m]}_vs_Text"] = {
                "better": sum(x[u]["rank"] < t[u]["rank"] for u in users),
                "tie": sum(x[u]["rank"] == t[u]["rank"] for u in users),
                "worse": sum(x[u]["rank"] > t[u]["rank"] for u in users),
                "better_by_10+": sum(x[u]["rank"] + 10 <= t[u]["rank"] for u in users),
                "worse_by_10+": sum(x[u]["rank"] >= t[u]["rank"] + 10 for u in users)}
    rk = lambda s, m, u: R[(s, m)][u]["rank"]
    pools = {"image-helps": [u for u in users if rk("0.6B", "text", u) >= 10 and rk("0.6B", "caption", u) <= 3
                             and rk("0.6B", "viu", u) <= 3],
             "text-helps": [u for u in users if rk("0.6B", "text", u) <= 3 and rk("0.6B", "caption", u) >= 10
                            and rk("0.6B", "viu", u) >= 10]}
    picks = {k: sorted(random.Random(42).sample(v, min(a.k, len(v)))) for k, v in pools.items()}
    # does the same disagreement (Text >= 10 vs best image mode <= 3, or the reverse) hold at the larger sizes?
    persists = {s: {"image-helps": sum(rk(s, "text", u) >= 10 and min(rk(s, "caption", u), rk(s, "viu", u)) <= 3
                                       for u in pools["image-helps"]),
                    "text-helps": sum(rk(s, "text", u) <= 3 and min(rk(s, "caption", u), rk(s, "viu", u)) >= 10
                                      for u in pools["text-helps"])} for s in SIZES[1:]}
    (ROOT / "results/r7").mkdir(parents=True, exist_ok=True)
    (ROOT / "results/r7/r7h_pools.json").write_text(json.dumps(
        {"n_users": len(users), "pool_sizes": {k: len(v) for k, v in pools.items()}, "picked": picks,
         "pattern_persists_at_larger_size": persists, "rank_changes_vs_text": stats}, indent=1), encoding="utf-8")

    titles = {}
    want = {i for u in sum(picks.values(), []) for i in recs[u]["history"] + [recs[u]["target"]] +
            [R[(s, m)][u]["top1"] for s in SIZES for m in MODES]}
    want_asin = {items[i]["asin"]: i for i in want}
    with gzip.open(ROOT / f"data/raw/{a.dataset}/{a.dataset}_meta.json.gz", "rt", encoding="utf-8") as f:
        for line in f:
            m = ast.literal_eval(line)
            if m["asin"] in want_asin:
                titles[want_asin[m["asin"]]] = clean(m.get("title", ""))

    def item(i):
        asin = items[i]["asin"]
        return (f"{titles.get(i, '?')} [item {i}, {asin}]\n    - text (as fed): {items[i]['text'][:160]}\n"
                f"    - CAP: {cap.get(asin, '')}\n    - VD: {vd.get(asin, '')}")

    out = []
    for pool, us in picks.items():
        out.append(f"## {pool} (pool size {len(pools[pool])})\n")
        for u in us:
            r = recs[u]
            out.append(f"### user {u}\nranks (1-based, of 50):")
            for s in SIZES:
                out.append(f"  {s}: " + ", ".join(f"{NAME[m]} {rk(s, m, u)}" for m in MODES))
            out.append("history (oldest -> newest, last 5 used in the prompt):")
            out += [f"  - {item(h)}" for h in r["history"][-5:]]
            out.append(f"TARGET: {item(r['target'])}")
            for m in MODES:
                t1 = R[("0.6B", m)][u]["top1"]
                if t1 != r["target"]:
                    out.append(f"0.6B {NAME[m]} top-1: {item(t1)}")
            out.append("")
    (ROOT / "results/r7/r7h_examples_data.md").write_text("\n".join(out), encoding="utf-8")
    print(json.dumps({k: len(v) for k, v in pools.items()}), picks)
    print(json.dumps(stats, indent=0))


if __name__ == "__main__":
    main()
