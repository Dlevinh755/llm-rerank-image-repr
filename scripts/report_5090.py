"""Tables of the RTX 5090 session (CPU, reads stored rankings only): metrics are expectations under random tie-breaking.
Writes results/r5090/tables.json and prints Markdown. Usage: python scripts/report_5090.py"""
import csv, json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from llm_rerank.ties import add_holm, load_tie_run, paired_test

O, OUT = Path("outputs"), Path("results/r5090")
M = ["NDCG@10", "Recall@10"]
cache, J = {}, {}


def run(p):
    if str(p) not in cache:
        cache[str(p)] = load_tie_run(p)
    return cache[str(p)]


def mean(p):
    return {m: float(run(p)["pu"]["expected"][m].mean()) for m in M + ["Recall@1", "Recall@20"]}


def fam(title, pairs):
    """Paired tests a - b, Holm inside the family for each metric."""
    rows = []
    for m in M:
        fr = []
        for label, a, b in pairs:
            ra, rb = run(a), run(b)
            assert list(ra["users"]) == list(rb["users"]), label
            fr.append({"comparison": label, "metric": m, **paired_test(ra["pu"]["expected"][m], rb["pu"]["expected"][m], seed=42)})
        rows += add_holm(fr)
    J[title] = rows
    print(f"\n### {title}\n\n| Comparison | Metric | Delta [95% CI] | p boot (Holm) | p Wilcoxon (Holm) |\n|---|---|---|---|---|")
    for r in rows:
        print(f"| {r['comparison']} | {r['metric']} | {r['diff']:+.4f} [{r['ci_lo']:+.4f}, {r['ci_hi']:+.4f}] | "
              f"{r['p_bootstrap']:.4f} ({r['p_bootstrap_holm']:.4f}) | {r['p_wilcoxon']:.4f} ({r['p_wilcoxon_holm']:.4f}) |")


def table(title, named):
    J[title] = {n: mean(p) for n, p in named}
    print(f"\n### {title}\n\n| Run | R@1 | R@10 | NDCG@10 | R@20 |\n|---|---|---|---|---|")
    for n, v in J[title].items():
        print(f"| {n} | {v['Recall@1']:.4f} | {v['Recall@10']:.4f} | {v['NDCG@10']:.4f} | {v['Recall@20']:.4f} |")


def ep(size, mode, e, split="test"):
    if size == "4B":
        d = {1: "cont", 2: "cont", 3: "cont_e3", 4: "cont_e4"}[e]
    else:
        d = "cont" if e <= 3 else "cont6"
    return O / f"beauty/{size}_{mode}_s42_random49_5090_{d}/epochs/epoch{e}/{split}_rankings.jsonl"


def loss(size, mode, e):
    with open(ep(size, mode, e).parents[2] / "train_steps.csv") as fh:
        x = [float(r["loss"]) for r in csv.DictReader(fh) if int(r["epoch"]) == e]
    return float(np.mean(x)) if x else None


B = O / "beauty"
modes = {"text": "Text", "caption": "CAP", "viu": "VD"}
table("Beauty 0.6B, 1 epoch, seed 42 (test)", [(f"{n} {g}", B / f"0.6B_{k}_s42_random49{t}") for k, n in modes.items()
                                           for g, t in (("H100", ""), ("5090", "_5090"))])
fam("5090 minus H100 (same recipe)", [(n, B / f"0.6B_{k}_s42_random49_5090", B / f"0.6B_{k}_s42_random49") for k, n in modes.items()])
fam("Modes on the 5090, 1 epoch", [(f"{modes[a]} - {modes[b]}", B / f"0.6B_{a}_s42_random49_5090", B / f"0.6B_{b}_s42_random49_5090")
                                  for a, b in (("caption", "text"), ("viu", "text"), ("viu", "caption"))])
for size, mode, n in (("0.6B", "text", 6), ("0.6B", "caption", 6), ("4B", "text", 4)):
    t = f"Epochs: {size} {modes[mode]}"
    J[t] = [{"epoch": e, "train_loss": loss(size, mode, e), "val": mean(ep(size, mode, e, "val")), "test": mean(ep(size, mode, e))}
            for e in range(1, n + 1)]
    print(f"\n### {t}\n\n| Epoch | Train loss | Val NDCG@10 | Val R@10 | Test NDCG@10 | Test R@10 |\n|---|---|---|---|---|---|")
    for r in J[t]:
        print(f"| {r['epoch']} | {'-' if r['train_loss'] is None else format(r['train_loss'], '.3f')} | {r['val']['NDCG@10']:.4f} | "
              f"{r['val']['Recall@10']:.4f} | {r['test']['NDCG@10']:.4f} | {r['test']['Recall@10']:.4f} |")
fam("CAP - Text, 0.6B, same epoch (test)", [(f"epoch {e}", ep("0.6B", "caption", e), ep("0.6B", "text", e)) for e in range(1, 7)])
fam("4B Text, later minus earlier epoch (test)", [(f"epoch {a} - {b}", ep("4B", "text", a), ep("4B", "text", b)) for a, b in ((2, 1), (3, 2), (4, 3), (4, 2))])
S = O / "sports"
table("Sports (test)", [(m, S / f"base-{m}_s42_random49_5090") for m in ("random", "popularity", "vbpr", "vbpr_full", "mmgcn", "lrurec", "mgcn")] +
      [(f"0.6B {n} (H100, 1 epoch)", S / f"0.6B_{k}_s42_random49") for k, n in modes.items()])
V = B / "base-vip5paper_s42_random49_5090"
table("Beauty baselines and VIP5 (test)", [(m, B / f"base-{m}_s42_random49") for m in ("random", "popularity", "vbpr", "mmgcn", "mgcn", "lrurec", "vip5")] +
      [("vip5paper (5090)", V), ("0.6B Text epoch 5", ep("0.6B", "text", 5)), ("0.6B CAP epoch 5", ep("0.6B", "caption", 5)),
       ("4B Text epoch 1", ep("4B", "text", 1)), ("4B Text epoch 4", ep("4B", "text", 4))])
fam("VIP5 (paper recipe) against LLM runs (test)", [(f"VIP5 - {n}", V, p) for n, p in (("0.6B Text epoch 5", ep("0.6B", "text", 5)),
    ("0.6B CAP epoch 5", ep("0.6B", "caption", 5)), ("4B Text epoch 1", ep("4B", "text", 1)), ("4B Text epoch 4", ep("4B", "text", 4)))])


def id_proximity(ds, ref):
    """R@10 of ranking candidates only by |item id - id of the last history item|: how much the id order alone tells."""
    sp = json.load(open(f"data/processed/{ds}/splits.json"))
    h = []
    for line in open(ref / "rankings.jsonl"):
        r = json.loads(line); d = np.abs(np.array(r["candidates"]) - sp[str(r["user_id"])]["val"][0])
        t = d[r["candidates"].index(sp[str(r["user_id"])]["test"][0])]
        b, k = int((d < t).sum()), int((d == t).sum())
        h.append(np.clip(10 - b, 0, k) / k)
    return float(np.mean(h))


J["id_proximity_R@10"] = {"beauty": id_proximity("beauty", B / "base-random_s42_random49"), "sports": id_proximity("sports", S / "base-random_s42_random49_5090")}
print("\nid proximity R@10:", J["id_proximity_R@10"])
OUT.mkdir(parents=True, exist_ok=True)
(OUT / "tables.json").write_text(json.dumps(J, indent=1))
