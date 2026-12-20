"""Paper-faithful VIP5 (Table 5 variant "VIP5 (paper)"); the old direct-only run (run_vip5.py) is kept unchanged.
Recipe and every deviation: results/vip5_paper/README.md. Run in the VIP5 virtualenv (requirements-vip5.txt).

  python scripts/run_vip5_paper.py --data data/processed/beauty                       # full run (GPU)
  python scripts/run_vip5_paper.py --limit-users 40 --max-steps 3 --epochs 1          # CPU smoke test

Output: outputs/<dataset>/base-vip5paper_s42_random49[_smoke]/ with rankings.jsonl and metrics.json of the prompt
selected on validation (best val Recall@10 over epochs x {A-3 sequential, B-5 direct}), plus metrics of BOTH
prompts in metrics_by_prompt.json (reported for transparency; the selection is fixed before looking at test)."""
import argparse, json, sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from llm_rerank import bench, candidates as C
from llm_rerank.baselines.vip5.paper_data import encode_target_texts, id_permutation, remap_rows, remap_splits
from llm_rerank.baselines.vip5.paper_model import build_vip5_paper
from llm_rerank.baselines.vip5.paper_train import score_rows, train_vip5_paper
from llm_rerank.metrics import metrics_from_ranks
from llm_rerank.score import rank_of_target
from llm_rerank.store import ItemStore, load_splits

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/processed/beauty")
    ap.add_argument("--dataset", default=None)
    ap.add_argument("--backbone", default="t5-small")
    ap.add_argument("--candidates", default="random49")
    ap.add_argument("--seed", type=int, default=42, help="run tag / candidate seed (training seed: --train-seed)")
    ap.add_argument("--train-seed", type=int, default=2022, help="official VIP5 seed")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=36)
    ap.add_argument("--accum", type=int, default=4, help="36 x 4 = 144 = official 36 per GPU x 4 GPUs")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--reduction-factor", type=int, default=8)
    ap.add_argument("--n-vis", type=int, default=2)
    ap.add_argument("--max-len", type=int, default=1024)
    ap.add_argument("--limit-users", type=int, default=None, help="smoke test: seeded user subset")
    ap.add_argument("--max-steps", type=int, default=None, help="smoke test: stop after N optimiser steps")
    ap.add_argument("--out-root", default="outputs")
    ap.add_argument("--patience", type=int, default=None, help="early stopping on val Recall@10 (best of both prompts); default off")
    ap.add_argument("--shuffle-ids", action="store_true",
                    help="replace every item id by a fixed random permutation before it enters any prompt (and the CLIP table)")
    ap.add_argument("--shuffle-seed", type=int, default=42)
    ap.add_argument("--tag", default="", help="suffix of the run directory, e.g. 5090")
    a = ap.parse_args()
    torch.manual_seed(a.train_seed); np.random.seed(a.train_seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = Path(a.data); dataset = a.dataset or data.name
    store, splits = ItemStore.load(data), load_splits(data)
    n_items = len(store.items)
    from transformers import T5TokenizerFast
    tok = T5TokenizerFast.from_pretrained(a.backbone)
    z = np.load(data / "features" / "clip_vitb32.npz")
    assert [str(x) for x in z["asins"]] == [store.asin(i) for i in range(1, n_items + 1)], "CLIP rows != item order"
    vis_table = torch.cat([torch.zeros(1, z["image"].shape[1]), torch.tensor(z["image"])]).to(dev)
    item_labels = encode_target_texts(tok, ["0"] + [str(i) for i in range(1, n_items + 1)])

    rows = C.read_jsonl(data / "candidates" / f"test_{a.candidates}.jsonl")
    val_rows = C.build_val_random49(splits, n_items, a.seed)
    if a.limit_users:
        keep = set(sorted(np.random.default_rng(a.seed).choice(sorted(splits), a.limit_users, replace=False).tolist()))
        rows = [r for r in rows if r["user_id"] in keep]; val_rows = [r for r in val_rows if r["user_id"] in keep]
        splits = {u: s for u, s in splits.items() if u in keep}
    # official histories: everything before the target (val: train items; test: train + val), not the LLM's last 5
    for r in val_rows:
        r["history"] = list(splits[r["user_id"]]["train"])
    for r in rows:
        r["history"] = list(splits[r["user_id"]]["train"]) + list(splits[r["user_id"]]["val"])
        assert r["target"] not in r["history"]

    prompt_rows = rows                                   # rankings.jsonl always keeps the ORIGINAL item ids
    if a.shuffle_ids:
        perm = id_permutation(n_items, a.shuffle_seed)
        splits, val_rows, prompt_rows = remap_splits(splits, perm), remap_rows(val_rows, perm), remap_rows(rows, perm)
        shuffled = torch.empty_like(vis_table)
        shuffled[torch.as_tensor(perm, device=dev)] = vis_table        # row of new id perm[i] = CLIP vector of item i
        vis_table = shuffled
        print(f"item ids shuffled (seed {a.shuffle_seed})")

    model, minfo = build_vip5_paper(a.backbone, vis_table.size(1), a.n_vis, a.reduction_factor, device=dev)
    print("model:", minfo)
    bench.reset_peak()
    info = train_vip5_paper(model, tok, splits, n_items, val_rows, vis_table, item_labels, dev, seed=a.train_seed,
                            R=a.n_vis, max_len=a.max_len, epochs=a.epochs, batch_size=a.batch_size, accum=a.accum,
                            lr=a.lr, max_steps=a.max_steps, patience=a.patience)
    by_prompt, all_scores = {}, {}
    with bench.Timer() as t:
        for task in ("sequential", "direct"):
            sc = score_rows(model, tok, prompt_rows, task, vis_table, item_labels, a.n_vis, a.max_len, dev)
            ranks = [rank_of_target(s, r["target_pos"]) for s, r in zip(sc, rows)]
            by_prompt[task] = metrics_from_ranks(ranks); all_scores[task] = (sc, ranks)
    main_task = info["best_task"] or "direct"
    sc, ranks = all_scores[main_task]
    out = Path(a.out_root) / dataset / f"base-vip5paper_s{a.seed}_{a.candidates}{'_' + a.tag if a.tag else ''}{'_smoke' if (a.limit_users or a.max_steps) else ''}"
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "rankings.jsonl", "w") as f:
        for r, s, k in zip(rows, sc, ranks):
            f.write(json.dumps({"user_id": r["user_id"], "candidates": r["candidates"],
                                "scores": [float(x) for x in s], "target": r["target"],
                                "target_pos": r["target_pos"], "rank": k}) + "\n")
    m = dict(by_prompt[main_task])
    m.update({"method": "vip5-paper", "prompt": {"sequential": "A-3", "direct": "B-5"}[main_task],
              "backbone": a.backbone, "candidates": a.candidates, "seed": a.seed, "dataset": dataset,
              "n_users": len(rows)})
    if a.shuffle_ids:
        m["shuffle_ids_seed"] = a.shuffle_seed
        (out / "id_permutation.json").write_text(json.dumps(perm.tolist()))        # index = original id, value = id in the prompt
    (out / "metrics.json").write_text(json.dumps(m, indent=1))
    (out / "metrics_by_prompt.json").write_text(json.dumps(by_prompt, indent=1))
    eff = {k: v for k, v in info.items() if k != "log"}
    eff.update({"score_seconds_both_prompts": t.elapsed, "peak_vram_gb": bench.peak_vram_gb(), **{
        k: v for k, v in minfo.items() if k.startswith("n_")}})
    (out / "efficiency.json").write_text(json.dumps(eff, indent=1))
    (out / "train_log.json").write_text(json.dumps(info["log"]))
    (out / "env.json").write_text(json.dumps(bench.env_info(ROOT, [a.backbone]), indent=1))
    (out / "args.json").write_text(json.dumps(vars(a), indent=1))
    print(json.dumps({"main_prompt": m["prompt"], **{k: round(v, 4) for k, v in m.items()
                                                     if isinstance(v, float) and "@" in k}}, indent=1))


if __name__ == "__main__":
    main()
