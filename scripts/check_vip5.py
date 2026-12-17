"""VIP5 smoke checks - run BEFORE run_vip5.py, in the VIP5 virtualenv, on a GPU box:
  1. build_vip5: full pretrained T5 loaded (asserts inside), reports unexpected keys;
  2. prompt lengths on 200 real test rows vs max_len, visual placeholders count, whole-word ids;
  3. one forward/backward: finite loss, gradients reach the ENCODER blocks and the visual projector;
  4. visual alignment: changing candidate k's feature changes the encoder state at candidate k's placeholders;
  5. 40 steps on a fixed batch: loss must drop;  6. score_rows returns finite 50-way scores.
Exit code 1 on any failure (do not 'fix' by loosening checks).
Usage: python scripts/check_vip5.py --data data/processed/beauty"""
import argparse, sys
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from llm_rerank import candidates as C
from llm_rerank.baselines.vip5.data import EXTRA, collate, encode_prompt, encode_targets, prompt_text
from llm_rerank.baselines.vip5.model import build_vip5
from llm_rerank.baselines.vip5.train import score_rows
from llm_rerank.store import ItemStore


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/processed/beauty")
    ap.add_argument("--backbone", default="t5-base")
    ap.add_argument("--max-len", type=int, default=768)
    ap.add_argument("--n-vis", type=int, default=2)
    a = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    from transformers import AutoTokenizer
    import transformers
    print("transformers", transformers.__version__, "torch", torch.__version__)
    tok = AutoTokenizer.from_pretrained(a.backbone)
    store = ItemStore.load(a.data); n_items = len(store.items)
    z = np.load(Path(a.data) / "features" / "clip_vitb32.npz")
    vis_table = torch.cat([torch.zeros(1, z["image"].shape[1]), torch.tensor(z["image"])]).to(dev)
    rows = C.read_jsonl(Path(a.data) / "candidates" / "test_random49.jsonl")[:200]

    model, info = build_vip5(a.backbone, vis_table.size(1), a.n_vis, dev)
    print("[1] loaded. missing(non-new):", info["missing"], "| unexpected:", info["unexpected"][:5], "| params:", info["n_params"])
    print("    sample tokens:", tok.tokenize(prompt_text(1, [5, 6], a.n_vis))[:20])

    encs = [encode_prompt(tok, r["user_id"], r["candidates"], a.n_vis, a.max_len) for r in rows]   # raises if too long/mismatch
    L = [len(e[0]) for e in encs]
    print(f"[2] prompt tokens mean {np.mean(L):.0f} max {max(L)} (limit {a.max_len}); placeholders ok; max whole-word id {max(max(e[1]) for e in encs)}")

    tgt = encode_targets(tok, n_items)
    b = rows[:4]
    cand = torch.tensor([r["candidates"] for r in b])
    ids, www, cat, att, vis = collate(encs[:4], cand, vis_table)
    lab = tgt[torch.tensor([r["target"] for r in b])].to(dev)
    model.train()
    o = model(input_ids=ids, whole_word_ids=www, category_ids=cat, vis_feats=vis, attention_mask=att, labels=lab,
              return_dict=True, task="direct", reduce_loss=False)
    loss = (o.loss.view(lab.size(0), -1) * (lab != -100)).sum() / (lab != -100).sum()
    loss.backward()
    assert torch.isfinite(loss), "non-finite loss"
    g_enc = model.encoder.block[0].layer[0].SelfAttention.q.weight.grad
    g_vis = next(model.encoder.visual_embedding.parameters()).grad
    assert g_enc is not None and g_enc.abs().sum() > 0, "no gradient reaches encoder blocks"
    assert g_vis is not None and g_vis.abs().sum() > 0, "no gradient reaches the visual projector"
    print(f"[3] loss {loss.item():.3f}; encoder + visual gradients present")

    model.eval()
    with torch.no_grad():
        h0 = model.encoder(input_ids=ids, whole_word_ids=www, category_ids=cat, vis_feats=vis, attention_mask=att,
                           return_dict=True, task="direct").last_hidden_state
        vis2 = vis.clone(); k = 7; vis2[0, k] = vis2[0, k] + 5.0
        h1 = model.encoder(input_ids=ids, whole_word_ids=www, category_ids=cat, vis_feats=vis2, attention_mask=att,
                           return_dict=True, task="direct").last_hidden_state
    pos = torch.where(cat[0] == 1)[0]
    mine = pos[k * a.n_vis:(k + 1) * a.n_vis]
    first = pos[:a.n_vis]
    d_mine = (h1[0, mine] - h0[0, mine]).abs().mean().item()
    d_first = (h1[0, first] - h0[0, first]).abs().mean().item()
    print(f"[4] perturb candidate {k}'s feature: change at its own placeholders {d_mine:.4f} vs at candidate 0's {d_first:.4f}")
    assert d_mine > d_first, "visual feature of candidate k is not aligned with its placeholders"

    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    first_loss = None
    for step in range(40):
        o = model(input_ids=ids, whole_word_ids=www, category_ids=cat, vis_feats=vis, attention_mask=att, labels=lab,
                  return_dict=True, task="direct", reduce_loss=False)
        l = (o.loss.view(lab.size(0), -1) * (lab != -100)).sum() / (lab != -100).sum()
        opt.zero_grad(); l.backward(); opt.step()
        first_loss = first_loss or l.item()
    print(f"[5] fixed-batch loss {first_loss:.3f} -> {l.item():.3f}")
    assert l.item() < 0.7 * first_loss, "loss did not drop on a fixed batch"

    sc = score_rows(model, tok, rows[:8], vis_table, tgt, a.n_vis, a.max_len, dev)
    assert all(np.isfinite(s).all() and len(s) == 50 for s in sc)
    print("[6] scoring ok. ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
