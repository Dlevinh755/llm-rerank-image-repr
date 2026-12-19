"""Train / score the paper-faithful VIP5 (official recipe: AdamW lr 1e-3, weight decay 0.01, eps 1e-6, linear warmup
10% then linear decay, grad-norm clip 5.0, per-process batch 36 x 4 GPUs = 144 -> here batch 36 with 4 accumulation
steps; 10 epochs as in the paper). Loss = token-mean CE of the target text per sample, mean over the batch.

Model selection (our protocol, as for every baseline): after each epoch both scoring prompts (sequential A-3 with
history, direct B-5 with the 50 candidates) are scored on val_random49; the (epoch, prompt) pair with the best
validation Recall@10 is used on test. The official code keeps the lowest validation LOSS and evaluates with beam
search, which cannot rank a fixed list of 50 candidates (see results/vip5_paper/README.md)."""
import math
import time
from typing import Dict, List

import numpy as np
import torch

from .paper_data import encode, encode_target_texts, eval_prompt, make_epoch_samples


def collate(encs, img_lists: List[List[int]], vis_table: torch.Tensor, pad_id: int = 0):
    B, L = len(encs), max(len(e[0]) for e in encs)
    K = max(1, max(len(x) for x in img_lists))
    ids = torch.full((B, L), pad_id, dtype=torch.long)
    www = torch.zeros((B, L), dtype=torch.long)
    cat = torch.zeros((B, L), dtype=torch.long)
    att = torch.zeros((B, L), dtype=torch.long)
    items = torch.zeros((B, K), dtype=torch.long)                 # row 0 of vis_table = zero padding
    for i, ((a, w, c), im) in enumerate(zip(encs, img_lists)):
        n = len(a)
        ids[i, :n], www[i, :n], cat[i, :n], att[i, :n] = torch.tensor(a), torch.tensor(w), torch.tensor(c), 1
        if im:
            items[i, :len(im)] = torch.tensor(im)
    dev = vis_table.device
    return ids.to(dev), www.to(dev), cat.to(dev), att.to(dev), vis_table[items.to(dev)]


def _seq_ce(model, ids, www, cat, att, vis, lab, task):
    o = model(input_ids=ids, whole_word_ids=www, category_ids=cat, vis_feats=vis, attention_mask=att,
              labels=lab, return_dict=True, task=task, reduce_loss=False)
    tl = o.loss.float().view(lab.size(0), -1)
    mask = (lab != -100).float()
    return (tl * mask).sum(1) / mask.sum(1).clamp(min=1)


def pools_for(splits, n_items):
    allit = np.arange(1, n_items + 1)
    return {u: allit[~np.isin(allit, np.fromiter(set(s["train"]) | set(s["val"]) | set(s["test"]), dtype=np.int64))]
            for u, s in splits.items()}


@torch.no_grad()
def score_rows(model, tok, rows: List[dict], task: str, vis_table, item_labels, R, max_len, device, users_per_batch=4):
    """rows: {user_id, history, candidates}. -> list of [n_cand] length-normalised log-likelihoods of the candidate
    id strings given the task prompt (A-3 history prompt or B-5 candidate prompt)."""
    model.eval()
    out = []
    for st in range(0, len(rows), users_per_batch):
        b = rows[st: st + users_per_batch]
        prompts = [eval_prompt(task, r["user_id"], r["history"], r["candidates"], R) for r in b]
        encs = [encode(tok, t, im, R, max_len) for t, im in prompts]
        ids, www, cat, att, vis = collate(encs, [im for _, im in prompts], vis_table)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            h = model.encoder(input_ids=ids, whole_word_ids=www, category_ids=cat, vis_feats=vis,
                              attention_mask=att, return_dict=True, task=task).last_hidden_state
            n = len(b[0]["candidates"])
            cand = torch.tensor([r["candidates"] for r in b])
            lab = item_labels[cand.view(-1)].to(device)
            o = model(encoder_outputs=(h.repeat_interleave(n, 0),), attention_mask=att.repeat_interleave(n, 0),
                      labels=lab, return_dict=True, task=task, reduce_loss=False)
        tl = o.loss.float().view(lab.size(0), -1)
        mask = (lab != -100).float()
        s = (-(tl * mask).sum(1) / mask.sum(1).clamp(min=1)).view(len(b), n).cpu().numpy()
        out += [s[i] for i in range(len(b))]
    return out


def recall10(scores, rows):
    return float(np.mean([np.where(np.argsort(-s, kind="stable") == r["target_pos"])[0][0] < 10
                          for s, r in zip(scores, rows)]))


def train_vip5_paper(model, tok, splits, n_items, val_rows, vis_table, item_labels, device, seed=2022, R=2,
                     max_len=1024, epochs=10, batch_size=36, accum=4, lr=1e-3, weight_decay=0.01, warmup_ratio=0.1,
                     clip=5.0, max_steps=None, eval_tasks=("sequential", "direct"), log=print, patience=None):
    """max_steps: stop after this many optimiser steps (CPU smoke test). Returns info incl. best state.
    patience (default off): stop when the best validation Recall@10 over both prompts has not improved for this many
    consecutive epochs. The learning-rate schedule is still laid out over all `epochs`."""
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay, eps=1e-6)
    pools = pools_for(splits, n_items)
    n_per_epoch = len(make_epoch_samples({u: splits[u] for u in list(splits)[:1]}, pools, seed, 0, R)) * len(splits)
    total = max(1, math.ceil(n_per_epoch / (batch_size * accum)) * epochs)
    warm = int(warmup_ratio * total)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / max(1, warm) if s < warm else max(0.0, (total - s) / max(1, total - warm)))
    rng = np.random.default_rng(seed)
    hist, best, best_state, steps, t0 = [], (-1.0, None, None), None, 0, time.perf_counter()
    for ep in range(epochs):
        model.train()
        samples = make_epoch_samples(splits, pools, seed, ep, R)
        perm = rng.permutation(len(samples))
        tot, nb, micro = 0.0, 0, 0
        opt.zero_grad(set_to_none=True)
        for st in range(0, len(perm), batch_size):
            batch = [samples[i] for i in perm[st: st + batch_size]]
            loss = 0.0
            for task in ("sequential", "direct"):              # one forward per task (adapter key = task)
                sub = [x for x in batch if x[3] == task]
                if not sub:
                    continue
                encs = [encode(tok, t, im, R, max_len) for t, im, _, _ in sub]
                ids, www, cat, att, vis = collate(encs, [im for _, im, _, _ in sub], vis_table)
                lab = encode_target_texts(tok, [y for _, _, y, _ in sub]).to(device)
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    ce = _seq_ce(model, ids, www, cat, att, vis, lab, task)
                loss = loss + ce.sum() / len(batch)
            (loss / accum).backward()
            tot += float(loss); nb += 1; micro += 1
            if micro % accum == 0:
                torch.nn.utils.clip_grad_norm_(params, clip)
                opt.step(); sched.step(); opt.zero_grad(set_to_none=True); steps += 1
                if steps % 100 == 0:
                    log(f"epoch {ep + 1} step {steps}/{total} loss {tot / nb:.4f} lr {sched.get_last_lr()[0]:.2e}")
                if max_steps is not None and steps >= max_steps:
                    break
        rec = {"epoch": ep + 1, "loss": tot / max(nb, 1), "steps": steps}
        for task in eval_tasks:
            if val_rows:
                rec[f"val_recall@10_{task}"] = recall10(
                    score_rows(model, tok, val_rows, task, vis_table, item_labels, R, max_len, device), val_rows)
                if rec[f"val_recall@10_{task}"] > best[0]:
                    best = (rec[f"val_recall@10_{task}"], ep + 1, task)
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        hist.append(rec); log(str(rec))
        if max_steps is not None and steps >= max_steps:
            break
        if patience is not None and best[1] is not None and ep + 1 - best[1] >= patience:
            log(f"EARLY STOP after epoch {ep + 1}: no val Recall@10 improvement for {patience} epochs (best epoch {best[1]})")
            break
    if best_state is not None:
        model.load_state_dict(best_state)
    stop = {} if patience is None else {"patience": patience, "max_epochs": epochs, "stop_epoch": len(hist),
                                        "early_stopped": len(hist) < epochs}
    return {**stop, "best_val_recall@10": best[0], "best_epoch": best[1], "best_task": best[2], "optimizer_steps": steps,
            "samples_per_epoch": n_per_epoch, "train_seconds": time.perf_counter() - t0, "log": hist}
