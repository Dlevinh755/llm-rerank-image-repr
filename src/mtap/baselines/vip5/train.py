"""Train / score VIP5 on the fixed candidates.

Training data = the model's own recipe: EVERY train interaction is a target (user_<id> + 50 candidates =
1 positive + 49 negatives never interacted with by the user, resampled each epoch), like the other
non-LLM baselines that use all train pairs. Loss = token-mean CE of the string `item_<id>`.
Early stopping on val_random49 Recall@10 (val item only used there). Scoring = length-normalised
log-likelihood of `item_<c>` for each candidate (one encoder pass per user, 50 teacher-forced targets):
a full 50-way ranking, unlike beam search which returns at most ~20 sequences."""
import copy
import time
from typing import Dict, List

import numpy as np
import torch

from .data import collate, encode_prompt


def _pools(splits, n_items):
    allit = np.arange(1, n_items + 1)
    pools, ex = {}, {}
    for u, s in splits.items():
        e = set(s["train"]) | set(s["val"]) | set(s["test"])
        ex[u] = e
        pools[u] = allit[~np.isin(allit, np.fromiter(e, dtype=np.int64))]
    return pools


def make_train_samples(splits, pools, seed, epoch, n_neg=49):
    rng = np.random.default_rng([seed, 11, epoch])
    out = []
    for u in sorted(splits):
        for it in splits[u]["train"]:
            c = [int(it)] + rng.choice(pools[u], size=n_neg, replace=False).tolist()
            rng.shuffle(c)
            out.append((u, [int(x) for x in c], int(it)))
    return out


@torch.no_grad()
def score_rows(model, tok, rows: List[dict], vis_table, target_ids, n_vis, max_len, device, users_per_batch=4):
    """-> list of np.ndarray [n_cand] length-normalised log-likelihoods, original order."""
    model.eval()
    out = []
    for st in range(0, len(rows), users_per_batch):
        b = rows[st: st + users_per_batch]
        cand = torch.tensor([r["candidates"] for r in b])
        encs = [encode_prompt(tok, r["user_id"], r["candidates"], n_vis, max_len) for r in b]
        ids, www, cat, att, vis = collate(encs, cand, vis_table)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            h = model.encoder(input_ids=ids, whole_word_ids=www, category_ids=cat, vis_feats=vis,
                              attention_mask=att, return_dict=True, task="direct").last_hidden_state
            n = cand.size(1)
            hh = h.repeat_interleave(n, dim=0)
            aa = att.repeat_interleave(n, dim=0)
            lab = target_ids[cand.view(-1).to(target_ids.device)].to(device)
            o = model(encoder_outputs=(hh,), attention_mask=aa, labels=lab, return_dict=True, task="direct",
                      reduce_loss=False)
        tl = o.loss.float().view(lab.size(0), -1)                 # per-token CE, [B*n, T]
        mask = (lab != -100).float()
        s = (-(tl * mask).sum(1) / mask.sum(1).clamp(min=1)).view(len(b), n).cpu().numpy()
        out += [s[i] for i in range(len(b))]
    return out


def val_recall10(scores, rows):
    hit = []
    for s, r in zip(scores, rows):
        order = np.argsort(-s, kind="stable")
        hit.append(float(np.where(order == r["target_pos"])[0][0] < 10))
    return float(np.mean(hit))


def train_vip5(model, tok, splits, val_rows, vis_table, target_ids, n_items, n_vis, max_len, device, seed,
               lr=1e-4, wd=1e-4, batch_size=32, epochs=10, patience=2, clip=5.0, log=print):
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=wd)
    pools = _pools(splits, n_items)
    rng = np.random.default_rng(seed)
    best, best_state, best_ep, bad, hist = -1.0, None, 0, 0, []
    t0 = time.perf_counter()
    lens = []
    for ep in range(epochs):
        model.train()
        samples = make_train_samples(splits, pools, seed, ep)
        perm = rng.permutation(len(samples))
        tot, nb = 0.0, 0
        for st in range(0, len(perm), batch_size):
            batch = [samples[i] for i in perm[st: st + batch_size]]
            cand = torch.tensor([s[1] for s in batch])
            encs = [encode_prompt(tok, s[0], s[1], n_vis, max_len) for s in batch]
            lens += [len(e[0]) for e in encs] if ep == 0 else []
            ids, www, cat, att, vis = collate(encs, cand, vis_table)
            lab = target_ids[torch.tensor([s[2] for s in batch])].to(device)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                o = model(input_ids=ids, whole_word_ids=www, category_ids=cat, vis_feats=vis, attention_mask=att,
                          labels=lab, return_dict=True, task="direct", reduce_loss=False)
            tl = o.loss.float().view(lab.size(0), -1)
            mask = (lab != -100).float()
            loss = ((tl * mask).sum(1) / mask.sum(1).clamp(min=1)).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, clip)
            opt.step()
            tot += loss.item(); nb += 1
            if nb % 200 == 0:
                log(f"epoch {ep + 1} step {nb} loss {tot / nb:.4f}")
        sc = score_rows(model, tok, val_rows, vis_table, target_ids, n_vis, max_len, device)
        v = val_recall10(sc, val_rows)
        hist.append({"epoch": ep + 1, "loss": tot / max(nb, 1), "val_recall@10": v})
        log(f"epoch {ep + 1} done: loss {tot / max(nb, 1):.4f} val R@10 {v:.4f}")
        if v > best:
            best, best_ep, bad = v, ep + 1, 0
            best_state = {k: t.detach().cpu().clone() for k, t in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    return {"best_epoch": best_ep, "best_val_recall@10": best, "train_seconds": time.perf_counter() - t0,
            "train_prompt_tokens_max": int(max(lens)), "train_prompt_tokens_mean": float(np.mean(lens)), "log": hist}
