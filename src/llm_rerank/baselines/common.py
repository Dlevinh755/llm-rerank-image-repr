"""Shared BPR training for the non-LLM baselines (VBPR, MMGCN).

Protocol (same rule as LRURec / spec section 4): train on the TRAIN items only, the val item is used
ONLY for early stopping (full-ranking Recall@10 on val, train items masked), negatives never come
from the user's full interaction set. Best checkpoint is kept with a DEEP copy (the old repo used a
shallow state_dict().copy(), so its "best" state was never actually restored).
Model interface: bpr_loss(u0, pos0, neg0, reg) and all_scores(users0) -> [B, n_items]; all ids 0-based.
"""
import copy
import time
from typing import Dict, List

import numpy as np
import torch


def make_pairs(train_seqs: Dict[int, List[int]]):
    u, p = [], []
    for uid in sorted(train_seqs):
        for it in train_seqs[uid]:
            u.append(uid); p.append(it)
    return np.asarray(u), np.asarray(p)


def sample_negatives(rng, users: np.ndarray, n_items: int, exclude: Dict[int, set]) -> np.ndarray:
    neg = rng.integers(1, n_items + 1, size=len(users))
    for i in range(len(users)):
        ex = exclude[int(users[i])]
        while int(neg[i]) in ex:
            neg[i] = rng.integers(1, n_items + 1)
    return neg


@torch.no_grad()
def val_recall(model, train_seqs, val_gt, users: List[int], device, k=10, bs=512) -> float:
    model.eval()
    hits = []
    for st in range(0, len(users), bs):
        b = users[st: st + bs]
        sc = model.all_scores(torch.tensor(b, device=device) - 1).clone()
        for r, u in enumerate(b):
            sc[r, torch.tensor(train_seqs[u], device=device) - 1] = -1e9
        top = torch.topk(sc, k, dim=1)[1].cpu().numpy() + 1
        hits += [float(val_gt[u][0] in set(top[r].tolist())) for r, u in enumerate(b)]
    return float(np.mean(hits))


def train_bpr(model, train_seqs, val_gt, n_items: int, exclude: Dict[int, set], seed: int, device,
              lr=1e-3, epochs=100, patience=10, batch_size=512, reg=1e-4, log=print, max_seconds=None) -> dict:
    """max_seconds: hard wall-clock budget; when exceeded training stops after the current epoch, the best checkpoint
    so far is restored and the result carries timed_out=True (the caller must report it)."""
    rng = np.random.default_rng(seed)
    users, pos = make_pairs(train_seqs)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    vu = sorted(u for u in val_gt if val_gt[u] and train_seqs.get(u))
    best, best_state, best_ep, bad, hist = -1.0, None, 0, 0, []
    timed_out = False
    t0 = time.perf_counter()
    for ep in range(epochs):
        model.train()
        neg = sample_negatives(rng, users, n_items, exclude)       # resampled every epoch
        perm = rng.permutation(len(users))
        tot, nb = 0.0, 0
        for st in range(0, len(perm), batch_size):
            idx = perm[st: st + batch_size]
            u = torch.as_tensor(users[idx] - 1, device=device)
            p = torch.as_tensor(pos[idx] - 1, device=device)
            n = torch.as_tensor(neg[idx] - 1, device=device)
            opt.zero_grad()
            loss = model.bpr_loss(u, p, n, reg)
            loss.backward()
            opt.step()
            tot += loss.item(); nb += 1
        v = val_recall(model, train_seqs, val_gt, vu, device)
        hist.append({"epoch": ep + 1, "loss": tot / max(nb, 1), "val_recall@10": v})
        if ep % 5 == 0:
            log(f"epoch {ep + 1} loss {tot / max(nb, 1):.4f} val R@10 {v:.4f}")
        if v > best:
            best, best_state, best_ep, bad = v, copy.deepcopy(model.state_dict()), ep + 1, 0
        else:
            bad += 1
            if bad >= patience:
                break
        if max_seconds is not None and time.perf_counter() - t0 > max_seconds:
            timed_out = True
            log(f"TIME LIMIT {max_seconds:.0f} s exceeded after epoch {ep + 1}: stopping (best epoch {best_ep})")
            break
    model.load_state_dict(best_state)
    return {"best_epoch": best_ep, "best_val_recall@10": best, "train_seconds": time.perf_counter() - t0,
            "epochs_run": len(hist), "timed_out": timed_out, "log": hist}
