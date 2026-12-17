"""LRURec retriever (trimmed port of old repo retrieval/methods/lrurec.py; training
loop, early stopping on val Recall@10, and history masking logic unchanged).
Used ONLY to generate the top-50 candidates for experiment E5."""
from copy import deepcopy
from typing import Dict, List

import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from llm_rerank.metrics import ndcg_at_k, recall_at_k
from llm_rerank.retrieval.neural_lru import NeuralLRUConfig, NeuralLRURec


class _TrainDS(Dataset):
    """tokens = seq[:-1], labels = seq (shifted by one), left-padded to max_len."""

    def __init__(self, user2seq: Dict[int, List[int]], max_len: int):
        self.samples = []
        for seq in user2seq.values():
            if len(seq) < 2:
                continue
            labels = seq[-max_len:]
            tokens = seq[:-1][-max_len:]
            self.samples.append(([0] * (max_len - len(tokens)) + tokens,
                                 [0] * (max_len - len(labels)) + labels))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        t, l = self.samples[i]
        return torch.LongTensor(t), torch.LongTensor(l)


class LRURecRetriever:
    def __init__(self, top_k=50, max_len=50, hidden_units=64, num_blocks=2, dropout=0.1,
                 attn_dropout=0.1, batch_size=512, patience=10, num_epochs=100, lr=1e-3,
                 weight_decay=0.0, device=None):
        self.top_k, self.max_len = top_k, max_len
        self.hidden_units, self.num_blocks = hidden_units, num_blocks
        self.dropout, self.attn_dropout = dropout, attn_dropout
        self.batch_size, self.patience = batch_size, patience
        self.num_epochs, self.lr, self.weight_decay = num_epochs, lr, weight_decay
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model = None
        self.item_count = None
        self.best_epoch = 0
        self.log: List[dict] = []

    def _pad(self, seq):
        seq = seq[-self.max_len:]
        return [0] * (self.max_len - len(seq)) + seq

    @torch.no_grad()
    def _scores(self, seqs: List[List[int]]):
        self.model.eval()
        x = torch.LongTensor([self._pad(s) for s in seqs]).to(self.device)
        return self.model(x)[:, -1, :]

    def _topk(self, scores_row, history):
        s = scores_row.clone()
        for it in history:
            if 0 < it <= self.item_count:
                s[it] = -1e9
        s[0] = -1e9
        return [int(i) for i in torch.topk(s, k=min(self.top_k, self.item_count))[1].tolist()]

    def _eval_val(self, train_seqs, val_gt, users, k=10):
        rec, nd = [], []
        for st in range(0, len(users), self.batch_size):
            b = users[st: st + self.batch_size]
            sc = self._scores([train_seqs[u] for u in b])
            for i, u in enumerate(b):
                recs = self._topk(sc[i], train_seqs[u])
                rec.append(recall_at_k(recs, val_gt[u], k))
                nd.append(ndcg_at_k(recs, val_gt[u], k))
        return sum(rec) / len(rec), sum(nd) / len(nd)

    def fit(self, train_seqs: Dict[int, List[int]], val_gt: Dict[int, List[int]], item_count: int):
        """Train on train sequences only; val item is used ONLY for early stopping."""
        self.item_count = int(item_count)
        cfg = NeuralLRUConfig(self.item_count, self.hidden_units, self.num_blocks,
                              self.dropout, self.attn_dropout)
        model = NeuralLRURec(cfg).to(self.device)
        self.model = model
        opt = torch.optim.AdamW(model.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        crit = nn.CrossEntropyLoss(ignore_index=0)
        loader = DataLoader(_TrainDS(train_seqs, self.max_len), batch_size=self.batch_size, shuffle=True)
        users = sorted(u for u in val_gt if val_gt[u] and train_seqs.get(u))
        best, best_state, bad = -1.0, None, 0
        for ep in range(self.num_epochs):
            model.train()
            tot, seen = 0.0, 0
            for tokens, labels in loader:
                tokens, labels = tokens.to(self.device), labels.to(self.device)
                opt.zero_grad()
                logits = model(tokens)
                loss = crit(logits.view(-1, logits.size(-1)), labels.view(-1))
                loss.backward()
                opt.step()
                tot += loss.item() * tokens.size(0)
                seen += tokens.size(0)
            r, n = self._eval_val(train_seqs, val_gt, users)
            self.log.append({"epoch": ep + 1, "loss": tot / seen, "val_recall@10": r, "val_ndcg@10": n})
            if r > best:
                best, best_state, bad, self.best_epoch = r, deepcopy(model.state_dict()), 0, ep + 1
            else:
                bad += 1
                if self.patience is not None and bad >= self.patience:
                    break
        model.load_state_dict(best_state)
        self.best_val_recall10 = best
        return self

    def retrieve_many(self, seqs: Dict[int, List[int]]) -> Dict[int, List[int]]:
        """seqs: uid -> full history (train+val). Returns uid -> top-K, history masked."""
        out = {}
        users = sorted(seqs)
        for st in range(0, len(users), self.batch_size):
            b = users[st: st + self.batch_size]
            sc = self._scores([seqs[u] for u in b])
            for i, u in enumerate(b):
                out[u] = self._topk(sc[i], seqs[u])
        return out

    def score_candidates(self, seqs: Dict[int, List[int]], cands: Dict[int, List[int]]):
        """Baseline use: LRURec logits of the given candidate items (uid -> np.ndarray), from
        the last position of the user's history (train+val)."""
        import numpy as np
        out = {}
        users = sorted(seqs)
        for st in range(0, len(users), self.batch_size):
            b = users[st: st + self.batch_size]
            sc = self._scores([seqs[u] for u in b]).float().cpu().numpy()
            for i, u in enumerate(b):
                out[u] = sc[i, np.asarray(cands[u])]
        return out
