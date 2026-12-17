"""VBPR (He & McAuley, AAAI 2016). Model ported from the old repo retrieval/models/vbpr.py
(score = gamma_u.gamma_i + theta_u.(E f_i), BPR loss, same regularisation); training moved to
baselines.common (deep-copied best checkpoint). Visual features = CLIP ViT-B/32 image embeddings."""
import torch
import torch.nn as nn


class VBPR(nn.Module):
    def __init__(self, n_users: int, n_items: int, visual_features: torch.Tensor, dim_gamma=128, dim_theta=128):
        super().__init__()
        assert visual_features.dim() == 2 and visual_features.size(0) == n_items
        self.register_buffer("visual_features", visual_features.float())
        self.gamma_user = nn.Embedding(n_users, dim_gamma)
        self.gamma_item = nn.Embedding(n_items, dim_gamma)
        self.E = nn.Linear(visual_features.size(1), dim_theta, bias=False)
        self.theta_user = nn.Embedding(n_users, dim_theta)
        for e in (self.gamma_user, self.gamma_item, self.theta_user):
            nn.init.xavier_normal_(e.weight)
        nn.init.normal_(self.E.weight, mean=0.0, std=0.1)

    def forward(self, u, i):
        cf = (self.gamma_user(u) * self.gamma_item(i)).sum(1)
        vis = (self.theta_user(u) * self.E(self.visual_features[i])).sum(1)
        return cf + vis

    def all_scores(self, users):
        proj = self.E(self.visual_features)
        return self.gamma_user(users) @ self.gamma_item.weight.t() + self.theta_user(users) @ proj.t()

    def bpr_loss(self, u, pos, neg, reg=0.01):
        diff = self.forward(u, pos) - self.forward(u, neg)
        bpr = -torch.log(torch.sigmoid(diff) + 1e-10).mean()
        B = u.size(0)
        emb_reg = (self.gamma_user(u).pow(2).sum() + self.gamma_item(pos).pow(2).sum()
                   + self.gamma_item(neg).pow(2).sum() + self.theta_user(u).pow(2).sum()) / B
        e_reg = self.E.weight.pow(2).sum() / (self.E.weight.numel() / B)
        return bpr + reg * (emb_reg + 0.1 * e_reg)
