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


class VBPRFull(VBPR):
    """VBPR with the two item-side bias terms of He & McAuley (2016), eq. 4:
        x_ui = beta_i + gamma_u.gamma_i + theta_u.(E f_i) + beta'.f_i
    (alpha and beta_u are left out: they cancel in the BPR difference and never change a per-user ranking.)
    Both biases start at zero, so with the same seed this model starts from exactly the same scores as VBPR.
    L2: beta_i like the other per-item parameters (batch mean), beta' as a shared vector, both with weight `reg`."""

    def __init__(self, n_users: int, n_items: int, visual_features: torch.Tensor, dim_gamma=128, dim_theta=128):
        super().__init__(n_users, n_items, visual_features, dim_gamma, dim_theta)
        self.item_bias = nn.Parameter(torch.zeros(n_items))
        self.visual_bias = nn.Parameter(torch.zeros(visual_features.size(1)))

    def forward(self, u, i):
        return super().forward(u, i) + self.item_bias[i] + self.visual_features[i] @ self.visual_bias

    def all_scores(self, users):
        return super().all_scores(users) + self.item_bias + self.visual_features @ self.visual_bias

    def bpr_loss(self, u, pos, neg, reg=0.01):
        bias_reg = (self.item_bias[pos].pow(2).sum() + self.item_bias[neg].pow(2).sum()) / u.size(0)
        return super().bpr_loss(u, pos, neg, reg) + reg * (bias_reg + self.visual_bias.pow(2).sum())
