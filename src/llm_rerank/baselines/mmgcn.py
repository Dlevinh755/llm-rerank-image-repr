"""MMGCN (Wei et al., ACM MM 2019): visual + text GCN branches over the user-item graph.

NOTE (naming): the paper's Table 5 cites "MGCN [35]" = Yu et al., "Multi-view graph convolutional
network for multimedia recommendation" (ACM MM 2023). The old repo implemented MMGCN (Wei 2019), not
MGCN (Yu 2023). This module is MMGCN; call it MMGCN in the paper unless MGCN is implemented.

Rewritten from the old retrieval/models/mmgcn.py with the same layer structure (2 layers, 'add'
aggregation, no concat, latent 256 for the visual MLP, 'has_id'), but `preference` and the ID
embedding are real nn.Parameters. In the old code they were plain tensors assigned as attributes
(xavier_normal_ on torch.rand(..., requires_grad=True)), i.e. not registered with the module and not
updated by the optimiser."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class _Conv(nn.Module):
    def __init__(self, d_in, d_out):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(d_in, d_out))
        nn.init.xavier_normal_(self.weight)

    def forward(self, x, edge_index):
        row, col = edge_index
        out = torch.zeros(x.size(0), self.weight.size(1), device=x.device, dtype=x.dtype)
        out.index_add_(0, row, x[col] @ self.weight)       # sum of neighbour messages
        return out


class _Branch(nn.Module):
    def __init__(self, n_users, dim_feat, dim_id, has_id=True, dim_latent=None):
        super().__init__()
        self.has_id = has_id
        d = dim_latent or dim_feat
        self.mlp = nn.Linear(dim_feat, dim_latent) if dim_latent else None
        self.preference = nn.Parameter(nn.init.xavier_normal_(torch.empty(n_users, d)))
        self.conv1, self.lin1, self.g1 = _Conv(d, d), nn.Linear(d, dim_id), nn.Linear(d, dim_id)
        self.conv2, self.lin2, self.g2 = _Conv(dim_id, dim_id), nn.Linear(dim_id, dim_id), nn.Linear(dim_id, dim_id)
        for m in (self.lin1, self.g1, self.lin2, self.g2):
            nn.init.xavier_normal_(m.weight)

    def forward(self, feats, id_emb, edge_index):
        f = self.mlp(feats) if self.mlp is not None else feats
        x = F.normalize(torch.cat([self.preference, f], 0), p=2.0, dim=1, eps=1e-12)
        h = F.leaky_relu(self.conv1(x, edge_index))
        xh = F.leaky_relu(self.lin1(x)) + (id_emb if self.has_id else 0)
        x = F.leaky_relu(self.g1(h) + xh)
        h = F.leaky_relu(self.conv2(x, edge_index))
        xh = F.leaky_relu(self.lin2(x)) + (id_emb if self.has_id else 0)
        return F.leaky_relu(self.g2(h) + xh)


class MMGCN(nn.Module):
    def __init__(self, n_users, n_items, edges_ui, v_feat, t_feat, dim_x=64, has_id=True):
        """edges_ui: LongTensor [2, E] of (user0, item0) training edges."""
        super().__init__()
        self.U, self.I = n_users, n_items
        u, i = edges_ui[0], edges_ui[1] + n_users
        self.register_buffer("edge_index", torch.cat([torch.stack([u, i]), torch.stack([i, u])], 1))
        self.register_buffer("v_feat", F.normalize(torch.nan_to_num(v_feat.float()), dim=1))
        self.register_buffer("t_feat", F.normalize(torch.nan_to_num(t_feat.float()), dim=1))
        self.id_embedding = nn.Parameter(nn.init.xavier_normal_(torch.empty(n_users + n_items, dim_x)))
        self.v_gcn = _Branch(n_users, v_feat.size(1), dim_x, has_id, dim_latent=256)
        self.t_gcn = _Branch(n_users, t_feat.size(1), dim_x, has_id)

    def forward(self):
        rep = (self.v_gcn(self.v_feat, self.id_embedding, self.edge_index)
               + self.t_gcn(self.t_feat, self.id_embedding, self.edge_index)) / 2.0
        return torch.nan_to_num(rep)

    def bpr_loss(self, u, pos, neg, reg=1e-4):
        out = self.forward()
        eu, ep, en = out[u], out[self.U + pos], out[self.U + neg]
        loss = F.softplus(-((eu * ep).sum(1) - (eu * en).sum(1))).mean()
        B = u.size(0)
        id_reg = (self.id_embedding[u].pow(2).sum() + self.id_embedding[self.U + pos].pow(2).sum()
                  + self.id_embedding[self.U + neg].pow(2).sum()) / B
        pref_reg = self.v_gcn.preference.pow(2).mean() + self.t_gcn.preference.pow(2).mean()
        return loss + reg * (id_reg + pref_reg)

    def all_scores(self, users):
        out = self.forward()
        return out[users] @ out[self.U:].t()
