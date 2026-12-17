"""MGCN (Yu et al., "Multi-View Graph Convolutional Network for Multimedia Recommendation", ACM MM 2023).
Re-implemented from the official code (github.com/demonph10/MGCN, src/models/mgcn.py, read 2026-12-18); structure kept:
  * features: image/text features as TRAINABLE embeddings (nn.Embedding.from_pretrained(freeze=False)), projected
    by image_trs / text_trs (Linear, no activation);
  * behaviour-guided purifier: modality item emb = item_id_emb * sigmoid(Linear(projected feature));
  * behaviour view: LightGCN on the sym-normalised user-item graph (no self-loops), n_ui_layers, mean over
    [ego, L1..Ln];
  * item-item view per modality: kNN graph (k=10) on cosine similarity of the RAW features, directed top-k edges
    weighted by cosine, sym-normalised; n_layers propagations; users = R_norm @ items (R_norm = user-item block of
    the normalised adjacency);
  * behaviour-aware fuser: shared attention query -> softmax over modalities -> common; specific = modality - common,
    gated by sigmoid(Linear(content)); side = (spec_img + spec_txt + common) / 3; final = content + side;
  * loss = BPR (-logsigmoid) + reg * 0.5 * (|u|^2+|p|^2+|n|^2) / B + cl * (InfoNCE(side, content) on batch items and
    users, temperature 0.2).
Differences from the official setup (same protocol as VBPR/MMGCN here, see README): CLIP ViT-B/32 image + text
features (official datasets: 4096-d image, 384-d text); cl_loss fixed to 0.01 (official grid {0.001, 0.01, 0.1},
not searched); Adam lr 1e-3, batch 512, early stopping on val Recall@10 with patience 10, <= 100 epochs
(official: batch 2048, Recall@20, patience 10, <= 1000 epochs); train items only, negatives outside the user's set."""
import torch
import torch.nn.functional as F
from torch import nn


def sym_norm_ui_adj(n_users, n_items, edges_ui):
    """D^-1/2 A D^-1/2 of the bipartite graph (no self-loops). -> (adj sparse [U+I]^2, R_norm sparse [U, I])."""
    u, i = edges_ui[0].long(), edges_ui[1].long()
    rows = torch.cat([u, i + n_users]); cols = torch.cat([i + n_users, u])
    N = n_users + n_items
    deg = torch.zeros(N).scatter_add_(0, rows, torch.ones(rows.numel()))
    dinv = deg.pow(-0.5); dinv[torch.isinf(dinv)] = 0
    w = dinv[rows] * dinv[cols]
    adj = torch.sparse_coo_tensor(torch.stack([rows, cols]), w, (N, N), check_invariants=True).coalesce()
    wr = dinv[u] * dinv[i + n_users]
    R = torch.sparse_coo_tensor(torch.stack([u, i]), wr, (n_users, n_items), check_invariants=True).coalesce()
    return adj, R


def knn_sym_graph(feat, k=10):
    """Official build_sim + build_knn_normalized_graph(is_sparse=True, norm_type='sym')."""
    x = feat / feat.norm(p=2, dim=-1, keepdim=True).clamp_min(1e-12)
    sim = x @ x.t()                                       # self-similarity included, as in the official code
    val, idx = torch.topk(sim, k, dim=-1)
    n = feat.size(0)
    rows = torch.arange(n).unsqueeze(1).expand(-1, k).reshape(-1)
    cols, w = idx.reshape(-1), val.reshape(-1)
    deg = torch.zeros(n).scatter_add_(0, rows, w)
    dinv = deg.pow(-0.5); dinv[torch.isinf(dinv)] = 0
    w = dinv[rows] * w * dinv[cols]
    return torch.sparse_coo_tensor(torch.stack([rows, cols]), w, (n, n), check_invariants=True).coalesce()


def info_nce(v1, v2, tau=0.2):
    v1, v2 = F.normalize(v1, dim=1), F.normalize(v2, dim=1)
    pos = torch.exp((v1 * v2).sum(1) / tau)
    ttl = torch.exp(v1 @ v2.t() / tau).sum(1)
    return (-torch.log(pos / ttl)).mean()


class MGCN(nn.Module):
    def __init__(self, n_users, n_items, edges_ui, v_feat, t_feat, dim=64, n_ui_layers=2, n_layers=1, knn_k=10,
                 cl_weight=0.01, tau=0.2):
        """edges_ui: LongTensor [2, E] of (user0, item0) TRAIN edges; v_feat/t_feat: [n_items, D] raw features."""
        super().__init__()
        self.U, self.I = n_users, n_items
        self.n_ui_layers, self.n_layers, self.cl_weight, self.tau = n_ui_layers, n_layers, cl_weight, tau
        self.user_embedding = nn.Embedding(n_users, dim)
        self.item_id_embedding = nn.Embedding(n_items, dim)
        nn.init.xavier_uniform_(self.user_embedding.weight)
        nn.init.xavier_uniform_(self.item_id_embedding.weight)
        v, t = torch.nan_to_num(v_feat.float()).cpu(), torch.nan_to_num(t_feat.float()).cpu()
        adj, R = sym_norm_ui_adj(n_users, n_items, edges_ui.cpu())
        self.register_buffer("adj", adj)
        self.register_buffer("R", R)
        self.register_buffer("image_adj", knn_sym_graph(v, knn_k))      # from raw (pre-training) features
        self.register_buffer("text_adj", knn_sym_graph(t, knn_k))
        self.image_embedding = nn.Embedding.from_pretrained(v, freeze=False)
        self.text_embedding = nn.Embedding.from_pretrained(t, freeze=False)
        self.image_trs = nn.Linear(v.size(1), dim)
        self.text_trs = nn.Linear(t.size(1), dim)
        self.query_common = nn.Sequential(nn.Linear(dim, dim), nn.Tanh(), nn.Linear(dim, 1, bias=False))
        self.gate_v = nn.Sequential(nn.Linear(dim, dim), nn.Sigmoid())
        self.gate_t = nn.Sequential(nn.Linear(dim, dim), nn.Sigmoid())
        self.gate_image_prefer = nn.Sequential(nn.Linear(dim, dim), nn.Sigmoid())
        self.gate_text_prefer = nn.Sequential(nn.Linear(dim, dim), nn.Sigmoid())

    def forward(self):
        """-> (users [U,d], items [I,d], side [U+I,d], content [U+I,d])."""
        img = self.item_id_embedding.weight * self.gate_v(self.image_trs(self.image_embedding.weight))
        txt = self.item_id_embedding.weight * self.gate_t(self.text_trs(self.text_embedding.weight))
        ego = torch.cat([self.user_embedding.weight, self.item_id_embedding.weight], 0)
        layers = [ego]
        for _ in range(self.n_ui_layers):
            ego = torch.sparse.mm(self.adj, ego)
            layers.append(ego)
        content = torch.stack(layers, 1).mean(1)
        for _ in range(self.n_layers):
            img = torch.sparse.mm(self.image_adj, img)
            txt = torch.sparse.mm(self.text_adj, txt)
        img = torch.cat([torch.sparse.mm(self.R, img), img], 0)
        txt = torch.cat([torch.sparse.mm(self.R, txt), txt], 0)
        w = torch.softmax(torch.cat([self.query_common(img), self.query_common(txt)], -1), -1)
        common = w[:, 0:1] * img + w[:, 1:2] * txt
        sep_img = (img - common) * self.gate_image_prefer(content)
        sep_txt = (txt - common) * self.gate_text_prefer(content)
        side = (sep_img + sep_txt + common) / 3
        allx = content + side
        return allx[: self.U], allx[self.U:], side, content

    def bpr_loss(self, u, pos, neg, reg=1e-4):
        us, it, side, content = self.forward()
        eu, ep, en = us[u], it[pos], it[neg]
        mf = -F.logsigmoid((eu * ep).sum(1) - (eu * en).sum(1)).mean()
        emb = reg * 0.5 * (eu.pow(2).sum() + ep.pow(2).sum() + en.pow(2).sum()) / u.size(0)
        cl = (info_nce(side[self.U + pos], content[self.U + pos], self.tau)
              + info_nce(side[u], content[u], self.tau))
        return mf + emb + self.cl_weight * cl

    def all_scores(self, users):
        us, it, _, _ = self.forward()
        return us[users] @ it.t()
