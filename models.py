"""AKG-Net: Anatomy-aware Knowledge Graph Network for multi-label chest X-ray
classification, together with baselines and ablation variants."""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

N_FINDINGS, N_ANATOMY, N_CATEGORIES = 14, 8, 4
N_NODES = N_FINDINGS + N_ANATOMY + N_CATEGORIES


class ConvBlock(nn.Module):
    def __init__(self, cin, cout, pool=True):
        super().__init__()
        layers = [
            nn.Conv2d(cin, cout, 3, padding=1, bias=False),
            nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
            nn.Conv2d(cout, cout, 3, padding=1, bias=False),
            nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
        ]
        if pool:
            layers.append(nn.MaxPool2d(2))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class Backbone(nn.Module):
    """Compact CNN encoder. Input 1x28x28 -> spatial map 7x7xd, global feature d."""

    def __init__(self, dim=128):
        super().__init__()
        self.b1 = ConvBlock(1, 32)          # 28 -> 14
        self.b2 = ConvBlock(32, 64)         # 14 -> 7
        self.b3 = ConvBlock(64, dim, pool=False)
        self.dim = dim

    def forward(self, x):
        s = self.b3(self.b2(self.b1(x)))    # (B, d, 7, 7)
        v = F.adaptive_avg_pool2d(s, 1).flatten(1)   # (B, d)
        return v, s


class GCNLayer(nn.Module):
    def __init__(self, din, dout):
        super().__init__()
        self.lin = nn.Linear(din, dout, bias=False)

    def forward(self, A_norm, H):
        return A_norm @ self.lin(H)


class KnowledgeEncoder(nn.Module):
    """Two-layer GCN over the AMKG; returns refined label embeddings (14 x d)."""

    def __init__(self, A_norm: torch.Tensor, dim=256, hid=512, init=None):
        super().__init__()
        self.register_buffer("A", A_norm)
        if init is None:
            init = torch.randn(N_NODES, dim) * 0.02
        self.E = nn.Parameter(init)
        self.g1 = GCNLayer(dim, hid)
        self.g2 = GCNLayer(hid, dim)
        self.skip = nn.Linear(dim, dim, bias=False)

    def forward(self, use_graph=True):
        if not use_graph:
            return self.E[:N_FINDINGS]       # raw embeddings, no message passing
        H = F.relu(self.g1(self.A, self.E))
        H = self.g2(self.A, H)
        H = H + self.skip(self.E)            # residual connection against over-smoothing
        return H[:N_FINDINGS]                # label (classifier) embeddings


class AKGNet(nn.Module):
    """Full model.

    variant:
      'baseline'    - linear classifier on global visual feature
      'cooc'        - GCN classifier with data-driven co-occurrence graph only
      'akg'         - full AMKG + knowledge-guided attention + smoothness
      'akg_noattn'  - full AMKG, no attention branch
      'akg_nosmooth'- full AMKG + attention, lambda_graph = 0 (flag only)
      'akg_prior'   - AMKG without co_occurs edges + attention
      'cosnogcn'    - cosine classifier on global feature, node embeddings NOT
                      graph-propagated (no GCN message passing): isolates the
                      contribution of the cosine head from that of the graph
    """

    def __init__(self, A_norm: torch.Tensor, dim=128, variant="akg", init=None):
        super().__init__()
        self.variant = variant
        self.dim = dim
        self.backbone = Backbone(dim)
        self.knowledge = KnowledgeEncoder(A_norm, dim, init=init)
        self.linear = nn.Linear(dim, N_FINDINGS)
        self.attn_temp = dim ** 0.5
        self.alpha = nn.Parameter(torch.tensor(0.5))
        # cosine logit scale and per-class bias for knowledge classifiers
        self.logit_scale = nn.Parameter(torch.tensor(10.0))
        self.cls_bias = nn.Parameter(torch.zeros(N_FINDINGS))

    def forward(self, x, return_aux=False):
        v, s = self.backbone(x)                       # (B,d), (B,d,h,w)
        Z = self.knowledge(use_graph=(self.variant != "cosnogcn"))  # (14,d)
        B = x.size(0)
        s_flat = s.flatten(2).transpose(1, 2)         # (B,49,d)

        Z_n = F.normalize(Z, dim=-1)
        v_n = F.normalize(v, dim=-1)
        logit_global = self.logit_scale * (v_n @ Z_n.t()) + self.cls_bias   # (B,14)
        # knowledge-guided spatial attention (per label)
        attn = torch.softmax(torch.einsum("bkd,cd->bkc", s_flat, Z_n) / self.attn_temp, dim=1)
        u = torch.einsum("bkc,bkd->bcd", attn, s_flat)      # (B,14,d)
        u_n = F.normalize(u, dim=-1)
        logit_attn = self.logit_scale * (u_n * Z_n.unsqueeze(0)).sum(-1) + self.cls_bias
        a = torch.sigmoid(self.alpha)
        logits = a * logit_global + (1 - a) * logit_attn

        if self.variant == "baseline":
            logits = self.linear(v)
        elif self.variant in ("cooc", "akg_noattn", "cosnogcn"):
            logits = logit_global

        if return_aux:
            return logits, logit_global, attn, Z, v
        return logits

    def graph_smoothness(self):
        """Laplacian smoothness of label embeddings over the label subgraph."""
        Z = self.knowledge()
        A_sub = self.knowledge.A[:N_FINDINGS, :N_FINDINGS]
        num = (A_sub * torch.cdist(Z, Z, p=2) ** 2).sum()
        den = A_sub.sum().clamp_min(1e-6)
        return num / den
