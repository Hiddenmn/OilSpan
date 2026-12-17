"""Graph-attention comparison with edge-aware dynamic attention and a symmetric link decoder."""

import torch
from torch import nn
import torch.nn.functional as F


class Attn(nn.Module):
    def __init__(self, h, heads=4):
        super().__init__()
        assert h % heads == 0
        self.heads = heads
        self.left = nn.Linear(h, h)
        self.right = nn.Linear(h, h)
        self.relation = nn.Linear(h, h, bias=False)
        self.alpha = nn.Parameter(torch.empty(1, heads, h // heads))
        nn.init.xavier_uniform_(self.alpha)
        self.norm = nn.LayerNorm(h)
        self.after = nn.Sequential(nn.Linear(h, h), nn.Dropout(0.04))

    def forward(self, v, e, i, j):
        left = self.left(v)
        right = self.right(v)
        logits = F.leaky_relu(left[i] + right[j] + self.relation(e), 0.2)
        val = (logits.view(-1, self.heads, v.size(1) // self.heads) * self.alpha).sum(-1)
        mx = val.new_full((len(v), self.heads), -torch.inf)
        mx.scatter_reduce_(0, i[:, None].expand_as(val), val.detach(), reduce="amax")
        w = torch.exp(val - mx[i])
        den = val.new_zeros(mx.shape).index_add_(0, i, w)
        w = w / den[i]
        msg = right[j].reshape(len(j), self.heads, v.size(1) // self.heads) * w[:, :, None]
        pooled = v.new_zeros(v.shape).index_add_(0, i, msg.flatten(1))
        return self.norm(v + self.after(F.elu(pooled)))
