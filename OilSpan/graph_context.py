"""Learned node-context alternatives. Preserve the same image stems and partition decoder."""

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from attention import Attn
from model import Network


def padded(sizes, device):
    # One attention sequence per nonempty field. Dummies can never be keys.
    n = sizes[sizes > 0]
    top = int(n.max(initial=0))
    inside = np.arange(top)[None, :] < n[:, None]
    flat = torch.as_tensor(np.flatnonzero(inside).copy(), device=device)
    return len(n), top, flat, torch.as_tensor(inside, device=device)


class GPS(nn.Module):
    """A GPS layer with edge-aware sum propagation and dense four-head attention."""

    def __init__(self, h, heads=4):
        super().__init__()
        self.eps = nn.Parameter(torch.zeros(()))
        self.local = nn.Sequential(nn.Linear(h, h), nn.ReLU(), nn.Linear(h, h))
        self.ln1 = nn.LayerNorm(h)
        self.ln2 = nn.LayerNorm(h)
        self.ln3 = nn.LayerNorm(h)
        self.attn = nn.MultiheadAttention(h, heads, batch_first=True)
        self.drop = nn.Dropout(0.04)
        self.ffn = nn.Sequential(
            nn.Linear(h, h * 2), nn.ReLU(), nn.Dropout(0.04), nn.Linear(h * 2, h)
        )

    def forward(self, v, e, i, j, packing):
        if len(v) == 0:
            return v
        values = F.relu(v[j] + e)
        pool = v.new_zeros(v.shape).index_add_(0, i, values)
        local = self.ln1(v + self.drop(self.local((1.0 + self.eps) * v + pool)))
        n, size, flat, inside = packing
        x = v.new_zeros((n * size, v.shape[1])).index_copy_(0, flat, v).view(n, size, -1)
        z = self.attn(x, x, x, key_padding_mask=~inside, need_weights=False)[0]
        context = self.ln2(v + self.drop(z.reshape(n * size, -1)[flat]))
        t = local + context
        return self.ln3(t + self.drop(self.ffn(t)))


class NodeContext(Network):
    def __init__(self, nx, ne, h=64, depth=2, encoder="gps", **options):
        super().__init__(nx, ne, h=h, depth=0, **options)
        self.family = encoder
        if options.get("node_skip"):
            self.inject = nn.Sequential(nn.Dropout(0.04), nn.Linear(h, h, bias=False))
            nn.init.xavier_uniform_(self.inject[1].weight, gain=0.25)
        self.gnn = nn.ModuleList([(GPS if encoder == "gps" else Attn)(h) for _ in range(depth)])

    def node_context(self, b, v, e):
        if not len(v):
            return v
        initial = v
        a, c = b["ij"].T
        i, j = torch.cat((a, c)), torch.cat((c, a))
        r = e.repeat(2, 1)
        if self.family == "gps":
            pad = padded(b["sizes"], v.device)
            for layer in self.gnn:
                v = layer(v, r, i, j, pad)
        else:
            for layer in self.gnn:
                v = layer(v, r, i, j)
        return initial + self.inject(v) if hasattr(self, "inject") else v
