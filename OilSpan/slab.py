"""One message graph per measured interval. All features use observed sections only."""

import numpy as np
import torch
from torch import nn
from model import block, feats


def joint_index(d):
    i, j = d["ij"].T
    z = d["pos"][:, 0]
    stay = z[i] == z[j]
    up = stay & (z[i] < (d["nz"] - 1))
    down = stay & (z[i] > 0)
    cross = ~stay
    k = np.concatenate([np.nonzero(cross)[0], np.nonzero(up)[0], np.nonzero(down)[0]]).astype("i")
    # Same-plane candidates occur once on each adjacent side.
    up_side = np.arange(len(k)) < cross.sum() + up.sum()
    a = 2 * i[k] + up_side
    b = 2 * j[k] + (up_side & stay[k])
    return a, b, k


def organise(d, stat):
    z = d["pos"][:, 0]
    val = np.stack((z > 0, z < d["nz"] - 1), 1)
    counts = d["a"].astype("f")
    prior = counts[:, None] * float(d["pitch"] - 1) * 0.5 * val
    a, b, k = joint_index(d)
    assert np.all(val.ravel()[a] & val.ravel()[b])
    assert np.all((z[a // 2] + a % 2) == (z[b // 2] + b % 2))
    x, e = feats(d, stat)
    # Minimum distance is relative to section spacing. The priors do not read labels.
    concentration = d["e"][k, 9] * 2.0 - d["e"][k, 3] * 2.0
    different = (d["e"][k, 0] == 0).astype("f")
    return x.copy(), e[k], np.stack((a, b)), concentration, different, prior


def overlap_one(d):
    from forest import components

    if "_overlap_side" not in d:
        u, v, k = joint_index(d)
        ids = components(
            2 * len(d["a"]), np.column_stack((u, v)).astype(np.int32), d["e"][k, 8] > 0.0
        )
        _, d["_overlap_side"] = np.unique(ids, return_inverse=True)
    return d["_overlap_side"]


def batch(ds, stat, device, train=False):
    seq = [d["prepared"] if "prepared" in d else organise(d, stat) for d in ds]
    x, e, j, w, diff, w0 = zip(*seq)
    sizes = np.array([len(d["a"]) for d in ds], np.int32)
    offset = sizes.cumsum() - sizes
    field = np.repeat(np.arange(len(ds)), sizes)
    ij = np.concatenate([u + 2 * v for u, v in zip(j, offset)], 1)

    def ten(a, dtype=torch.float32):
        return torch.as_tensor(a, device=device, dtype=dtype)

    raw = np.concatenate([d["a"] for d in ds])
    b = {
        "x": ten(np.concatenate(x)),
        "f": ten(np.concatenate([d["form"] for d in ds])),
        "e": ten(np.concatenate(e)),
        "ij": ten(ij, torch.long),
        "dist": ten(np.concatenate(w)),
        "cross": ten(np.concatenate(diff)),
        "prior": ten(np.vstack(w0).reshape(-1, 1)),
        "count": ten(raw[:, None]),
        "field": ten(field, torch.long),
        "n": len(ds),
    }
    if stat.get("overlap", False):
        ids = [overlap_one(d) for d in ds]
        count = np.asarray([g.max(initial=-1) + 1 for g in ids])
        b["body"] = ten(
            np.concatenate([g + off for g, off in zip(ids, count.cumsum() - count)]), torch.long
        )
        b["bodies"] = int(count.sum())
    if train:
        # The forward map makes no use of the tensors under 'labels'.
        grp = []
        win = []
        off = 0
        for k, d in enumerate(ds):
            _, idx = np.unique(d["truth"], return_inverse=True)
            grp.append(idx + off)
            c = idx.max(initial=-1) + 1
            win.extend([k] * c)
            off += c
        b["labels"] = dict(
            h=ten(np.vstack([d["charge"] for d in ds]).reshape(-1, 5)),
            u=ten(np.stack([d["marked"] for d in ds])),
            oil=ten([[d["volOil"]] for d in ds]),
            grp=ten(np.concatenate(grp), torch.long),
            block=ten(win, torch.long),
        )
    return b


def sumto(x, i, n):
    return x.new_zeros((n, *x.shape[1:])).index_add_(0, i, x)


def norm(x):
    return x / x.sum(1, keepdim=True).clamp_min(1.0e-8)


class Convolution(nn.Module):
    def __init__(self, h, style="total"):
        super().__init__()
        self.style = style
        self.message = block(h * 3, h, h * 2, 0.025)
        self.update = block(h * 2, h, h * 2, 0.025)
        self.norm = nn.LayerNorm(h)
        if style == "attention":
            self.score = nn.Linear(h, 1, bias=False)

    def forward(self, v, r, i, j):
        if self.style == "self":
            msg = self.message(torch.cat([v, v, torch.zeros_like(v)], 1))
            return self.norm(v + self.update(torch.cat((v, msg), 1)))
        msg = self.message(torch.cat([v[i], v[j], r], 1))
        if self.style == "attention":
            a = self.score(msg).clamp(-6, 6).exp()
            w = a / sumto(a, i, len(v))[i].clamp_min(1.0e-8)
            agg = sumto(msg * w, i, len(v))
        else:
            agg = torch.asinh(sumto(msg, i, len(v)))
        return self.norm(v + self.update(torch.cat((v, agg), 1)))


class Allocation(nn.Module):
    def __init__(
        self,
        nx,
        ne,
        h=64,
        depth=2,
        input_marks=True,
        transport=True,
        style="total",
        fixed=False,
        **kwargs,
    ):
        super().__init__()
        self.input_marks = input_marks
        self.fixed = fixed
        self.pool = kwargs.get("pool", False)
        self.transport = transport and input_marks
        self.encoder = block(nx + 5, h, h)
        if depth:
            self.side = block(ne, h, h)
        self.layers = nn.ModuleList([Convolution(h, style) for _ in range(depth)])
        if self.transport and depth:
            self.mixing = block(3 * h, 1, h)
        self.readout = block(h, (9 if self.transport else 6) - int(self.fixed), 2 * h, 0.04)

    def forward(self, b):
        f = b["f"] if self.input_marks else torch.zeros_like(b["f"])
        v = self.encoder(torch.cat((b["x"], f), 1)).repeat_interleave(2, 0)
        g = f.repeat_interleave(2, 0)
        a, c = b["ij"]
        i = torch.cat((a, c))
        j = torch.cat((c, a))
        if len(self.layers):
            r = self.side(b["e"]).repeat(2, 1)
        for layer in self.layers:
            v = layer(v, r, i, j)
        if self.pool:
            wt = b["count"].repeat_interleave(2, 0)
            agg = sumto(wt * v, b["body"], b["bodies"])
            vol = sumto(wt, b["body"], b["bodies"])
            v = (agg / vol.clamp_min(1.0))[b["body"]]
        o = self.readout(v)
        form = o[:, :5].softmax(1)
        if self.transport:
            if len(self.layers):
                score = self.mixing(torch.cat([v[i], v[j], r], 1)).flatten() + b["dist"].repeat(2)
                w = (score.clamp(-12, 12).exp() * b["cross"].repeat(2))[:, None]
                n = sumto(w * g[j], i, len(f) * 2)
                donor = torch.where(n.sum(1, keepdim=True) > 0.0, norm(n), g)
            else:
                donor = g
            mixture_probability = o[:, 5:8].softmax(1)
            form = (
                mixture_probability[:, 0:1] * g
                + mixture_probability[:, 1:2] * donor
                + mixture_probability[:, 2:3] * form
            )
        amount = (
            torch.ones_like(o[:, 0:1])
            if self.fixed
            else torch.exp(4.0 * torch.tanh(o[:, -1:] / 4.0))
        )
        visible = f if self.input_marks else form.reshape(-1, 2, 5).mean(1)
        return amount, form, visible


def build(stat, c, device):
    return Allocation(
        len(stat["xn"]),
        len(stat["en"]) + (0 if stat.get("cut") is None else len(stat["cut"][0])),
        **c,
    ).to(device)
