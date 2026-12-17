"""Section graph encoders and random-forest likelihood."""

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F


def feats(d, stat):
    x = np.clip((d["x"][:, stat["xn"]] - stat["xm"]) / stat["xs"], -4, 4)
    e = np.clip((d["e"][:, stat["en"]] - stat["em"]) / stat["es"], -4, 4)
    return x, e


def pack(ds, stat, device, query=None, supervised=False):
    sizes = np.array([len(d["a"]) for d in ds], np.int32)
    base = np.cumsum(sizes, dtype=np.int32) - sizes
    idx = np.concatenate([d["ij"] + b for d, b in zip(ds, base)])
    plane = np.concatenate([d["pos"][:, 0] for d in ds]).astype("i")
    # A shared risk is reused only inside one connected query, hence one window.
    ref = np.concatenate([d["form"] for d in ds])
    xx, ee = zip(*(feats(d, stat) for d in ds))
    train_labels = supervised and all(("truth" in d and "local" in d) for d in ds)

    def tens(x, dtype=torch.float32):
        return torch.as_tensor(x, dtype=dtype, device=device)

    src = np.concatenate([d["e"] for d in ds])
    ov = src[:, 8]
    if stat.get("mode") in ("ratio", "ricut", "rays", "wetnorm", "wetplain", "rthroat"):
        ss = np.repeat([d["pitch"] for d in ds], [len(d["e"]) for d in ds])
        ov = np.log1p(np.expm1(ov) * (8.0 / ss) ** 2)
    out = dict(
        sizes=sizes,
        x=tens(np.concatenate(xx)),
        e=tens(np.concatenate(ee)),
        ij=tens(idx, torch.long),
        idx=idx,
        shift=tens(np.where(ov > 0, 2.0 + 0.8 * ov, -1.0 - 2.0 * src[:, 3])),
        z=tens(plane, torch.long),
        plane=plane,
        form=tens(ref),
    )
    if train_labels:
        out["gt"] = tens(
            np.concatenate([(d["truth"][d["ij"][:, 0]] == d["truth"][d["ij"][:, 1]]) for d in ds])
        )
        out["local"] = tens(np.concatenate([d["local"] for d in ds]))
    if stat.get("vision", 0):
        vs = stat["vision"]
        view = "_tex" if vs & 4 else "_patch"
        if vs & 1:
            a = tens(np.concatenate([d["node" + view] for d in ds]), torch.uint8)
            out["npix"] = a if vs & 8 else a & (7 if vs & 4 else 3)
        if vs & 2:
            a = tens(np.concatenate([d["edge" + view] for d in ds]), torch.uint8)
            if vs & 8:
                marks = tens(np.concatenate([d["marks_tex"] for d in ds]), torch.int16)
                a = a.to(torch.int16) + 256 * marks
            out["epix"] = a
    if stat.get("cut") is not None:
        nc = np.array([d["cnum"] for d in ds], np.int32)
        coff = np.cumsum(nc, dtype=np.int32) - nc
        out["ckey"] = tens(np.concatenate([d["ckey"] + a for d, a in zip(ds, coff)]), torch.long)
        out["cnum"] = int(nc.sum())
    if query is not None:
        out["q"] = np.concatenate([q + b for (q, _), b in zip(query, base)])
        out["target"] = tens(np.concatenate([t for q, t in query]))
    return out


def block(ni, no, h, drop=0.0):
    return nn.Sequential(nn.Linear(ni, h), nn.SiLU(), nn.Dropout(drop), nn.Linear(h, no))


class Exchange(nn.Module):
    """Pool competitor and continuation messages separately. No global coordinates."""

    def __init__(self, h, style="direction"):
        super().__init__()
        self.style = style
        self.msg = block(h * 2, h, h)
        self.out = block(h * (4 if style == "direction" else 2), h, h * 2, 0.04)
        self.norm = nn.LayerNorm(h)

    def forward(self, v, r, i, j, z):
        # directed message to endpoint i from node j
        msg = self.msg(torch.cat((r, v[j]), 1))
        if self.style == "direction":
            col = i * 3 + z[j] - z[i] + 1
            pooled = msg.new_zeros((len(v) * 3, r.size(-1))).index_add_(0, col, msg)
            found = pooled[col] - msg
            others = pooled[i * 3 + z[i] - z[j] + 1]
            same = pooled[i * 3 + 1]
            flat = (z[i] == z[j])[:, None]
            # Within-plane proposal has no forward sign. Sum both axial directions instead.
            others = torch.where(flat, pooled[i * 3] + pooled[i * 3 + 2], others)
            same = torch.where(flat, torch.abs(pooled[i * 3] - pooled[i * 3 + 2]), same)
            m = torch.cat((r, torch.asinh(found), torch.asinh(others), torch.asinh(same)), 1)
        else:

            def pool(m):
                return m.new_zeros(v.shape).index_add_(0, i, m)

            agg = pool(msg)
            cnt = torch.bincount(i, minlength=len(v)).clamp_min(1)
            m = torch.cat((r, (agg / cnt[:, None])[i]), -1)
        return self.norm(r + self.out(m))


class CropEncoder(nn.Module):
    """Small CNN over 24-pixel silhouettes or aligned edge neighbourhoods."""

    def __init__(self, bits, h, marks=False):
        super().__init__()
        self.bits = bits
        self.marks = marks
        self.register_buffer(
            "mask", (2 ** torch.arange(bits, dtype=torch.uint8))[None, None, None, :]
        )
        channels = bits
        if self.marks:
            self.register_buffer("classes", torch.arange(1, 6, dtype=torch.int16))
            channels += 5 if bits == 3 else 10
        self.body = nn.Sequential(
            nn.Conv2d(channels, 16, 4, 2, 1, bias=False),
            nn.BatchNorm2d(16),
            nn.SiLU(),
            nn.Conv2d(16, 24, 3, 2, 1, bias=False),
            nn.BatchNorm2d(24),
            nn.SiLU(),
            nn.Conv2d(24, 32, 3, 2, 1, bias=False),
            nn.BatchNorm2d(32),
            nn.SiLU(),
            nn.Flatten(),
            nn.Linear(32 * 3 * 3, h),
        )
        self.body.to(memory_format=torch.channels_last)

    def forward(self, x):
        if self.training:
            import random

            if random.random() < 0.5:
                x = x.flip((1,))
            if self.bits <= 3:
                if random.random() < 0.5:
                    x = x.flip((2,))
                if random.random() < 0.5:
                    x = x.transpose(1, 2).contiguous()
        z = x[:, :, :, None]
        t = (z & self.mask) > 0
        if self.marks:
            extra = (
                [((z >> 3) == self.classes)]
                if self.bits == 3
                else [((z >> 8) & 7) == self.classes, (z >> 11) == self.classes]
            )
            t = torch.cat([t, *extra], 3)
        t = t.float().permute(0, 3, 1, 2)
        with torch.autocast(
            device_type=t.device.type,
            dtype=torch.bfloat16,
            enabled=t.is_cuda and not getattr(self, "full_eval", False),
        ):
            feat = self.body(t)
        return feat.float()


class Network(nn.Module):
    def __init__(
        self, nx, ne, h=64, depth=2, style="direction", form="learned", combine="shared", **kwargs
    ):
        super().__init__()
        self.form = form
        self.prior = kwargs.get("prior", 0)
        self.combine = combine
        self.vision = kwargs.get("vision", 0)
        if self.vision & 1:
            self.island = CropEncoder(3 if self.vision & 4 else 2, h, bool(self.vision & 8))
        if self.vision & 2:
            self.contact = CropEncoder(8 if self.vision & 4 else 6, h, bool(self.vision & 8))
        self.node = block(nx, h, h)
        self.fhead = block(h, 5, h)
        self.fmix = nn.Linear(5, h, bias=False)
        self.edge = block(ne, h, h)
        self.merge = nn.Sequential(block(h * 3, h, 2 * h), nn.LayerNorm(h))
        self.layers = nn.ModuleList([Exchange(h, style) for _ in range(depth)])
        self.skip = kwargs.get("skip", 0)
        if self.skip:
            self.support = block(h, h, h)
            self.cread = block(2 * h, h, h, 0.03)
            self.cnorm = nn.LayerNorm(h)
        self.head = block(2 * h, 6, h, 0.03)
        if kwargs.get("clearance", 0):
            self.span = block(2 * h, 2, h, 0.03)

    def intervals(self, b, score, first, second):
        # Perturbation losses are auxiliary. No perturbed volume at inference.
        if self.training and hasattr(self, "span"):
            x = self.span(torch.cat([first + second, torch.abs(first - second)], 1))
            delta = F.softplus(x.float())
            b["span_logits"] = torch.stack([score - delta[:, 0], score + delta[:, 1]], 1)

    def embed(self, b):
        v = self.node(b["x"])
        if self.vision & 1:
            v = v + self.island(b["npix"])
        forms = self.fhead(v)
        if self.form == "oracle":
            v = v + self.fmix(b["form"])
        elif self.form in ("learned", "shuffle", "latent"):
            v = v + self.fmix(forms.softmax(1))
        e = self.edge(b["e"])
        if self.vision & 2:
            e = e + self.contact(b["epix"])
        if hasattr(self, "node_context"):
            v = self.node_context(b, v, e)
        f, g = b["ij"].T
        i, j = torch.cat((f, g)), torch.cat((g, f))
        r = self.merge(torch.cat((e.repeat(2, 1), v[i], v[j]), 1))
        for layer in self.layers:
            r = layer(v, r, i, j, b["z"])
        if self.skip:
            a, c = r.chunk(2, 0)
            inv = b["ckey"]
            msg = self.support(0.5 * (a + c))
            context = msg.new_zeros((b["cnum"], msg.size(-1))).index_add_(0, inv, msg)
            ctx = torch.asinh(context[inv] - msg).repeat(2, 1)
            r = self.cnorm(r + self.cread(torch.cat((r, ctx), 1)))
        a, c = r.chunk(2, 0)
        return v, a, c, forms

    def forward(self, b):
        v, a, c, forms = self.embed(b)
        out = self.head(torch.cat((torch.cat((a, c), 1), torch.cat((c, a), 1)), 0)).float()
        forward_scores, r = out.chunk(2, 0)
        v = (forward_scores + r) * 0.5
        score = v[:, 0] + self.prior * b["shift"]
        self.intervals(b, score, a, c)
        # Four source families: individual link, window, axial band, and shared islands.
        # Last hazard is represented once per endpoint to preserve permutation equivariance.
        allocation = torch.cat(
            (
                v[:, 1:4],
                (forward_scores[:, 4:5] + r[:, 5:6]) * 0.5,
                (r[:, 4:5] + forward_scores[:, 5:6]) * 0.5,
            ),
            1,
        )
        if self.combine in ("min", "product"):
            allocation = score.new_zeros((len(score), 5))
            allocation[:, int(self.combine == "min")] = 1.0
        elif self.combine == "fixed":
            allocation = score.new_full((len(score), 5), 0.2)
        elif self.combine == "simple":
            allocation = F.pad(allocation[:, :2].softmax(1), (0, 3))
        else:
            allocation = allocation.softmax(1)
        risk = F.softplus(-score[:, None]) * allocation
        return score, risk, forms
