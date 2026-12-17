"""Independent GATv2 and GPS baselines for single-field or lateral estimation.

Train after preparing the original fields with training_data.py. Only 2D shape
measurements, section positions and optionally observed form labels are inputs.
The graph, pooling, predictions and training losses belong to these baselines.
"""

from pathlib import Path
import time
import json
import argparse
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from threadpoolctl import threadpool_limits
import torch_geometric
from torch_geometric.nn import GATv2Conv, GPSConv, GINEConv
from torch_geometric.utils import scatter
from training_data import read_parts, SOURCES
from replay_trees import features, J, K

SEEDS = [23, 67, 109]
GEN = ["gat", "gps"]

SHAPE = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 15, 18, 21, 22, 24, 25, 26]


def inputs(d, marked=True):
    n = len(d["a"])
    z, y, x = d["pos"].T
    area = d["a"].astype(np.float64)
    scale = float(d["pitch"])
    w = area * np.where((z == 0) | (z == d["nz"] - 1), 0.5, 1.0)
    w /= w.sum()
    tags = d["form"] if marked else np.zeros((n, 5), np.float32)
    node = np.c_[
        d["x"][:, SHAPE], z / (d["nz"] - 1), y / d["width"], x / d["width"], np.log(w), tags
    ].astype("f")
    pos = np.stack([z, y / scale, x / scale], axis=1)
    # Independently build a spatial k-nearest graph, adding direct projection overlaps.
    # A stored nonzero Dice value has required an observed overlap, hence distance zero.
    dice = np.zeros((n, n), "f")
    j, k = d["ij"].T
    dice[j, k] = dice[k, j] = d["e"][:, 9]
    ds = np.square(pos[:, None] - pos[None, :]).sum(-1)
    count = min(n, 13)
    nb = ds.argsort(axis=1, kind="stable")[:, :count]
    edge = dice > 0
    edge[np.arange(n)[:, None], nb] = True
    edge = edge | edge.T
    np.fill_diagonal(edge, False)
    u, v = np.where(edge)
    geom = np.c_[
        np.abs(pos[u] - pos[v]),
        np.log1p(np.sqrt(ds[u, v])),
        dice[u, v],
        abs(np.log(area[u] / area[v])),
        (z[u] == z[v]),
    ].astype("f")
    return dict(
        x=node,
        e=geom,
        ij=np.stack([u, v], axis=0),
        w=w.astype("f"),
        pos=pos,
        area=area.astype("f"),
        tags=tags,
        dice=dice,
    )


def queries(d, f):
    i, j = np.triu_indices(len(f["w"]), 1)
    a = f["w"].astype("d")
    pr = a[i] * a[j]
    pr /= max(pr.sum(), 1.0e-30)
    pt = f["pos"]
    diff = np.abs(pt[i] - pt[j])
    r = np.sqrt(f["area"] / np.pi) / float(d["pitch"])
    dist = np.sqrt(np.sum(diff[:, 1:] ** 2, axis=1))
    fea = np.c_[
        diff[:, 0],
        np.log1p(diff[:, 1:]),
        np.log1p(dist),
        np.log1p(dist / (r[i] + r[j])),
        f["dice"][i, j],
        np.abs(np.log(r[i] / r[j])),
        np.sqrt(pr),
    ].astype("f")
    return dict(
        q=np.stack([i, j], axis=1).astype("i"),
        z=fea,
        pr=pr.astype("f"),
        cdf=pr.cumsum(),
        label=(d["truth"][i] == d["truth"][j]).astype("f"),
    )


def encode(ds, marked, lateral):
    if lateral and not marked:
        raise ValueError("Lateral inputs require form labels.")
    rows = []
    for d in ds:
        f = inputs(d, marked)
        f.update(queries(d, f))
        f["response"] = np.asarray(d["marked"] if marked else np.zeros((5, 5)), dtype="f")
        del f["dice"], f["area"], f["pos"]
        rows.append(f)
    if lateral:
        counts = []
        density = []
        groups = {}
        for i, d in enumerate(ds):
            z = d["pos"][:, 0]
            a = d["a"].astype(float) * np.where((z == 0) | (z == d["nz"] - 1), 0.5, 1.0)
            counts.append((a @ d["form"]) * float(d["pitch"] - 1))
            density.append(a.sum() / ((d["nz"] - 1) * d["width"] ** 2))
            k = d["key"]
            groups.setdefault((k[0], int(k[1]), int(d["nz"]), int(d["pitch"])), []).append(i)
        c = np.stack(counts)
        density = np.array(density)
        freq = c / c.sum(1, keepdims=True)
        desc = np.zeros((len(ds), 22))
        for ids in groups.values():
            valid = [j for j in ids if len(ds[j]["a"]) >= 2]
            if not valid:
                continue
            p = c[valid].sum(0) / c[valid].sum()
            desc[ids, :5] = p
            desc[ids, 5:10] = freq[valid].std(0)
            desc[ids, 10:15] = freq[ids] - p
            desc[ids, 15:20] = np.log((freq[ids] + 1.0e-3) / (p + 1.0e-3))
            desc[ids, 20:] = [density[valid].mean(), density[valid].std()]
        for f, d, local in zip(rows, ds, desc, strict=True):
            _, near = features(d)
            h = np.zeros((5, 5), "f")
            h[J, K] = near
            h[K, J] = near
            f["near"] = h
            f["obs"] = np.r_[local, near].astype("f")
    return rows


def normal(data):
    stats = {}
    for key in ["x", "e", "z"]:
        n = sum(len(f[key]) for f in data)
        m = sum(f[key].sum(0, dtype="d") for f in data) / n
        s = sum((f[key] ** 2).sum(0, dtype="d") for f in data) / n - m * m
        stats[key] = [m.tolist(), np.sqrt(np.maximum(s, 0.04**2)).tolist()]
    if "obs" in data[0]:
        d = np.stack([f["obs"] for f in data])
        stats["obs"] = [d.mean(0).tolist(), np.maximum(0.01, d.std(0)).tolist()]
    return stats


def apply(data, stats):
    for f in data:
        for key in stats:
            m, s = np.array(stats[key], "f")
            f[key] = np.clip((f[key] - m) / s, -5, 5)
    return data


def pack(data, dev, rng=None):
    sizes = np.array([len(f["x"]) for f in data])
    nb = len(sizes)
    start = np.cumsum(sizes) - sizes

    def cat(key):
        return np.concatenate([f[key] for f in data], axis=0)

    ask = []
    z = []
    label = []
    weights = []
    idx = []
    for i, (o, f) in enumerate(zip(start, data)):
        if len(f["pr"]) == 0:
            continue
        if rng is not None and len(f["pr"]) > 384:
            # 384 draws with replacement from area-product distribution.
            which = np.searchsorted(f["cdf"], rng.random(384)).clip(max=len(f["pr"]) - 1)
            w = np.full(384, 1 / 384, "f")
        else:
            which = slice(None)
            w = f["pr"]
        ask.append(f["q"][which] + o)
        z.append(f["z"][which])
        label.append(f["label"][which])
        weights.append(w)
        idx.append(np.full(len(w), i))
    if not ask:
        ask = [np.zeros((0, 2), np.int64)]
        idx = [np.zeros(0, np.int64)]
        z = [np.zeros((0, 8), "f")]
        label = weights = [np.zeros(0, "f")]
    index = np.concatenate([f["ij"] + o for o, f in zip(start, data)], axis=1)
    t = {
        "x": cat("x"),
        "e": cat("e"),
        "i": index,
        "g": np.repeat(np.arange(nb), sizes),
        "w": cat("w"),
        "y": np.stack([f["response"] for f in data]),
        "tags": cat("tags"),
        "q": np.concatenate(ask),
        "z": np.concatenate(z),
        "a": np.concatenate(weights),
        "t": np.concatenate(label),
        "batch": np.concatenate(idx),
    }
    if "obs" in data[0]:
        t["obs"] = np.stack([f["obs"] for f in data])
        t["near"] = np.stack([f["near"] for f in data])
    return {k: torch.as_tensor(v, device=dev) for k, v in t.items()}


def hidden(d, k, out, drop=0.05):
    return nn.Sequential(nn.Linear(d, k), nn.SiLU(), nn.Dropout(drop), nn.Linear(k, out))


class Direct(nn.Module):
    def __init__(self, kind, h=80, lateral=False):
        super().__init__()
        self.kind = kind
        self.node = hidden(len(SHAPE) + 9, h, h)
        self.edge = hidden(7, h, h)
        if kind == "gat":
            self.layers = nn.ModuleList(
                [GATv2Conv(h, h // 4, heads=4, edge_dim=h, dropout=0.05) for _ in range(3)]
            )
            self.norms = nn.ModuleList([nn.LayerNorm(h) for _ in self.layers])
        elif kind == "gps":
            self.layers = nn.ModuleList(
                [
                    GPSConv(h, GINEConv(hidden(h, h, h), train_eps=True), heads=4, dropout=0.05)
                    for _ in range(3)
                ]
            )
        else:
            raise ValueError(kind)
        self.lateral = lateral
        self.fuse = hidden(3 * h + 5 + 37 * int(lateral), 2 * h, h)
        self.matrix = hidden(h, 2 * h, 26)
        self.pair = nn.Sequential(
            nn.Linear(h * 3 + 8, 128),
            nn.SiLU(),
            nn.Dropout(0.05),
            nn.Linear(128, 64),
            nn.SiLU(),
            nn.Linear(64, 1),
        )

    def forward(self, b, marked=True):
        x = self.node(b["x"])
        e = self.edge(b["e"])
        g = b["g"]
        idx = b["i"]
        nb = b["size"] if "size" in b else len(b["y"])
        for k, conv in enumerate(self.layers):
            if self.kind == "gat":
                x = self.norms[k](x + F.elu(conv(x, idx, edge_attr=e)))
            else:
                x = conv(x, idx, batch=g, edge_attr=e)

        def pool(h, reduce="sum"):
            return scatter(h, g, dim=0, dim_size=nb, reduce=reduce)

        w = b["w"][:, None]
        freq = pool(b["tags"] * w)
        inputs = [pool(x * w), pool(x, "mean"), pool(x, "max"), freq]
        if self.lateral:
            inputs.append(b["obs"])
        graph = self.fuse(torch.cat(inputs, dim=1))
        u = None
        if marked:
            raw = self.matrix(graph)
            logit = raw[:, :25].reshape(nb, 5, 5)
            # Start from the product of the observed form frequencies; learn all cell offsets.
            logf = (freq + 0.01).log()
            z = 0.5 * (logit + logit.transpose(1, 2))
            total = raw[:, 25:]
            if self.lateral:
                z = z + (b["near"] + 0.001).log()
                total = total + torch.logit(b["near"].sum((1, 2)).reshape(-1, 1), eps=0.001)
            else:
                z = z + logf[:, :, None] + logf[:, None, :]
            u = (torch.softmax(z.reshape(nb, 25), dim=1) * total.sigmoid()).reshape(nb, 5, 5)
        a, c = b["q"].T
        h = torch.cat([x[a] + x[c], (x[a] - x[c]).abs(), graph[b["batch"]], b["z"]], dim=1)
        return self.pair(h).flatten(), u


def error(result, b, marked, train=False):
    p, u = result
    err = (p.sigmoid() - b["t"]).square()
    if train:
        err = err + 0.1 * F.binary_cross_entropy_with_logits(p, b["t"], reduction="none")
    s = scatter(b["a"] * err, b["batch"], dim_size=len(b["y"]), dim=0, reduce="sum")
    loss_u = (u - b["y"]).abs().sum((1, 2)) if marked else s * 0
    return torch.stack((s, loss_u), dim=1)


def batches(data, bs, rng):
    if rng is None:
        return [data[j : j + bs] for j in range(0, len(data), bs)]
    order = rng.permutation(len(data))
    # Bucket by graph size before attention to limit padding.
    buckets = []
    for j in range(0, len(data), bs * 12):
        group = sorted([data[i] for i in order[j : j + bs * 12]], key=lambda f: len(f["x"]))
        buckets.extend([group[k : k + bs] for k in range(0, len(group), bs)])
    rng.shuffle(buckets)
    return buckets


def fit(src, val, norm, kind, seed, args):
    device = args.device
    marked = not args.binary
    lateral = getattr(args, "lateral", False)
    path = args.output_root / (
        kind
        + ("_lateral" if lateral else "_binary" if args.binary else "_forms")
        + f"_{args.fold}_{seed}"
    )
    if path.with_suffix(".json").is_file() and not args.smoke:
        raise FileExistsError(path)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = Direct(kind, lateral=lateral).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=0.002, weight_decay=0.001)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs, eta_min=0.00008)
    meta = dict(
        kind=kind,
        seed=seed,
        source=args.train,
        valid=args.valid,
        params=sum(p.numel() for p in net.parameters()),
        pyg=torch_geometric.__version__,
        epochs=args.epochs,
        batch=args.batch,
        normalisation=norm,
        history=[],
        best={},
    )
    best = [1.0e6, 1.0e6]
    if not args.smoke:
        args.output_root.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    for epoch in range(args.epochs):
        net.train()
        loss = []
        for data in batches(src, args.batch, rng):
            b = pack(data, device, rng)
            opt.zero_grad(set_to_none=True)
            v = error(net(b, marked), b, marked, train=True).mean(0)
            (v[0] + v[1]).backward()
            nn.utils.clip_grad_norm_(net.parameters(), 2.0, error_if_nonfinite=True)
            opt.step()
            loss.append(v.detach())
        sched.step()
        net.eval()
        with torch.no_grad():
            rows = []
            for j, sub in enumerate(val):
                out = []
                for data in batches(sub, 8, None):
                    b = pack(data, device)
                    out.append(error(net(b, marked), b, marked))
                rows.append(torch.cat(out).mean(0))
            metric = torch.stack(rows).mean(0).tolist()
        assert np.isfinite(metric).all()
        meta["history"].append(dict(train=torch.stack(loss).mean(0).tolist(), valid=metric))
        for q, t in enumerate(["B", "U"] if marked else ["B"]):
            if metric[q] < best[q]:
                meta["best"][t] = epoch + 1
                best[q] = metric[q]
                if not args.smoke:
                    tmp = path.with_suffix(".part")
                    torch.save(net.state_dict(), tmp)
                    tmp.replace(path.parent / (path.name + "_" + t + ".pt"))
        print(
            path.name,
            epoch + 1,
            *(round(v, 6) for v in metric),
            meta["best"],
            round(time.perf_counter() - start, 1),
            flush=True,
        )
    if not args.smoke:
        path.with_suffix(".json").write_text(json.dumps(meta, indent=2))


def main(o):
    folder = o.work / ("sample" if o.smoke else "prepared")
    tr, valid = SOURCES[o.fold]
    o.train = tr.split(",")
    o.valid = valid.split(",")
    if o.smoke:
        o.epochs = 2

    def read(part):
        return encode(read_parts(part, folder, o.smoke), not o.binary, o.lateral)

    train = [f for k in o.train for f in read(k)]
    norm = normal(train)
    apply(train, norm)
    val = [apply([f for f in read(k) if len(f["w"]) >= 2], norm) for k in o.valid]
    print("training", len(train), "validation", [len(k) for k in val], flush=True)
    for seed in o.seeds:
        for kind in o.models:
            fit(train, val, norm, kind, seed, o)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", type=Path, default=Path("work"))
    p.add_argument("--output-root", type=Path)
    p.add_argument("--fold", default="P", choices=list(SOURCES))
    p.add_argument("--models", nargs="+", choices=GEN, default=GEN)
    p.add_argument("--device", default="cuda")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--binary", action="store_true")
    mode.add_argument("--lateral", action="store_true")
    p.add_argument("--batch", type=int, default=56)
    p.add_argument("--epochs", type=int, default=28)
    p.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    p.add_argument("--smoke", action="store_true")
    opt = p.parse_args()
    opt.output_root = opt.output_root or opt.work / "graph_controls"
    torch.set_num_threads(2)
    with threadpool_limits(1):
        main(opt)
