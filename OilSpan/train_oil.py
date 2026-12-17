"""Re-estimate the two networks used in OilSpan from the measured-section archive.

Run training_data.py first. This script writes new fits to a separate folder.
"""

from pathlib import Path
import argparse
import hashlib
import json
import random
import time
import numpy as np
import torch
from torch.nn import functional as F
from threadpoolctl import threadpool_limits
from training_data import SOURCES, read_parts
from graph import NODE, EDGE
import model
import forest as fr
from forest import routing
from slab import build as new_form, organise, batch, sumto
from scope_net import build as new_link, decorate

XSEL = [
    "log_radius_pitch",
    "roundness",
    "occupancy",
    "elongation",
    "inradius",
    "mean_thickness",
    "width_pitch",
    "edge_contact",
    "near_oil",
    "far_oil",
    "plane_oil",
    "end",
    "truncation",
]
ESEL = [
    e for e in EDGE if e not in ["log_separation", "log_min", "overlap", "proj_rock", "proj_water"]
]


def normalization(data):
    cols = [[NODE.index(i) for i in XSEL], [EDGE.index(i) for i in ESEL]]
    stats = dict(xn=cols[0], en=cols[1], cut=None, mode="ratio")
    for k, sel in zip(["x", "e"], cols):
        a = np.concatenate([d[k] for d in data], 0)[:, sel].astype("d")
        stats[k + "m"] = a.mean(0).astype("f")
        stats[k + "s"] = np.maximum(0.04, a.std(0)).astype("f")
    return stats


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")


def sample(d, rand):
    # Draw independently with probabilities proportional to a_i a_j given distinct indices.
    a, fa, fb = d["query_cdf"]
    n = len(a)
    nn = len(rand)
    n_area = int(nn * 0.75)
    i = np.searchsorted(fa, rand[:n_area, 0])
    value = rand[:n_area, 1] * (1.0 - a[i])
    j = np.searchsorted(fb, value + np.where(value >= fb[i] - a[i], a[i], 0.0))
    ii = (rand[n_area:, 0] * n).astype(np.int32)
    jj = (rand[n_area:, 1] * (n - 1)).astype(np.int32)
    jj += jj >= ii
    q = np.column_stack([np.concatenate([i, ii]), np.concatenate([j, jj])]).astype(np.int32)
    t = fr.truth(d, q)
    return q, t


def path_loss(b, risk, tw=0.6):
    risk_cpu = risk.detach().cpu().numpy()
    row, col, blocked, _ = routing(b["idx"], risk_cpu, b["plane"], b["q"], dual="quad_target" in b)
    # No support path makes the event impossible. Such terms have a constant score.
    r = torch.as_tensor(row, dtype=torch.long, device=risk.device)
    c = torch.as_tensor(col, dtype=torch.long, device=risk.device)
    h = torch.as_tensor(blocked, dtype=risk.dtype, device=risk.device) * 60
    h = h.index_add_(0, r, risk.flatten()[c])
    allp = torch.exp(-h)
    y = b["target"]
    p = allp[: len(y)]
    brier = (p - y).square().mean()
    nll = -(y * torch.log(p + 1.0e-6) + (1 - y) * torch.log(1.0 - p + 1.0e-6)).mean()
    loss = brier + 0.18 * nll
    return loss


def estimate(b, r, form, visible):
    known = b["count"] * visible
    extra = (r * form * b["prior"]).view(-1, 2, 5).sum(1)
    mass = known + extra
    tot = sumto(mass.sum(1, keepdim=True), b["field"], b["n"])
    return mass / tot[b["field"]].clamp_min(1.0e-6)


def form_loss(b, out, c):
    r, form, visible = out
    y = b["labels"]
    true = y["h"]
    actual = true.sum(1, keepdim=True)
    weight = b["prior"]
    index = b["field"].repeat_interleave(2)
    denom = y["oil"][index].clamp_min(1.0)
    # Generalised KL for unnormalised non-negative counts, up to target-only constants.
    mass = ((r * weight - actual * r.log()) / denom).sum() / b["n"]
    ce = -((true * form.clamp_min(1.0e-8).log()) / denom).sum() / b["n"]
    vis = estimate(b, r, form, visible)
    a = sumto(vis, y["grp"], len(y["block"]))
    mat = sumto(a[:, :, None] * a[:, None, :], y["block"], b["n"])
    diff = mat - y["u"]
    err = diff.abs().sum((1, 2))
    total = diff.sum((1, 2)).abs()
    obj = c["local"] * (mass + 0.5 * ce) + c["map"] * err.mean() + c["volume"] * total.mean()
    return obj, torch.column_stack((err, total))


def pack(ds, cfg, st, query=None, supervised=False):
    b = model.pack(ds, st, cfg["device"], query, supervised)
    return decorate(ds, cfg, st, b)


@torch.inference_mode()
def forward(net, cfg, st, ds):
    net.eval()
    start = 0
    while start < len(ds):
        stop = start + 1
        cost = len(ds[start]["ij"])
        while stop < min(len(ds), start + 48) and cost + len(ds[stop]["ij"]) <= 26000:
            cost += len(ds[stop]["ij"])
            stop += 1
        part = ds[start:stop]
        b = pack(part, cfg, st)
        _, risk, logits = net(b)
        rr = risk.cpu().numpy()
        ff = logits.softmax(1).cpu().numpy()
        i = j = 0
        for d in part:
            n = len(d["ij"])
            v = len(d["a"])
            yield rr[i : i + n], ff[j : j + v]
            i += n
            j += v
        assert i == len(rr) and j == len(ff)
        start = stop


def check(net, cfg, st, ds):
    scores = []
    for d, (r, _) in zip(ds, forward(net, cfg, st, ds), strict=True):
        q = fr.queries(len(d["a"]))
        p = fr.predict(d["ij"], r, d["pos"][:, 0], q)[0]
        w = fr.pair_weights(d, q)
        err = (p - fr.truth(d, q)) ** 2
        scores.append((w @ err, err.mean(), d["key"][0] != "Oil"))
    a = np.asarray(scores)
    return float(a[:, 0].mean()), float(a[a[:, 2] > 0, 0].mean()), float(a[:, 1].mean())


def links(data, training):
    result = []
    for d in data:
        if len(d["a"]) < 2 or (training and not len(d["ij"])):
            continue
        if training:
            a = fr.area_weight(d)
            v = a * (1 - a)
            f = (v / v.sum()).cumsum()
            g = a.cumsum()
            f[-1] = g[-1] = 1.0
            d["query_cdf"] = a, f, g
        result.append(d)
    return result


def arrays(x):
    if isinstance(x, np.ndarray):
        return torch.from_numpy(x)
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, dict):
        return {k: arrays(v) for k, v in x.items()}
    if isinstance(x, (tuple, list)):
        return [arrays(v) for v in x]
    if isinstance(x, (str, int, float, bool, torch.Tensor)) or x is None:
        return x
    raise ValueError(type(x))


def save_model(dest, net, cfg, st):
    copy = arrays(dict(weights=net.state_dict(), config=cfg, stats=st))
    torch.save(copy, dest.with_suffix(".part"))
    dest.with_suffix(".part").replace(dest)


def record(dest, epoch, seed, cfg, history):
    entry = dict(
        file=dest.name, sha256=hashlib.sha256(dest.read_bytes()).hexdigest(), seed=seed, epoch=epoch
    )
    info = dest.parent / "files.json"
    previous = json.loads(info.read_text()) if info.is_file() else []
    keep = [f for f in previous if f["file"] != dest.name]
    info.write_text(json.dumps(keep + [entry], indent=2))
    dest.with_suffix(".json").write_text(
        json.dumps(dict(best=epoch, config=cfg, history=history), indent=2)
    )


def train_link(seed, tr, va, where, opt, variant=None):
    tdata, vdata = SOURCES[opt.fold]
    cfg = dict(
        hidden=64,
        vision=3,
        mode="ratio",
        depth=0,
        form="none",
        aux=0.08,
        steps=4 if opt.smoke else 20,
        warmup=3,
        batch=56,
        law="product",
        anchor="both",
        features=2,
        train=tdata,
        device=opt.device,
        lr=0.0015,
        validation=vdata,
        weight=2.5,
        local=0.08,
        qcount=192,
        triples=0,
        scope="outside",
        context="off",
    )
    if variant:
        cfg.update(variant)
    dest = where / f"link_{seed}.pt"
    seed_all(seed)
    rng = np.random.default_rng(seed)
    st = normalization(tr)
    st["vision"] = cfg["vision"]
    x = np.vstack([d["merge"] for d in tr]).astype("d")
    st["mean"] = x.mean(0).astype("f")
    st["scale"] = x.std(0).clip(0.04).astype("f")
    net = new_link(cfg, st)
    adam = torch.optim.AdamW(net.parameters(), lr=cfg["lr"], weight_decay=0.001)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(adam, cfg["steps"], eta_min=0.0001)
    best = np.inf
    history = []
    t = time.perf_counter()
    for e in range(cfg["steps"]):
        net.train()
        order = rng.permutation(len(tr))
        bs = cfg["batch"]
        staged = e >= cfg["warmup"]
        values = []
        for k in range(0, len(order), bs):
            ds = [tr[u] for u in order[k : k + bs]]
            if staged:
                rnd = rng.random((len(ds), cfg["qcount"], 2))
                labels = [sample(d, w) for d, w in zip(ds, rnd)]
            else:
                labels = None
            b = pack(ds, cfg, st, labels, True)
            adam.zero_grad(set_to_none=True)
            score, r, _ = net(b)
            cost = F.binary_cross_entropy_with_logits(score, b["local"]) * (
                cfg["local"] if staged else 1.0
            )
            if staged:
                cost = cost + cfg["weight"] * path_loss(b, r)
            cost.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            adam.step()
            values.append(cost.detach())
        schedule.step()
        avg = float(torch.stack(values).mean())
        main, post, unif = check(net, cfg, st, va)
        h = dict(epoch=e + 1, loss=avg, val=main, post=post, uniform=unif)
        if not np.isfinite([avg, main, post, unif]).all():
            raise ArithmeticError(h)
        history.append(h)
        if staged and main < best:
            chosen = e + 1
            best = main
            save_model(dest, net, cfg, st)
        print(
            f"link {seed} epoch {e + 1:2d} loss {avg:.6f} validation {main:.7f} {time.perf_counter() - t:.1f}s",
            flush=True,
        )
    record(dest, chosen, seed, cfg, history)


def train_form(seed, tr, va, where, opt, variant=None):
    tdata, vdata = SOURCES[opt.fold]
    cfg = dict(
        features="ratio",
        h=64,
        depth=1,
        input_marks=True,
        transport=False,
        style="total",
        local=1.0,
        map=0.0,
        volume=0.0,
        fixed=True,
        train=tdata,
        valid=vdata,
        batch=64,
        epochs=2 if opt.smoke else 28,
        lr=0.002,
    )
    if variant:
        cfg.update(variant)
    st = normalization(tr)
    for d in tr + va:
        d["prepared"] = organise(d, st)
    dest = where / f"form_{seed}.pt"
    seed_all(seed)
    rng = np.random.default_rng(seed)
    net = new_form(st, cfg, opt.device)
    adam = torch.optim.AdamW(net.parameters(), lr=cfg["lr"], weight_decay=0.001)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(adam, cfg["epochs"], eta_min=0.00008)
    bs = cfg["batch"]
    valid = [batch(va[j : j + bs], st, opt.device, True) for j in range(0, len(va), bs)]
    best = np.inf
    history = []
    t = time.perf_counter()
    for ep in range(cfg["epochs"]):
        net.train()
        ix = rng.permutation(len(tr))
        trainloss = []
        for j in range(0, len(ix), bs):
            ds = [tr[k] for k in ix[j : j + bs]]
            b = batch(ds, st, opt.device, True)
            adam.zero_grad(set_to_none=True)
            x = form_loss(b, net(b), cfg)[0]
            x.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            adam.step()
            trainloss.append(x.detach())
        sched.step()
        net.eval()
        with torch.no_grad():
            err = torch.cat([form_loss(b, net(b), cfg)[1] for b in valid], 0)
            m, v = err.mean(0).tolist()
        val = m + v
        h = dict(epoch=ep + 1, train=float(torch.stack(trainloss).mean()), form=m, total=v)
        if not np.isfinite(h["train"] + val):
            raise ArithmeticError(h)
        history.append(h)
        if val < best:
            best = val
            chosen = ep + 1
            save_model(dest, net, cfg, st)
        print(
            f"form {seed} epoch {ep + 1:2d} loss {h['train']:.6f} validation {val:.7f} {time.perf_counter() - t:.1f}s",
            flush=True,
        )
    record(dest, chosen, seed, cfg, history)


def main(opt):
    here = opt.work / ("sample" if opt.smoke else "prepared")
    dest = (opt.output_root or opt.work / ("sample_models" if opt.smoke else "fitted")) / opt.fold
    dest.mkdir(exist_ok=True, parents=True)
    for key in opt.models:
        for seed in opt.seeds:
            path = dest / f"{key}_{seed}.pt"
            if path.exists():
                raise FileExistsError(path)
    training, validation = [read_parts(k, here, opt.smoke) for k in SOURCES[opt.fold]]
    tr, va = links(training, True), links(validation, False)
    print(
        "Nonempty training fields",
        len(training),
        "including",
        len(tr),
        "with candidates.",
        flush=True,
    )
    for k in opt.seeds:
        if "link" in opt.models:
            train_link(k, tr, va, dest, opt)
        if "form" in opt.models:
            train_form(k, training, validation, dest, opt)


if __name__ == "__main__":
    q = argparse.ArgumentParser(description=__doc__)
    q.add_argument("--work", type=Path, default=Path("work"))
    q.add_argument(
        "--output-root",
        type=Path,
        help="Optional directory for new weights. Use a different folder for each run.",
    )
    q.add_argument(
        "--device", choices=["cuda", "cpu"], default="cuda" if torch.cuda.is_available() else "cpu"
    )
    q.add_argument("--fold", choices=list(SOURCES), default="P")
    q.add_argument("--smoke", action="store_true")
    q.add_argument("--seeds", type=int, nargs="+", default=[23, 67, 109])
    q.add_argument("--models", nargs="+", choices=["link", "form"], default=["link", "form"])
    with threadpool_limits(1):
        main(q.parse_args())
