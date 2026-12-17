"""Fit the volume controls from the same label archive and visibility split as OilSpan."""

import argparse
import json
import random
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from threadpoolctl import threadpool_limits
from training_data import SOURCES, read_table, group_arrays
from volume_models import Residual, MarkNet, channels
from maximin_loss import penalty

MAIN = ["WI", "NPI-006", "NPI-012", "Oil"]


def input_bank(archive, work, fold):
    table = read_table()
    samples = work / "sections"
    parts = [p for group in SOURCES[fold] for p in group.split(",")]
    names = {r.stack for p in parts for r in table[p]}
    group_arrays(archive, names, samples)
    arrays = {g: np.load(samples / f"{g}.npy", mmap_mode="r", allow_pickle=False) for g in names}
    origin = {g: json.loads((samples / f"{g}.json").read_text())["start"] for g in names}
    bank = {}
    if fold != "P":
        for p in parts:
            assert p.startswith("fo")
            block = []
            for row in table[p]:
                z, y, x = origin[row.stack]
                block.append(
                    (
                        row.stack,
                        row.section0 - z,
                        row.row0 - y,
                        row.col0 - x,
                        row.width,
                        row.depth - 1,
                    )
                )
            bank[p[2:]] = block
    return arrays, bank


def sample_key(rng, bank, valid):
    sites = [g[0] for g in bank if g.endswith("t")]
    site = str(rng.choice(sites))
    items = bank[site + ("v" if valid else "t")]
    return items[int(rng.integers(len(items)))]


def batch(rng, bank, arrays, train, fold):
    w = 96
    if fold != "P":
        # Draw the exact training crops used by the binary comparison, retaining the marks.
        keys = [sample_key(rng, bank, not train) for _ in range(2)]
        limit = min(k[-1] for k in keys)
        layouts = [
            (4, 8),
            (8, 8),
            (8, 4),
            (16, 4),
            (16, 2),
            (8, 4),
            (8, 4),
            (16, 4),
            (5, 4),
            (6, 4),
            (7, 4),
            (9, 4),
            (10, 4),
            (12, 4),
            (14, 4),
            (20, 2),
            (24, 2),
            (16, 4),
            (32, 2),
        ]
        choices = [a for a in layouts if a[0] * a[1] <= limit]
        if choices:
            s, k = choices[int(rng.integers(len(choices)))]
        elif limit >= 16:
            s, k = 4, 4
        elif limit >= 8:
            s, k = 4, 2
        else:
            raise ValueError(limit)
        depth = s * k + 1
        ids = [(*key, s) for key in keys]
    else:
        # Same crop and spacing distribution as the unmarked image model.
        v = [MAIN[int(rng.integers(4))] for i in range(2)]
        layouts = [
            (4, 8),
            (8, 8),
            (8, 4),
            (16, 4),
            (16, 2),
            (8, 4),
            (8, 4),
            (16, 4),
            (5, 4),
            (6, 4),
            (7, 4),
            (9, 4),
            (10, 4),
            (12, 4),
            (14, 4),
            (20, 2),
            (24, 2),
        ]
        s, k = layouts[int(rng.integers(len(layouts)))]
        depth = s * k + 1
        ids = [(g, 0 if train else 494, 0, 0, 640, 461 if train else 98, s) for g in v]
    t = []
    for g, z, y, x, size, length, u in ids:
        a = int(rng.integers(length + 2 - depth)) + z
        b = int(rng.integers(size + 1 - w)) + y
        c = int(rng.integers(size + 1 - w)) + x
        field = arrays[g][a : a + depth, b : b + w, c : c + w]
        if train:
            for i in range(3):
                if rng.random() < 0.5:
                    field = np.flip(field, i)
            if rng.random() < 0.5:
                field = field.swapaxes(1, 2)
        t.append(field)
    return np.stack(t), s


def criteria(net, volume, s, device, extra_loss=None):
    planes = channels(volume[:, ::s], s, device)
    y = torch.as_tensor(volume, device=device)
    keep = 1.0 - planes[:, 6]
    with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=device == "cuda"):
        u, t = net(planes)
    oil = (y >= 3).float()
    bce = (keep * F.binary_cross_entropy_with_logits(u, oil, reduction="none")).sum() / keep.sum()
    v = u.sigmoid()
    dice = 1.0 - (2.0 * (keep * oil * v).sum() + 1.0) / ((keep * (oil + v)).sum() + 1.0)
    target = (y.long() - 3).clamp_min(0)
    ce = (F.cross_entropy(t, target, reduction="none") * oil * keep).sum() / (
        oil * keep
    ).sum().clamp_min(1.0)
    loss = bce + 0.25 * dice + 0.1 * ce
    return loss if extra_loss is None else loss + extra_loss(u, volume, s)


def fit(o, seed, arrays, bank, workers):
    random.seed(seed)
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)
    net = (Residual() if o.model == "resunet" else MarkNet()).to(
        o.device, memory_format=torch.channels_last_3d
    )
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.0015, weight_decay=0.0002)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, 22, 0.00005)

    def extra(logit, x, pitch):
        return 0.5 * penalty(logit, x >= 3, pitch, workers)

    def loss(rng, train):
        x, s = batch(rng, bank, arrays, train, o.fold)
        return criteria(net, x, s, o.device, extra if o.model == "maximin" else None)

    out = (o.output_root or o.work / ("volume_sample" if o.smoke else "volume_fitted")) / o.fold
    out.mkdir(exist_ok=True, parents=True)
    dest = out / f"{o.model}_{seed}.pt"
    if dest.exists():
        raise FileExistsError(dest)
    best = np.inf
    start = time.perf_counter()
    history = []
    for ep in range(1 if o.smoke else 22):
        net.train()
        losses = []
        for j in range(2 if o.smoke else 100):
            optimizer.zero_grad(set_to_none=True)
            cur = loss(rng, True)
            cur.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 4.0, error_if_nonfinite=True)
            optimizer.step()
            losses.append(cur.detach())
        schedule.step()
        net.eval()
        with torch.inference_mode():
            v = np.random.default_rng(6953)
            val = torch.stack([loss(v, False) for _ in range(2 if o.smoke else 18)]).mean().item()
        avg = torch.stack(losses).mean().item()
        if not np.isfinite(val + avg):
            raise FloatingPointError
        if val < best:
            best = val
            chosen = ep + 1
            torch.save(net.state_dict(), dest.with_suffix(".part"))
            dest.with_suffix(".part").replace(dest)
        history.append(dict(epoch=ep + 1, train=avg, valid=val))
        print(
            o.model,
            o.fold,
            seed,
            ep + 1,
            round(avg, 7),
            round(val, 7),
            round(time.perf_counter() - start, 1),
            "s",
            flush=True,
        )
    dest.with_suffix(".json").write_text(json.dumps(dict(best=chosen, history=history), indent=2))


def main(o):
    torch.set_num_threads(2)
    arrays, bank = input_bank(o.archive, o.work, o.fold)
    with ThreadPoolExecutor(2) as ex:
        for seed in o.seeds:
            fit(o, seed, arrays, bank, ex)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("model", choices=["unet", "resunet", "maximin"])
    p.add_argument("--work", default=Path("work"), type=Path)
    p.add_argument("--output-root", type=Path, help="Optional directory for new weights.")
    p.add_argument("--fold", choices=list(SOURCES), default="P")
    p.add_argument("--seeds", type=int, nargs="+", default=[23, 67, 109])
    p.add_argument(
        "--device", choices=["cpu", "cuda"], default="cuda" if torch.cuda.is_available() else "cpu"
    )
    p.add_argument("--smoke", action="store_true")
    with threadpool_limits(2):
        main(p.parse_args())
