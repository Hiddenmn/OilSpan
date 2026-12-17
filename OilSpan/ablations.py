"""Refit the component variants or replay them from the original five measured planes."""

import argparse
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits
import all_pairs
import balance
import forest
import slab
import train_oil
from predict_oil import measured, trained
from training_data import SOURCES, read_parts, digest
from verify_benchmark import indexed_labels, read_volume, DIGEST

HERE = Path(__file__).resolve().parent
ID = ["part", "field"]
LINK = {
    "no_crops": dict(vision=0),
    "island_only": dict(vision=1),
    "contact_only": dict(vision=2),
    "no_level": dict(scope="absent"),
    "local": dict(weight=0.0, local=1.0),
}
FORM = {
    "self": dict(style="self"),
    "no_forms": dict(input_marks=False),
    "no_messages": dict(depth=0),
}
KEYS = list(LINK) + list(FORM)


def fit(o):
    o.fold = "P"
    base = o.work / ("sample" if o.smoke else "prepared")
    out = o.output_root or o.work / ("sample_ablation" if o.smoke else "ablations")
    full = [read_parts(k, base, o.smoke) for k in SOURCES[o.fold]]
    subset = [train_oil.links(full[0], True), train_oil.links(full[1], False)]
    for name in o.models:
        where = out / name
        where.mkdir(parents=True, exist_ok=True)
        loc, variant, task, key = (
            (subset, LINK[name], train_oil.train_link, "link")
            if name in LINK
            else (full, FORM[name], train_oil.train_form, "form")
        )
        for seed in o.seeds:
            if (where / f"{key}_{seed}.pt").exists():
                raise FileExistsError(where / f"{key}_{seed}.pt")
            print("Fit", name, seed, flush=True)
            task(seed, *loc, where, o, variant=variant)


def ensemble(where, kind, dev):
    return [trained(where, kind, seed, dev) for seed in (23, 67, 109)]


def predict_law(models, ds, base=False):
    active = [d for d in ds if len(d["ij"])]
    groups = [iter(train_oil.forward(net, cfg, st, active)) for net, cfg, st in models]
    result = []
    for d in ds:
        n = len(d["a"])
        p = np.eye(n)
        direct = np.eye(n) if base else None
        if len(d["ij"]):
            hazard = np.stack([next(k)[0] for k in groups])
            q = np.mean(
                [all_pairs.calculate(d["ij"], r, d["pos"][:, 0])[0] for r in hazard], axis=0
            )
            i, j = np.triu_indices(n, 1)
            p[i, j] = p[j, i] = q
            if base:
                a, b = d["ij"].T
                direct[a, b] = direct[b, a] = np.exp(-hazard[:, :, 0].astype(float)).mean(0)
        result.append((p, direct))
    for seq in groups:
        assert next(seq, None) is None
    return result


def predict_form(models, ds, device):
    fits = []
    for net, _, st in models:
        b = slab.batch(ds, st, device)
        amount, p, _ = net(b)
        score = (b["prior"] * amount).reshape(-1, 2, 1) * p.view(-1, 2, 5)
        fits.append(score.sum(1).cpu().double().numpy())
    return np.mean(fits, axis=0)


def block(pieces, labels, links, forms, o, joint=False):
    sections = [x for x, _ in pieces]
    fields = [t for _, t in pieces]
    sizes = [len(d["a"]) for d in sections]
    seen = np.vstack([np.rint(d["a"][:, None].astype(float) * d["form"]) for d in sections])
    split = np.cumsum(sizes)[:-1]

    def masses(raw, beta=0.25, match=True):
        f = (1.0 - beta) * balance.fractions(raw) + beta * balance.fractions(seen)
        v = raw.sum(1, keepdims=True) * f
        if match:
            v = balance.apply(v, balance.fit(v, seen))
        return [x / x.sum() for x in np.split(v + seen, split)]

    shares = {key: predict_form(value, sections, o.device) for key, value in forms.items()}
    M = {key: masses(raw) for key, raw in shares.items()}
    M["no_measured_share"] = masses(shares["main"], 0.0)
    M["no_match"] = masses(shares["main"], match=False)
    M["observed"] = [
        x.sum(1, keepdims=True) * d["form"] for x, d in zip(M["main"], sections, strict=True)
    ]
    laws = {}
    for key, nets in links.items():
        q = predict_law(nets, sections, key == "main")
        laws[key] = [x[0] for x in q]
        if key == "main":
            laws["direct"] = [x[1] for x in q]
    for j, (d, field, ref) in enumerate(zip(sections, fields, labels, strict=True)):
        target, body = ref
        i, k = np.triu_indices(len(body), 1)
        w = forest.area_weight(d)
        wt = w[i] * w[k]
        y = body[i] == body[k]
        out = dict(part=field.part, field=field.field)
        for name, values in laws.items():
            p = values[j]
            out["B_" + name] = np.average((p[i, k] - y) ** 2, weights=wt)
            a = M["main"][j]
            out["C_" + name] = np.abs(a.T @ p @ a - target).sum()
        for name, values in M.items():
            if name != "main":
                a = values[j]
                out["C_" + name] = np.abs(a.T @ laws["main"][j] @ a - target).sum()
        if joint:
            a = M["observed"][j]
            out["C_both"] = np.abs(a.T @ laws["direct"][j] @ a - target).sum()
        yield out


@torch.inference_mode()
def evaluate(o):
    torch.set_float32_matmul_precision("highest")
    if o.device == "cuda":
        torch.backends.cudnn.allow_tf32 = False
    if digest(o.archive) != DIGEST:
        raise ValueError("Use the original label archive")
    loc = pd.read_csv(HERE / "benchmark/locations.csv").query("region=='centre' or region=='rim'")
    if o.first_group:
        loc = loc.query("region=='centre' and stack=='WI' and depth==625")
    # One truth matrix and one group identifier per measured island.
    from summarize import matrices

    tab = pd.read_csv(HERE / "observations/matrices.csv").query("method=='truth'")
    tab = tab.set_index(ID).loc[loc.set_index(ID).index]
    actual = dict(zip(tab.index, matrices(tab), strict=True))
    bodies = pd.read_csv(HERE / "observations/islands.csv").sort_values(ID + ["island"])
    lookup = {k: g.body.to_numpy() for k, g in bodies.groupby(ID)}
    models = {name: ensemble(o.weights / name, "link", o.device) for name in LINK}
    models["main"] = ensemble(HERE / "weights", "link", o.device)
    forms = {name: ensemble(o.weights / name, "form", o.device) for name in FORM}
    forms["main"] = ensemble(HERE / "weights", "form", o.device)
    rows = []
    with zipfile.ZipFile(o.archive) as z:
        index = indexed_labels(z)
        for name, group in loc.groupby("stack", sort=False):
            v, z0 = read_volume(z, index[name])
            for (region, a), g in group.groupby(["region", "section0"]):
                pieces = []
                targets = []
                for r in g.itertuples():
                    s = r.pitch
                    f = v[
                        a - z0 : a - z0 + 4 * s + 1 : s,
                        r.row0 : r.row0 + r.width,
                        r.col0 : r.col0 + r.width,
                    ].copy()
                    d, _ = measured(f, s, marked=True)
                    ref = (actual[r.part, r.field], lookup[r.part, r.field])
                    assert r.islands == len(d["a"]) == len(ref[1])
                    targets.append(ref)
                    pieces.append((d, r))
                rows.extend(block(pieces, targets, models, forms, o))
            print(name, len(group), flush=True)
            del v
    data = pd.DataFrame(rows).set_index(ID)
    saved = (
        pd.read_csv(HERE / "observations/ablations.csv")
        .set_index(ID)
        .join(
            loc.set_index(ID)[["B", "band_error"]].rename(
                columns={"B": "B_main", "band_error": "C_main"}
            ),
            how="inner",
        )
    )
    assert len(saved) == len(data) == len(loc) and set(data.columns) == set(saved.columns)
    diff = (data - saved).abs()
    assert np.isfinite(diff.to_numpy()).all()
    print("Largest absolute deviations by outcome")
    print(diff.max().to_string())
    print("Fields", len(data), flush=True)
    o.output.parent.mkdir(exist_ok=True, parents=True)
    data.to_csv(o.output, index=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    modes = p.add_subparsers(dest="mode", required=True)
    tr = modes.add_parser("fit")
    tr.add_argument("--work", type=Path, default=Path("work"))
    tr.add_argument("--output-root", type=Path)
    tr.add_argument("--seeds", type=int, nargs="+", default=[23, 67, 109])
    tr.add_argument("--models", nargs="+", choices=KEYS, default=KEYS)
    tr.add_argument("--smoke", action="store_true")
    ev = modes.add_parser("evaluate")
    ev.add_argument("archive", type=Path)
    ev.add_argument("--weights", type=Path, default=HERE.parent / "ComparisonWeights" / "ablations")
    ev.add_argument("--output", type=Path, default=Path("ablations.csv"))
    ev.add_argument("--first-group", action="store_true")
    for q in [tr, ev]:
        q.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = p.parse_args()
    torch.set_num_threads(2)
    with threadpool_limits(1):
        (fit if args.mode == "fit" else evaluate)(args)
