"""Evaluate the fold-matched component fits from five measured planes per square."""

import argparse
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from ablations import FORM, LINK, block, ensemble
from predict_oil import measured
from training_data import SOURCES, digest
from verify_benchmark import DIGEST, indexed_labels, read_volume, reference_targets

ROOT = Path(__file__).resolve().parent
ID = ["part", "field"]
FOLD = {"P": "HP", "B1": "HB", "K": "HK"}


def verify_selection(root, fold):
    """Check the split, altered parameters, recorded validation score and checkpoint."""
    seeds = (23, 67, 109)
    training, validation = SOURCES[fold]
    count = 0
    for key, variants in (("link", LINK), ("form", FORM)):
        main = None
        for label, delta in {"main": {}, **variants}.items():
            folder = root / fold / label
            records = json.loads((folder / "files.json").read_text())
            names = {r["file"]: r for r in records if r["file"].startswith(key + "_")}
            assert set(names) == {f"{key}_{seed}.pt" for seed in seeds}
            for seed in seeds:
                model = folder / f"{key}_{seed}.pt"
                entry = names[model.name]
                a = json.loads(model.with_suffix(".json").read_text())
                cfg = a["config"]
                if main is None:
                    main = cfg
                assert cfg == {**main, **delta}, (fold, label, model.name)
                assert (
                    cfg["train"] == training
                    and cfg.get("valid", cfg.get("validation")) == validation
                )
                assert entry["seed"] == seed and entry["sha256"] == digest(model)
                saved = torch.load(model, map_location="cpu", weights_only=True)
                assert saved["config"] == cfg
                assert all(torch.isfinite(w).all() for w in saved["weights"].values())
                hist = a["history"]
                epochs = cfg["steps"] if key == "link" else cfg["epochs"]
                assert [r["epoch"] for r in hist] == list(range(1, epochs + 1))
                if key == "link":
                    loss = [r["val"] for r in hist]
                    skip = cfg["warmup"]
                else:
                    loss = [r["form"] + r["total"] for r in hist]
                    skip = 0
                assert np.isfinite(loss).all()
                assert np.argmin(loss[skip:]) + skip + 1 == a["best"] == entry["epoch"]
                count += 1
    assert count == 30
    return count


def networks(o, fold):
    path = o.weights / fold
    root = ROOT / "weights" / fold if o.original else path / "main"

    def branch(key, variants):
        nets = {"main": ensemble(root, key, o.device)}
        if not o.original:
            for k in variants:
                nets[k] = ensemble(path / k, key, o.device)
        for fits in nets.values():
            for _, cfg, _ in fits:
                if (cfg["train"], cfg["validation" if key == "link" else "valid"]) != SOURCES[fold]:
                    raise ValueError(f"Source split disagrees with fold {fold}")
        return nets

    return branch("link", LINK), branch("form", FORM)


def samples(v, z0, chunk):
    measured_only = []
    scoring = []
    for row in chunk.itertuples():
        z = row.section0 - z0
        y, x = row.row0, row.col0
        side, step = row.width, row.pitch
        view = v[z : z + 4 * step + 1, y : y + side, x : x + side]
        if view.shape != (4 * step + 1, side, side):
            raise ValueError(f"Incomplete volume at {row.part} {row.field}")
        d, idx = measured(view[::step].copy(), step, marked=True)
        assert len(d["a"]) == row.islands
        measured_only.append((d, row))
        scoring.append((view, dict(island_map=idx, area=d["a"]), step))
    # This generator runs only after all laws and form counts for the lateral
    # group are available. Hidden sections never enter a fitted model.
    targets = (reference_targets(*args) for args in scoring)
    return measured_only, targets


@torch.inference_mode()
def evaluate(o):
    torch.set_float32_matmul_precision("highest")
    if o.device == "cuda":
        torch.backends.cudnn.allow_tf32 = False
    if o.output.exists():
        raise FileExistsError(o.output)
    if digest(o.archive) != DIGEST:
        raise ValueError("Use the versioned OilSpan label archive")
    pos = pd.read_csv(ROOT / "benchmark" / "locations.csv").query("region=='held'")
    assert len(pos) == 508 and not pos.duplicated(ID).any()
    rows = []
    with zipfile.ZipFile(o.archive) as z:
        index = indexed_labels(z)
        for rock, part in pos.groupby("rock", sort=False):
            fold = FOLD[rock]
            if fold not in o.folds:
                continue
            if not o.original:
                verify_selection(o.weights, fold)
            links, forms = networks(o, fold)
            for stack, fields in part.groupby("stack", sort=False):
                v, z0 = read_volume(z, index[stack])
                for _, chunk in fields.groupby("section0", sort=False):
                    data, targets = samples(v, z0, chunk)
                    rows.extend(block(data, targets, links, forms, o, joint=True))
                print(fold, stack, len(fields), flush=True)
                del data, targets, v
            del links, forms
    expected = pos[pos.rock.map(FOLD).isin(o.folds)].set_index(ID)
    table = pd.DataFrame(rows).set_index(ID)
    assert table.index.is_unique and len(table) == len(expected)
    table = table.loc[expected.index]
    assert np.isfinite(table.to_numpy()).all()
    assert table.ge(0).all().all()
    ref = ROOT / "observations" / "omission_modules.csv"
    if o.original:
        a = expected[["B", "band_error"]].rename(columns={"B": "B_main", "band_error": "C_main"})
        print(
            "Original complete model, maximum absolute deviation",
            (a - table[a.columns]).abs().max().max(),
        )
        np.testing.assert_allclose(table[a.columns], a, atol=2e-5, rtol=1e-5)
    elif ref.is_file():
        a = pd.read_csv(ref).set_index(ID).loc[expected.index]
        assert set(a.columns) == set(table.columns)
        print("Maximum per-field deviation by component")
        print((a - table).abs().max().to_string())
        if o.weights.resolve() == (ROOT.parent / "ComparisonWeights" / "omission").resolve():
            np.testing.assert_allclose(table, a[table.columns], atol=2e-5, rtol=1e-5)
    o.output.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(o.output)
    print("Omitted fields", len(table), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("--weights", type=Path, default=ROOT.parent / "ComparisonWeights" / "omission")
    p.add_argument("--folds", nargs="+", choices=tuple(FOLD.values()), default=tuple(FOLD.values()))
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument(
        "--original", action="store_true", help="Replay just the original held-out networks"
    )
    p.add_argument("--output", type=Path, required=True)
    o = p.parse_args()
    torch.set_num_threads(2)
    with threadpool_limits(1):
        evaluate(o)
