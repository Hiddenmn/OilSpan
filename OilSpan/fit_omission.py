"""Fit the component tests on the same source specimens as the matched full model."""

import argparse
import gc
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import torch
from threadpoolctl import threadpool_limits

import ablations
from train_oil import links, train_form, train_link
from training_data import SOURCES, read_parts


def completed(where, name, resume):
    if not name.is_file():
        return False
    if not resume:
        raise FileExistsError(name)
    (entry,) = (e for e in json.loads((where / "files.json").read_text()) if e["file"] == name.name)
    record = json.loads(name.with_suffix(".json").read_text())
    if (
        entry["sha256"] != hashlib.sha256(name.read_bytes()).hexdigest()
        or record["best"] != entry["epoch"]
    ):
        raise ValueError(f"Incomplete model at {name}")
    return True


def fit_fold(o, fold):
    options = SimpleNamespace(fold=fold, device=o.device, smoke=False)
    tr, va = (read_parts(g, o.work / "prepared") for g in SOURCES[fold])
    edge = (links(tr, True), links(va, False))
    print(f"Fold {fold}, {len(tr)} fitting and {len(va)} validation fields", flush=True)
    for key, task, samples, changes in (
        ("form", train_form, (tr, va), ablations.FORM),
        ("link", train_link, edge, ablations.LINK),
    ):
        for label, change in {"main": {}, **changes}.items():
            where = o.output / fold / label
            where.mkdir(parents=True, exist_ok=True)
            for seed in (23, 67, 109):
                name = where / f"{key}_{seed}.pt"
                if not completed(where, name, o.resume):
                    print(f"Training {fold} {label} {key} {seed}", flush=True)
                    task(seed, *samples, where, options, variant=change)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", type=Path, default=Path("work"))
    p.add_argument(
        "--device", choices=("cpu", "cuda"), default="cuda" if torch.cuda.is_available() else "cpu"
    )
    p.add_argument("--output", type=Path, required=True)
    p.add_argument(
        "--resume", action="store_true", help="Reuse complete models in this output directory"
    )
    p.add_argument("--folds", nargs="+", choices=("HP", "HB", "HK"), default=("HP", "HB", "HK"))
    o = p.parse_args()
    torch.set_num_threads(2)
    with threadpool_limits(1):
        for fold in o.folds:
            fit_fold(o, fold)
            gc.collect()
            if o.device == "cuda":
                torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
