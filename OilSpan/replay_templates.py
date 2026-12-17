"""Test sensitivity to the use of neighbouring anchors during preparation of the archived masks.

Each correction uses the pre-anchor template for one recorded eight-connected region
on the intact native plane. The graph and the reference still use four-connected
in-plane islands and six-connected bodies. The source archive remains unchanged.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import zipfile

import numpy as np
import pandas as pd
from scipy.ndimage import label
from threadpoolctl import threadpool_limits
import torch

from predict_oil import OilSpan
from replay_volume import controls, load_networks, reconstruct, reference
from training_data import digest
from verify_benchmark import DIGEST, indexed_labels, read_volume

ROOT = Path(__file__).resolve().parent
SET = ROOT / "benchmark"
ID = ["part", "field"]


def catalogue(archive, sources):
    """Origin 2 in the assisted annotation records denotes a nearby anchor."""
    rows = []
    for key in archive.namelist():
        if "/metadata/" not in key or not key.endswith(".json"):
            continue
        row = json.loads(archive.read(key))
        stack = row["group"]
        section = int(row["id"].rsplit("_", 1)[1])
        if row["label_sha256"] != sources[stack][section]["sha256"]:
            raise ValueError("Annotation metadata mismatch")
        rows.append([stack, section, int(row["provenance_pixels"]["2"]), int(row["oil_pixels"])])
    origins = pd.DataFrame(rows, columns=["stack", "section", "anchor", "oil"])
    assert len(origins) == 3750
    ref = pd.read_csv(SET / "origins.csv")
    cols = ["stack", "section"]
    pd.testing.assert_frame_equal(
        origins.sort_values(cols, ignore_index=True), ref.sort_values(cols, ignore_index=True)
    )
    return origins


def adjust(native, start, templates):
    # The archived ordinal is over the full plane, before any field is selected.
    result = native.copy()
    for section, rows in templates.groupby("section"):
        index = section - start
        plane = native[index]
        cc, n = label(plane >= 3, structure=np.ones((3, 3)))
        area = np.bincount(cc.ravel(), minlength=n + 1)
        ix = rows.island8.to_numpy()
        np.testing.assert_array_equal(area[ix], rows.area)
        before = np.zeros(n + 1, dtype="u1")
        after = np.zeros_like(before)
        before[ix] = rows.original
        after[ix] = rows.local
        where = before[cc] > 0
        np.testing.assert_array_equal(plane[where], before[cc[where]])
        result[index, where] = after[cc[where]]
        np.testing.assert_array_equal(plane >= 3, result[index] >= 3)
    return result


def compare_block(original, new, meta, models, engines, pool, args):
    pitch = meta[0].pitch
    obs = [v[::pitch].copy() for v in new]
    graph = models.predict(obs, pitch, match="scan")
    nets, levels, mix = engines
    ns, vol = reconstruct(nets, obs, pitch, levels, args.device, pool)
    for r, old, x, n, m, a in zip(meta, original, new, ns, graph, vol, strict=True):
        assert n == len(m["area"]) == r.islands
        old_truth = reference(old)
        new_truth = reference(x)
        preds = {
            "band_error": m["connected_forms"],
            "resunet": a[0],
            "mixture": np.einsum("k,kij->ij", mix, a),
        }
        out = dict(
            part=r.part,
            field=r.field,
            altered=int(np.sum(old != x)),
            altered_input=int(np.sum(old[::pitch] != x[::pitch])),
            truth_change=np.abs(old_truth - new_truth).sum(),
        )
        for k, v in preds.items():
            out[k + "_input"] = np.abs(v - old_truth).sum()
            out[k + "_both"] = np.abs(v - new_truth).sum()
        yield out


@torch.inference_mode()
def run(args, archive, pool):
    torch.set_num_threads(1)
    mapping = indexed_labels(archive)
    origins = catalogue(archive, mapping)
    templates = pd.read_csv(SET / "templates.csv")
    assert not templates.duplicated(["stack", "section", "island8"]).any()
    keys = ["stack", "section"]
    counts = origins.set_index(keys).anchor
    np.testing.assert_array_equal(
        counts, templates.groupby(keys).area.sum().reindex(counts.index, fill_value=0)
    )
    print("Provenance", len(origins), "planes,", len(templates), "assisted regions")
    if args.check_only:
        return
    rows = (
        pd.read_csv(SET / "locations.csv")
        .query("rock!='P'")
        .merge(pd.read_csv(SET / "extra_controls.csv"), on=ID, validate="1:1")
    )
    settings = pd.read_csv(SET / "thresholds.csv")
    results = []
    engines = {}
    for stack, tab in rows.groupby("stack", sort=False):
        sheet = templates[templates["stack"] == stack]
        native, start = read_volume(archive, mapping[stack])
        changed = adjust(native, start, sheet)
        for (region, rock), data in tab.groupby(["region", "rock"], sort=False):
            fold = {"B1": "HB", "K": "HK"}[rock] if region == "held" else "P"
            if fold not in engines:
                net = OilSpan(ROOT / "weights" / ("" if fold == "P" else fold), device=args.device)
                residual = load_networks(
                    "resunet", fold, ROOT.parent / "ComparisonWeights", args.device
                )
                levels, mix = controls(settings, "resunet", fold)
                engines[fold] = (net, (residual, levels, mix))
            for section, block in data.groupby("section0"):
                end = section + 4 * block.pitch.iloc[0] + 1
                meta = list(block.itertuples())
                if counts.loc[stack].loc[section : end - 1].sum() == 0:
                    for r in meta:
                        line = dict(
                            part=r.part, field=r.field, altered=0, altered_input=0, truth_change=0.0
                        )
                        for k in ["band_error", "resunet", "mixture"]:
                            line[k + "_input"] = line[k + "_both"] = getattr(r, k)
                        results.append(line)
                    continue

                def windows(v):
                    return [
                        v[
                            section - start : end - start,
                            r.row0 : r.row0 + r.width,
                            r.col0 : r.col0 + r.width,
                        ]
                        for r in meta
                    ]

                results.extend(
                    compare_block(
                        windows(native), windows(changed), meta, *engines[fold], pool, args
                    )
                )
            print(stack, region, len(data), flush=True)
        del changed, native
    output = pd.DataFrame(results)
    assert len(output) == len(rows) and not output.duplicated(ID).any()
    assert np.isfinite(output.drop(columns="part").to_numpy()).all()
    print("Changes", output.altered.sum(), output.altered_input.sum())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(args.output, index=False, float_format="%.16g")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("--output", type=Path, default=Path("templates.csv"))
    p.add_argument("--device", default="cpu")
    p.add_argument("--check-only", action="store_true")
    args = p.parse_args()
    if digest(args.archive) != DIGEST:
        raise ValueError("Use the v0.1.0 archive")
    with (
        threadpool_limits(1),
        zipfile.ZipFile(args.archive) as package,
        ThreadPoolExecutor(2) as pool,
    ):
        run(args, package, pool)
