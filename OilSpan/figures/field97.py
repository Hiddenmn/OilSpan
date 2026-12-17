"""Build a self-contained companion to Figures 1, 2, 4 and 9 from OilSpan v1.0.0."""

import argparse
import base64
from io import BytesIO
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image
from scipy.ndimage import label
import figstyle as style

sys.path.insert(1, str(style.ROOT))
from verify_benchmark import reference_targets  # noqa: E402

LETTERS = "QRSTDAB"
MEASURED = [0, 8, 16, 24, 32]
PAIRS = ["QR", "ST", "RS", "QT", "DA", "DB"]


def encode(mask, palette):
    """Render one native plane with a discrete class palette, retaining each pixel."""
    colours = np.array([list(bytes.fromhex(c.lstrip("#"))) for c in palette], dtype=np.uint8)
    stream = BytesIO()
    Image.fromarray(colours[mask]).save(stream, format="PNG", optimize=True)
    return base64.b64encode(stream.getvalue()).decode("ascii")


def assets(cube, cc, body):
    colours = ["#fafbfc", "#e8edf0", "#fcfcfc", *style.CHIP]
    # Neutral oil, Q/R/S/T body, D/A body, B body (connected in the full volume).
    scheme = ["#eff2f4", "#bbc8d1", "#147e78", "#435c9f", "#b36082"]
    by_body = np.where(cc > 0, 1, 0)
    for k, key in enumerate("QDB", start=2):
        by_body[cc == body[key]] = k
    panels = [[encode(p, colours), encode(c, scheme)] for p, c in zip(cube, by_body, strict=True)]
    return panels, encode(by_body[:, 14:52, 58], scheme)


def payload(initial_language):
    d = style.field()
    cube = d["cube"]
    ref, ids = reference_targets(cube, {"island_map": d["ids"].astype(int) - 1, "area": d["a"]}, 8)
    cc, count = label(cube >= 3)
    nodes = {}
    for source in ("sections_nodes", "question_group"):
        for row in style.csv(source).itertuples():
            nodes[row.name] = int(row.node)
    assert set(nodes) == set(LETTERS) and len(set(nodes.values())) == len(LETTERS)
    body = {k: int(ids[v]) for k, v in nodes.items()}
    assert len({body[k] for k in "QRST"}) == 1
    assert body["D"] == body["A"] and len({body[k] for k in "QDB"}) == 3
    points = {}
    for k in LETTERS:
        z, y, x = d["pos"][nodes[k]]
        points[k] = [int(z) * 8, float(x) + 0.5, float(y) + 0.5]
    path = style.csv("turn_path").to_numpy(dtype=int)
    assert (abs(np.diff(path, axis=0)).sum(axis=1) == 1).all()
    assert (cc[tuple(path.T)] == body["D"]).all()
    assert np.unique(path[:, 2]).tolist() == [58] and path[:, 0].min() == 23
    for key, (z, y, x) in zip("DA", path[[0, -1]], strict=True):
        assert d["ids"][z // 8, y, x] - 1 == nodes[key]
    # D and A only connect if a route can leave the interval [24,32].
    interval = label(cube[24:33] >= 3)[0]
    assert interval[0, 38, 58] != interval[8, 27, 58]
    measures = style.activations()
    prior = measures["P"]
    mass = measures["mass"]
    with np.load(style.F / "conditional_97.npz", allow_pickle=False) as a:
        apart, together = a["given_qr"]
    q, r = nodes["Q"], nodes["R"]
    p = prior[q, r]
    np.testing.assert_allclose(prior, (1 - p) * apart + p * together, atol=1e-12, rtol=0)
    assert np.isclose(together[q, r], 1.0) and np.isclose(apart[q, r], 0.0)
    np.testing.assert_allclose(prior, prior.T, atol=1e-12)
    lookup = style.csv("question_probabilities").set_index(["answer", "pair"]).probability
    scenes = []
    for key, a in (("Prior", prior), ("Together", together), ("Apart", apart)):
        u = mass.T @ a @ mass
        assert abs(mass.sum() - 1) < 1e-8 and 0 <= u.sum() <= 1
        np.testing.assert_allclose(u, u.T, atol=1e-12)
        pairs = {k: float(a[nodes[k[0]], nodes[k[1]]]) for k in PAIRS}
        for k in ("QR", "ST", "RS", "QT"):
            k_short = k if (key, k) in lookup.index else k[::-1]
            assert abs(pairs[k] - lookup.loc[(key, k_short)]) < 1e-12
        scenes.append(
            dict(p=pairs, u=u.tolist(), error=float(abs(u - ref).sum()), total=float(u.sum()))
        )
    np.testing.assert_allclose(scenes[0]["u"], measures["U"], atol=1e-12, rtol=0)
    import csv

    with (style.ROOT / "benchmark" / "locations.csv").open(encoding="utf8", newline="") as f:
        (target,) = [
            row for row in csv.DictReader(f) if row["part"] == "te8" and row["field"] == "97"
        ]
    assert (target["stack"], target["section0"], target["row0"], target["col0"]) == (
        "NPI-006",
        "625",
        "192",
        "352",
    )
    assert abs(scenes[0]["error"] - float(target["band_error"])) < 1e-9
    panels, side = assets(cube, cc, body)
    return dict(
        lang=initial_language,
        inputs=MEASURED,
        points=points,
        sections=panels,
        side=side,
        path=path.tolist(),
        scenes=scenes,
        truth=ref.tolist(),
        reference=float(ref.sum()),
        islands=len(ids),
        bodies=int(count),
        truthPairs={k: body[k[0]] == body[k[1]] for k in PAIRS},
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", required=True, type=Path, help="OilSpan_labels_v1.0.0.zip")
    parser.add_argument("--output", required=True, type=Path, help="New HTML file")
    parser.add_argument("--language", choices=("en", "zh"), default="en")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    if args.output.suffix.lower() != ".html":
        parser.error("Use an .html destination.")
    style.labels = args.labels
    data = payload(args.language)
    template = Path(__file__).with_name("field97.template.html").read_text(encoding="utf8")
    assert template.count("__FIELD97__") == 1
    raw = json.dumps(data, ensure_ascii=True, separators=(",", ":"), allow_nan=False)
    assert "<" not in raw
    page = template.replace("__FIELD97__", raw)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf8", newline="\n") as out:
        out.write(page)
    print(
        args.output,
        "matrix error before and after Q–R",
        *(state["error"] for state in data["scenes"][:2]),
    )


if __name__ == "__main__":
    main()
