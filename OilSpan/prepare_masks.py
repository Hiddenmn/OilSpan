"""Convert the public phase-mask files into the cropped inputs to replay_binary.py.

Use only the flags for the data you have. This script requires no network access.
Every output is checked by hashing the oil mask, including its exact crop.
"""

import argparse
import csv
from hashlib import sha256
import io
import json
from pathlib import Path
import re
import tarfile
import zipfile

import numpy as np
from numba import njit
from PIL import Image

ROOT = Path(__file__).resolve().parent
SPEC = json.loads((ROOT / "benchmark/oil_masks.json").read_text())
GRID = {
    r["stack"]: r for r in csv.DictReader((ROOT / "benchmark/grids.csv").read_text().splitlines())
}


def signature(data, oil=1):
    h = sha256()
    for i in range(0, len(data), 16):
        h.update(np.packbits(data[i : i + 16] == oil, axis=2, bitorder="little"))
    return h.hexdigest()


def check(name, a):
    if list(a.shape) != SPEC[name]["shape"] or signature(a) != SPEC[name]["sha256"]:
        raise ValueError(f"Oil-mask mismatch for {name}. Check source file and phase convention.")
    print("Verified", name, a.shape, flush=True)


def convert(name, planes, out):
    cfg = GRID[name]
    z, y, x, h, w, code = [int(cfg[k]) for k in ("z0", "y0", "x0", "depth", "width", "codes")]
    ring = "ring_" + name
    keys = [name] + ([ring] if ring in SPEC else [])
    paths = {k: out / (k + ".npy") for k in keys}
    if any(p.exists() or p.with_suffix(".partial").exists() for p in paths.values()):
        raise FileExistsError(f"Use a directory without existing files for {name}.")
    maps = {
        k: np.lib.format.open_memmap(
            paths[k].with_suffix(".partial"),
            mode="w+",
            dtype=np.uint8,
            shape=tuple(SPEC[k]["shape"]),
        )
        for k in keys
    }
    for j in range(z, z + h):
        src = planes(j)
        maps[name][j - z] = src[y : y + w, x : x + w] == code
        if ring in maps:
            q = maps[ring][j - z]
            if q.shape != src.shape:
                raise ValueError(f"{name} original shape {src.shape}")
            q.fill(0)
            for v, u in SPEC[ring]["windows"]:
                q[v : v + 160, u : u + 160] = src[v : v + 160, u : u + 160] == code
            del q
    for k in keys:
        maps[k].flush()
        check(k, maps[k])
    maps.clear()
    for f in paths.values():
        f.with_suffix(".partial").rename(f)


@njit
def _unpack(b, size):
    out = np.empty(size, np.uint8)
    i = j = 0
    while i < len(b) and j < size:
        code = int(b[i])
        i += 1
        n = code & 127
        assert j + n <= size and i < len(b)
        if code >= 128:
            assert i + n <= len(b)
            out[j : j + n] = b[i : i + n]
            i += n
        else:
            out[j : j + n] = b[i]
            i += 1
        j += n
    assert j == size
    return out


def amira(f):
    header, b = f.read_bytes().split(b"\n@1\n", 1)
    assert b"980 980 900" in header and b"HxByteRLE" in header
    a = _unpack(np.frombuffer(b, np.uint8), 980 * 980 * 900)
    assert (
        sha256(a).hexdigest() == "758f74ef594994160bb874c2ba55bd7658bed0cb19aafaef44dc91ec9e241066"
    )
    return a.reshape(900, 980, 980)


def raw(path, shape):
    if path.stat().st_size != np.prod(shape):
        raise ValueError("Unexpected file size " + path.name)
    return np.memmap(path, mode="r", dtype="u1", shape=shape)


def load_tif(path, k, out):
    if path.name.lower().endswith((".tif", ".tiff")):
        z = path
    else:
        with tarfile.open(path, mode="r|gz") as t:
            for item in t:
                if item.isfile() and item.name.lstrip("./") == "8bit/0.tif":
                    with t.extractfile(item) as f:
                        z = io.BytesIO(f.read())
                    break
            else:
                raise ValueError("8bit/0.tif not found")
    with Image.open(z) as im:
        if im.n_frames != 146 or im.size != (1536, 1536):
            raise ValueError("Expected the first Drainage 2 stack.")

        def read(i):
            im.seek(i)
            return np.asarray(im)

        convert(k, read, out)


def berea(path, out):
    with zipfile.ZipFile(path) as z:
        for brine in ("NA", "NACA"):
            for step, code in enumerate(("I", "W", "S"), 1):
                files = sorted(
                    f
                    for f in z.namelist()
                    if f.startswith(f"test {brine}_{step}_")
                    and "oil saturation" in f
                    and f.endswith(".bmp")
                )
                if [int(re.search(r"(\d+)\.bmp$", f)[1]) for f in files] != list(range(78, 1124)):
                    raise ValueError("Expected the 1046 oil images numbered 0078 to 1123.")

                def get(i):
                    with Image.open(io.BytesIO(z.read(files[i]))) as im:
                        return np.asarray(im)

                convert(brine + "_" + code, get, out)


def frames(series, out):
    with zipfile.ZipFile(series) as archive:
        for k in ("001", "208", "416"):
            (member,) = [x for x in archive.infolist() if x.filename.endswith("_" + k + ".raw")]
            length = 1163 * 1189
            if member.file_size != 1000 * length:
                raise ValueError("Unexpected BGS volume size.")
            with archive.open(member) as stream:

                def get(_):
                    return np.frombuffer(stream.read(length), np.uint8).reshape(1163, 1189)

                convert("S" + k, get, out)


def run(o):
    out = o.output
    out.mkdir(parents=True, exist_ok=True)
    if o.b1:
        a = amira(o.b1)
        convert("B", lambda j: a[j], out)
        del a
    if o.b2:
        a = raw(o.b2, (845, 850, 850))
        convert("B2", lambda j: a[j], out)
    if o.ketton:
        a = raw(o.ketton, (3051, 1033, 1030))
        for k in ("K1", "K2", "K3"):
            convert(k, lambda j: a[j], out)
    if o.ww:
        load_tif(o.ww, "WW", out)
    if o.mw:
        load_tif(o.mw, "MW", out)
    if o.berea:
        berea(o.berea, out)
    if o.bgs:
        frames(o.bgs, out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("b1", "b2", "ketton", "ww", "mw", "berea", "bgs"):
        p.add_argument("--" + k, type=Path)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if not any(v for k, v in vars(args).items() if k != "output"):
        p.error("Provide at least one source file.")
    run(args)
