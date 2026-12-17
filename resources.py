"""Fetch and verify OilSpan v1.0.0 assets using the Python standard library."""

import argparse
import hashlib
import os
from pathlib import Path
import shutil
import tempfile
from urllib.request import Request, urlopen
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parent
VERSION = "v1.0.0"
URL = f"https://github.com/Hiddenmn/OilSpan/releases/download/{VERSION}/"
ASSETS = {"labels": "labels", "comparisons": "ComparisonWeights", "repeats": "RepeatedFits"}
HASHES = {s[66:]: s[:64] for s in (ROOT / "ASSET_SHA256SUMS.txt").read_text().splitlines()}


def check(path, digest):
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != digest:
            raise ValueError(f"SHA-256 mismatch for {path.name}")


def download(name, output):
    if output.exists():
        check(output, HASHES[name])
        return
    print(f"Fetching {name}", flush=True)
    request = Request(URL + name, headers={"User-Agent": "OilSpan/1.0.0"})
    with tempfile.TemporaryDirectory(dir=output.parent) as scratch:
        part = Path(scratch) / name
        with urlopen(request, timeout=120) as response, part.open("xb") as out:
            shutil.copyfileobj(response, out, 1024 * 1024)
        check(part, HASHES[name])
        os.replace(part, output)


def install(key):
    stem = ASSETS[key]
    name = f"OilSpan_{stem}_{VERSION}.zip"
    if key == "labels":
        path = ROOT / "OilSpan" / name
        download(name, path)
        print(f"Verified {path}")
        return
    target = ROOT / stem
    with tempfile.TemporaryDirectory(dir=ROOT) as scratch:
        folder = Path(scratch)
        if not target.exists():
            download(name, folder / name)
            with ZipFile(folder / name) as archive:
                for item in archive.namelist():
                    if not (folder / item).resolve().is_relative_to(folder / stem):
                        raise ValueError(f"Invalid archive entry {item}")
                archive.extractall(folder)
            base = folder
        else:
            base = ROOT
        lines = (base / stem / "SHA256SUMS.txt").read_text().splitlines()
        for line in lines:
            path = (base / line[66:]).resolve()
            if not path.is_relative_to(base / stem):
                raise ValueError("Invalid file list")
            check(path, line[:64])
        if base == folder:
            (base / stem).rename(target)
    print(f"Verified {len(lines)} files in {target}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("assets", choices=[*ASSETS, "all"], nargs="+")
    opts = parser.parse_args()
    for key in ASSETS if "all" in opts.assets else dict.fromkeys(opts.assets):
        install(key)
