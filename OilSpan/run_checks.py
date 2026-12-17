"""Recalculate the principal results and compare them with the manuscript.
Run from any folder. No raw images, network access or GPU are required.
"""

import argparse
import csv
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def integrity():
    entries = (ROOT / "SHA256SUMS.txt").read_text(encoding="utf8").splitlines()
    seen = set()
    problems = []
    for line in entries:
        digest, name = line.split("  ", 1)
        target = (ROOT / name).resolve()
        if not target.is_relative_to(ROOT) or target in seen:
            raise ValueError(f"Invalid path in file list: {name}")
        seen.add(target)
        if not target.is_file():
            problems.append(f"missing: {name}")
            continue
        with target.open("rb") as f:
            actual = hashlib.file_digest(f, "sha256").hexdigest()
        if actual != digest:
            problems.append(f"changed: {name}")
    if problems or not seen:
        raise SystemExit("File check failed\n" + "\n".join(problems))
    print(f"Verified {len(seen)} files.", flush=True)


def run(task, *args, env):
    p = subprocess.run(
        [sys.executable, "-B", "-X", "utf8", str(HERE / task), *map(str, args)],
        cwd=HERE,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf8",
        errors="replace",
    )
    if p.returncode:
        print(p.stdout)
        raise SystemExit(f"{task} failed ({p.returncode}).")
    print(task, p.stdout.strip().splitlines()[-1] if p.stdout.strip() else "OK", flush=True)


def summary(out):
    with (out / "paired.csv").open(encoding="utf8", newline="") as f:
        scores = [
            r
            for r in csv.DictReader(f)
            if r["family"] == "main" and r["control"] == "resunet" and r["length"] == "2"
        ]
    if len(scores) != 4:
        raise ValueError("Missing a region in the comparison with residual U-Net.")
    print("Region   Fields  OilSpan   ResUNet   Reduction   Holm p (two-level blocks)")
    for row in scores:
        print(
            f"{row['region']:8s} {int(row['fields']):5d}  {float(row['ours']):8.6f}"
            f"  {float(row['other']):8.6f}  {float(row['fraction']):9.1%}"
            f"   {float(row['adjusted']):.5g}"
        )
    print(
        "The omission fits reuse the central locations. The intervals and tests refer to depth blocks."
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--files", action="store_true", help="Only verify the packaged files.")
    p.add_argument(
        "--algorithms",
        action="store_true",
        help="Also enumerate spatial tests and check the algorithms.",
    )
    options = p.parse_args()
    if options.files and options.algorithms:
        p.error("Choose one check mode.")
    if not __debug__ or os.environ.get("PYTHONOPTIMIZE", "") not in ("", "0"):
        p.error("Run with Python assertions enabled.")
    integrity()
    if options.files:
        return
    with tempfile.TemporaryDirectory(prefix="oilspan_") as td:
        tmp = Path(td)
        out = tmp / "tables"
        env = dict(
            os.environ,
            NUMBA_CACHE_DIR=str(tmp / "numba"),
            NUMBA_NUM_THREADS="2",
            OMP_NUM_THREADS="2",
            OPENBLAS_NUM_THREADS="2",
            MKL_NUM_THREADS="2",
        )
        run("verify_benchmark.py", "--ledger-only", env=env)
        run("summarize.py", "--output", out, env=env)
        run("verify_tables.py", out, env=env)
        if options.algorithms:
            run("spatial_tests.py", out, env=env)
            for task in (
                "test_theory.py",
                "test_forest_sweep.py",
                "test_certified.py",
                "test_inspect_oil.py",
            ):
                run(task, env=env)
            run("replay_path_rules.py", "--test", env=env)
            run("test_oil.py", "--device", "cpu", env=env)
        summary(out)


if __name__ == "__main__":
    main()
