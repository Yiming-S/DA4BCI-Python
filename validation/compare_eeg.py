"""Compare two independent EDF readers and the two standalone EEG tutorials."""
import argparse
import csv
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

PY = Path(__file__).resolve().parents[1]
TOL = 1e-7


def read_table(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def compare(a, b, writer, case):
    def check(key, x, y, tol=TOL):
        x, y = np.asarray(x, float), np.asarray(y, float)
        if x.shape != y.shape or not x.size:
            raise ValueError(f"{case} {key}: invalid shapes {x.shape} and {y.shape}")
        delta = np.max(abs(x - y))
        writer.writerow([case, key, x.size, delta, tol])
        if not np.isfinite(delta) or delta > tol:
            raise ValueError(f"{case} {key}: maximum error {delta} exceeds {tol}")

    for file, count, ids in [("features", 45, ("run", "sample", "label")),
                             ("summary", 8, ("target", "method", "dimensions", "correct", "total")),
                             ("predictions", 120, ("target", "method", "sample", "truth", "prediction"))]:
        x, y = [read_table(d / (file + ".csv")) for d in (a, b)]
        if len(x) != count or len(y) != count or list(x[0]) != list(y[0]):
            raise ValueError(f"{case} invalid {file} layout")
        if any(u[k] != v[k] for k in ids for u, v in zip(x, y)):
            raise ValueError(f"{case} mismatched {file} identifiers, labels or predictions")
        keys = [k for k in x[0] if k not in ids]
        for k in keys:
            check(file + "." + k, [u[k] for u in x], [v[k] for v in y],
                  1e-10 if file == "features" else TOL)
    for row in read_table(a / "summary.csv"):
        file = row["target"] + "-" + row["method"] + ".csv"
        check(file, *(np.loadtxt(d / file, delimiter=",") for d in (a, b)))
    print(case, "passed including 120 exact predictions")


def run(args):
    repo, out = args.r_repo.resolve(), args.output.resolve()
    out.mkdir(exist_ok=True, parents=True)
    root = repo / "data/MNE-eegbci-data/files/eegmmidb/1.0.0"
    for name in ("S001R04", "S001R08", "S002R04"):
        path = root / name[:4] / (name + ".edf")
        print(path.name, hashlib.sha256(path.read_bytes()).hexdigest())
    with tempfile.TemporaryDirectory() as tmp, (out / "checks.csv").open("w", newline="") as stream:
        env = os.environ.copy()
        for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                    "VECLIB_MAXIMUM_THREADS"):
            env[key] = "1"
        env["PYTHONPATH"] = str(PY / "src")
        env["R_LIBS"] = os.pathsep.join(filter(None, (tmp, env.get("R_LIBS"))))
        env["MPLBACKEND"] = "Agg"
        subprocess.run(["R", "CMD", "INSTALL", "--library=" + tmp, str(repo)],
                       check=True, env=env, cwd=tmp)
        writer = csv.writer(stream)
        writer.writerow(["comparison", "quantity", "count", "max_abs_diff", "atol"])
        for mode, options in (("edf", ["--edf-dir", str(root)]), ("csv", [])):
            for lang, cmd in (("R", ["Rscript", "--vanilla", str(repo / "examples/eeg/tutorial.R")]),
                              ("Python", [sys.executable, str(PY / "examples/eeg/tutorial.py")])):
                subprocess.run(cmd + options + ["--output", str(out / mode / lang)],
                               cwd=tmp, env=env, check=True)
            compare(out / mode / "R", out / mode / "Python", writer, mode)
        for lang in ("R", "Python"):
            compare(out / "edf" / lang, out / "csv" / lang, writer, lang + " EDF vs CSV")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--r-repo", type=Path, default=PY.parent / "DA4BCI")
    parser.add_argument("--output", type=Path, default=Path("parity-results/eeg"))
    run(parser.parse_args())
