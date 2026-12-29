"""Check the local R package against this checkout. No network requests."""
import argparse
import csv
from hashlib import sha256
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS"):
    os.environ[key] = "1"
os.environ.setdefault("MPLBACKEND", "Agg")
import numpy as np
import scipy
import sklearn

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
import da4bci as da

TOL = 1e-7
METRICS = ("PAD", "MMD2", "MMD", "Energy", "Geodesic", "Wasserstein", "Mahalanobis")


def eeg(root, subject, run):
    """One log-band-power row for each T1/T2 marker. Read local EDF files only."""
    import mne
    name = f"S{subject:03d}"
    path = (root / "data/MNE-eegbci-data/files/eegmmidb/1.0.0" / name /
            f"{name}R{run:02d}.edf")
    raw = mne.io.read_raw_edf(str(path), verbose="ERROR")
    channels = [s.upper().rstrip(".") for s in raw.ch_names]
    picks = [channels.index(s) for s in ("FC3", "FC4", "C3", "CZ", "C4", "CP3", "CP4")]
    sf = raw.info["sfreq"]
    n = int(3 * sf)
    f = np.fft.rfftfreq(n, 1 / sf)
    rows, labels = [], []
    for event in raw.annotations:
        if event["description"] not in ("T1", "T2"):
            continue
        start = int(round(event["onset"] * sf))
        if event["duration"] < 3 or start + n > raw.n_times:
            raise ValueError("Incomplete three-second trial")
        x = 1e6 * raw.get_data(picks, start=start, stop=start+n)
        x = (x - x.mean(axis=1, keepdims=True)) * np.hanning(n)
        power = np.abs(np.fft.rfft(x) / n)**2
        rows.append(np.concatenate([np.log(power[:, (lo <= f) & (f <= hi)].sum(1))
                                    for lo, hi in ((8, 12), (13, 30))]))
        labels.append(int(event["description"][1]))
    raw.close()
    print(f"MNE {mne.__version__} {path.name} {sha256(path.read_bytes()).hexdigest()}")
    return np.array(rows), np.array(labels)


def cases(tmp, r_repo, use_eeg):
    rng = np.random.default_rng(1)
    x, y = rng.normal(size=(100, 20)), rng.normal(size=(100, 20)) + .5
    yield "python_demo", x, y, x[:, 0] > 0
    yield "unequal", x, y[:80], x[:, 0] > 0
    subprocess.run(["Rscript", "--vanilla", "-e", '''
        set.seed(1)
        writeBin(rnorm(2000), "rx", endian="little")
        writeBin(rnorm(2000) + 0.5, "ry", endian="little")
    '''], cwd=tmp, check=True)
    x, y = [np.fromfile(tmp / f, "<f8").reshape(20, 100).T for f in ("rx", "ry")]
    yield "r_demo", x, y, x[:, 0] > 0
    rng = np.random.default_rng(7)
    a, b = rng.normal(size=(5, 5)), rng.normal(size=(5, 5))
    x, y = rng.normal(size=(300, 5)) @ a, rng.normal(size=(300, 5)) @ b
    yield "correlated", x, y, x[:, 0] > 0
    x, y = rng.normal(size=(55, 7)), rng.normal(size=(47, 7)) * np.arange(1, 8)
    yield "unequal_scale", x, y, x[:, 0] > 0
    if use_eeg:
        x, labels = eeg(r_repo, 1, 4)
        for name, subject, run in (("eeg_runs", 1, 8), ("eeg_subjects", 2, 4)):
            y, _ = eeg(r_repo, subject, run)
            yield name, x, y, labels


def results(x, y, labels):
    bw = da.sigma_med(x, y)
    out = dict(x=x, y=y, labels=labels[:, None], sigma=bw,
               geodesic_3=da.compute_geodesic(x, y, d=3))

    def metrics(key, a, b):
        summary = da.distance_summary(a, b, sigma=bw)
        if set(summary) != set(METRICS):
            raise ValueError(f"Missing metric in {key}")
        out.update({f"{key}.{m}": summary[m] for m in METRICS})

    metrics("input", x, y)
    controls = dict(
        coral={}, pt={}, rd={}, art={}, sa=dict(k=3), gfk=dict(dim_subspace=3),
        tca=dict(k=3, sigma=bw), mida=dict(k=3, sigma=bw, max=False),
        ot=dict(eps=bw**2/4, maxit=5000, tol=1e-9),
        m3d=dict(source_labels=labels, l_iter=3,
                 stage1=dict(method="tca", control=dict(k=3, sigma=bw)),
                 stage2=dict(method="sa", control=dict(k=3, dim_subspace=3))),
        lsc=dict(source_labels=labels, prior_strength=5, maxit=200, tol=1e-8))
    # CORAL, PT, RD and ART already use their defaults below.
    for method in ("sa", "tca", "mida", "m3d", "lsc", "gfk", "ot"):
        ctrl = dict(source_labels=labels) if method in ("m3d", "lsc") else {}
        z = da.domain_adaptation(x, y, method, ctrl)
        out[f"default.{method}.source"] = z["weighted_source_data"]
        out[f"default.{method}.target"] = z["target_data"]
        if method == "ot":
            if not z["converged"] or not z["residual"] <= 1e-7:
                raise ValueError("Default OT did not converge")
            out["default.ot.epsilon"] = z["epsilon"]
            out["default.ot.residual"] = z["residual"]
    for method, ctrl in controls.items():
        z = da.domain_adaptation(x, y, method, ctrl)
        a, b = z["weighted_source_data"], z["target_data"]
        out[method + ".source"] = a
        out[method + ".target"] = b
        metrics(method, a, b)
        if method == "coral":
            shift = da.evaluate_shift(x, y, a, b)
            if shift["Metric"] != ["MMD", "Wasserstein"]:
                raise ValueError("Unexpected shift labels")
            out["shift"] = np.column_stack((shift["Before"], shift["After"]))
            out["gap_before"] = np.linalg.norm(np.cov(x.T) - np.cov(y.T))
            out["gap_after"] = np.linalg.norm(np.cov(a.T) - np.cov(b.T))
        if method == "pt":
            m = z["transformation_matrix"]
            cs, ct = [da.LW_covariance(v - v.mean(0)) for v in (x, y)]
            out["pt.matrix"] = m
            out["pt.residual"] = np.linalg.norm(m.T @ cs @ m - ct) / np.linalg.norm(ct)
            if not out["pt.residual"] < 1e-10:
                raise ValueError("Invalid PT covariance map")
        if method == "gfk":
            out["gfk.kernel"] = z["G"]
        if method == "lsc":
            out["lsc.priors"] = z["target_priors"][:, None]
        if method == "ot":
            if not z["converged"] or not z["residual"] <= 1e-9:
                raise ValueError("OT did not converge")
            out["ot.plan"] = z["ot_plan"]

    # Trials are feature vectors, or regularized covariances of blocks of ten rows.
    def recenter(key, trials, state):
        steps = []
        for trial in trials:
            step = da.recenter_update(state, trial)
            state = step["state"]
            steps.append(step["output"].ravel())
        out[key + ".output"] = np.array(steps)
        reference = state["reference"]
        out[key + ".reference"] = reference if reference.ndim == 2 else reference[:, None]

    recenter("online.features", y, da.recenter_init(x.mean(0), weight=5, rate=0.05))
    p = y.shape[1]
    blocks = [b.T @ b / 10 + np.eye(p) for b in y[:len(y) // 10 * 10].reshape(-1, 10, p)]
    recenter("online.riemann", blocks, da.recenter_init())
    recenter("online.euclid", blocks, da.recenter_init(x.T @ x / len(x), weight=5, metric="euclid"))
    return out


def run(tmp, args):
    print("Python", sys.version.split()[0], "da4bci", da.__version__, "NumPy",
          np.__version__, "SciPy", scipy.__version__, "scikit-learn", sklearn.__version__)
    (tmp / "lib").mkdir()
    subprocess.run(["R", "CMD", "INSTALL", "--library=lib", str(args.r_repo)],
                   cwd=tmp, check=True)
    with (tmp / "cases.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["case", "ns", "nt", "p", "sha256_x_y_labels"])
        for name, x, y, labels in cases(tmp, args.r_repo, args.eeg):
            d = tmp / name
            d.mkdir()
            digest = sha256()
            for k, v in (("x", x), ("y", y), ("labels", labels)):
                data = np.asarray(v, dtype="<f8").tobytes(order="C")
                digest.update(data)
                (d / k).write_bytes(data)
            writer.writerow([name, len(x), len(y), x.shape[1], digest.hexdigest()])
    subprocess.run(["Rscript", "--vanilla", str(HERE / "compare.R")], cwd=tmp, check=True)
    args.output.mkdir(exist_ok=True, parents=True)
    (args.output / "cases.csv").write_bytes((tmp / "cases.csv").read_bytes())
    failed = []
    with (args.output / "parity.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["case", "key", "rows", "cols", "max_abs_diff", "R_scalar",
                         "Python_scalar", "passed"])
        for row in csv.DictReader((tmp / "cases.csv").read_text().splitlines()):
            name = row["case"]
            d = tmp / name
            p = int(row["p"])
            x, y, labels = [np.fromfile(d / k, "<f8") for k in ("x", "y", "labels")]
            out = results(x.reshape(-1, p), y.reshape(-1, p), labels)
            shapes = {k: (int(n), int(q)) for k, n, q in
                      (s.split() for s in (d / "shapes").read_text().splitlines())}
            if set(shapes) != set(out):
                raise ValueError(f"{name} output keys differ: {set(shapes) ^ set(out)}")
            errors = {}
            for key, value in out.items():
                a = np.fromfile(d / (key + ".bin"), "<f8").reshape(shapes[key])
                b = np.atleast_2d(value)
                if a.shape != b.shape or not np.isfinite(b).all():
                    raise ValueError(f"{name} {key} invalid results {a.shape}, {b.shape}")
                delta = float(np.max(abs(a - b)))
                errors[key] = delta
                ok = delta <= (0.0 if key in ("x", "y", "labels") else TOL)
                if not ok:
                    failed.append((name, key, delta))
                scalars = [a.item(), b.item()] if a.size == 1 else ["", ""]
                writer.writerow([name, key, *a.shape, delta, *scalars, ok])
            worst = max(errors, key=errors.get)
            print(f"{name}: {len(errors)} checks, max {errors[worst]:.6g} ({worst})")
    if failed:
        raise SystemExit(f"Absolute tolerance {TOL} exceeded: {failed}")
    print(f"All checks passed with absolute tolerance {TOL}, zero relative tolerance.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--r-repo", type=Path, default=HERE.parents[1] / "DA4BCI")
    parser.add_argument("--output", type=Path, default=Path("parity-results"))
    parser.add_argument("--eeg", action="store_true", help="include local EDFs using MNE")
    args = parser.parse_args()
    args.r_repo = args.r_repo.resolve()
    with TemporaryDirectory() as folder:
        run(Path(folder), args)
