"""Classify held-out EEG runs with a source-only ridge LDA decoder."""

import argparse
import csv
from pathlib import Path

import numpy as np
from da4bci import domain_adaptation, distance_summary, sigma_med

HERE = Path(__file__).resolve().parent
CHANNELS = ("FC3", "FC4", "C3", "CZ", "C4", "CP3", "CP4")
BANDS = ((8, 12), (13, 30))
NAMES = [f"{ch}_{lo}_{hi}" for lo, hi in BANDS for ch in CHANNELS]
RUNS = ("S001R04", "S001R08", "S002R04")


def extract(path):
    """Read one PhysioNet EEGMMIDB run using MNE. No network access."""
    import mne

    raw = mne.io.read_raw_edf(str(path), verbose="ERROR")
    channels = [s.upper().rstrip(".") for s in raw.ch_names]
    picks = [channels.index(s) for s in CHANNELS]
    sf = raw.info["sfreq"]
    n = int(3 * sf)
    f = np.fft.rfftfreq(n, 1 / sf)
    rows = []
    for event in raw.annotations:
        if event["description"] not in ("T1", "T2"):
            continue
        start = int(round(event["onset"] * sf))
        if event["duration"] < 3 or start + n > raw.n_times:
            raise ValueError("Incomplete trial")
        x = raw.get_data(picks, start=start, stop=start+n) * 1e6
        x = (x - x.mean(axis=1, keepdims=True)) * np.hanning(n)
        power = np.abs(np.fft.rfft(x) / n)**2
        feat = np.concatenate([np.log(power[:, (lo <= f) & (f <= hi)].sum(1))
                               for lo, hi in BANDS])
        rows.append([start, int(event["description"][1]), *feat])
    raw.close()
    return np.array(rows)


def lda_score(x, labels, target):
    """Equal priors. Fit means and regularized pooled covariance on source only."""
    means = np.array([x[labels == k].mean(0) for k in (1, 2)])
    residual = x - means[labels - 1]
    cov = residual.T @ residual / (len(x) - 2)
    cov += 0.01 * np.trace(cov) / x.shape[1] * np.eye(x.shape[1])
    weight = np.linalg.solve(cov, means[1] - means[0])
    return (target - means.mean(0)) @ weight


def run(data, output):
    if output:
        output.mkdir(exist_ok=True, parents=True)
        with (output / "features.csv").open("w", newline="") as stream:
            w = csv.writer(stream, lineterminator="\n")
            w.writerow(["run", "sample", "label", *NAMES])
            for name in RUNS:
                for start, label, *features in data[name]:
                    w.writerow([name, int(start), int(label), *features])

    x = data[RUNS[0]][:, 2:]
    labels = data[RUNS[0]][:, 1].astype(int)
    rows, scores = [], []
    for name in RUNS[1:]:
        y = data[name][:, 2:]
        bw = sigma_med(x, y)
        for method, control in [("baseline", {}), ("coral", {}), ("sa", {"k": 3}),
                                ("pt", {})]:
            if method == "baseline":
                a, b = x, y
            else:
                fit = domain_adaptation(x, y, method, control)
                a, b = fit["weighted_source_data"], fit["target_data"]
            score = lda_score(a, labels, b)
            prediction = 1 + (score > 0).astype(int)
            # Only scoring uses the target class labels.
            truth = data[name][:, 1].astype(int)
            correct = int((prediction == truth).sum())
            m = distance_summary(a, b, sigma=bw, include=["MMD", "Energy"])
            rows.append([name, method, a.shape[1], correct, len(b), correct / len(b),
                         m["MMD"], m["Energy"]])
            print(f"{name}  {method:8s}  {correct:2d}/{len(b)}  "
                  f"MMD {m['MMD']:.6f}  Energy {m['Energy']:.6f}")
            for i in range(len(b)):
                scores.append([name, method, int(data[name][i, 0]), truth[i],
                               prediction[i], score[i]])
            if output:
                np.savetxt(output / f"{name}-{method}.csv", np.vstack((a, b)), delimiter=",")
    if output:
        for filename, fields, body in [
            ("summary", "target method dimensions correct total accuracy mmd energy", rows),
            ("predictions", "target method sample truth prediction score", scores),
        ]:
            with (output / (filename + ".csv")).open("w", newline="") as stream:
                w = csv.writer(stream, lineterminator="\n")
                w.writerow(fields.split())
                w.writerows(body)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--edf-dir", type=Path, help="EEGMMIDB root containing S001 and S002")
    parser.add_argument("--output", type=Path, help="optional results directory")
    args = parser.parse_args()
    if args.edf_dir:
        data = {name: extract(args.edf_dir / name[:4] / (name + ".edf")) for name in RUNS}
    else:
        data = {name: [] for name in RUNS}
        with (HERE / "features.csv").open() as stream:
            reader = csv.reader(stream)
            if next(reader) != ["run", "sample", "label", *NAMES]:
                raise ValueError("Unexpected feature columns")
            for name, *values in reader:
                data[name].append([float(v) for v in values])
        data = {name: np.array(values) for name, values in data.items()}
    if any(d.shape != (15, 16) or not np.isfinite(d).all() for d in data.values()):
        raise ValueError("Expected 15 complete trials from each example run")
    run(data, args.output)
