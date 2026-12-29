#!/usr/bin/env python3
"""Run the DA4BCI synthetic feature benchmark from the Python repository."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import platform
from tempfile import TemporaryDirectory
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy
import sklearn
from sklearn.decomposition import PCA

from da4bci import (
    compute_distance_matrix, compute_energy, compute_mahalanobis, compute_mmd,
    domain_adaptation, sigma_med,
)

HERE = Path(__file__).resolve().parent
METHODS = ("tca", "sa", "mida", "rd", "coral", "gfk", "art", "pt", "ot", "m3d")
METRICS = {"mmd2": "MMD²", "energy": "Energy distance", "mahal": "Mahalanobis distance"}
K = 10
DATA_SEED = 2025
LABEL_SEED = 42
BANDWIDTH_SEED = 0
DIST_NAMES = {
    1:  "Standard Normal",
    2:  "Uniform",
    3:  "Normal (Different Means)",
    4:  "Exponential",
    5:  "Normal (Different SD)",
    6:  "Poisson",
    7:  "Student-t",
    8:  "Binomial",
    9:  "Normal (Target SD 3)",
    10: "Normal + Cauchy",
}


def generate_data(n_s, n_t, dist_type, fs=50, t=3, p=50, seed=DATA_SEED):
    """Generate independent synthetic source and target samples.

    Returns (source, target, dist_name) with n_s*fs*t and n_t*fs*t rows.
    """
    rng = np.random.RandomState(seed + dist_type)  # reproducible per dist
    rows_s = n_s * fs * t
    rows_t = n_t * fs * t

    gen = {
        1:  (lambda n: rng.randn(n, p),
             lambda n: rng.randn(n, p)),
        2:  (lambda n: rng.uniform(size=(n, p)),
             lambda n: rng.uniform(size=(n, p))),
        3:  (lambda n: rng.randn(n, p) + 5,
             lambda n: rng.randn(n, p) - 5),
        4:  (lambda n: rng.exponential(size=(n, p)),
             lambda n: rng.exponential(size=(n, p))),
        5:  (lambda n: rng.randn(n, p) * 2,
             lambda n: rng.randn(n, p) * 0.5),
        6:  (lambda n: rng.poisson(lam=3, size=(n, p)).astype(float),
             lambda n: rng.poisson(lam=10, size=(n, p)).astype(float)),
        7:  (lambda n: rng.standard_t(df=5, size=(n, p)),
             lambda n: rng.standard_t(df=10, size=(n, p))),
        8:  (lambda n: rng.binomial(n=10, p=0.3, size=(n, p)).astype(float),
             lambda n: rng.binomial(n=10, p=0.7, size=(n, p)).astype(float)),
        9:  (lambda n: rng.randn(n, p),
             lambda n: rng.randn(n, p) * 3),
        10: (lambda n: rng.randn(n, p),
             lambda n: rng.standard_cauchy(size=(n, p))),
    }

    src_gen, tgt_gen = gen[dist_type]
    return src_gen(rows_s), tgt_gen(rows_t), DIST_NAMES[dist_type]


def method_options(method, x, y, sigma):
    """Set comparable parameters before timing the adaptation call."""
    if method == "ot":
        # Row and column offsets do not change a balanced transport solution.
        # The implementation removes them for large exponents. Bound the
        # remaining dynamic range as well for the Cauchy stress case.
        cost = compute_distance_matrix(x, y)**2
        centered = cost - cost.min(axis=0)
        centered -= centered.min(axis=1, keepdims=True)
        eps = max(0.05 * np.median(cost), centered.max() / 500)
        return {"eps": float(eps), "maxit": 15000, "tol": 1e-7}
    tca = {"k": K, "sigma": sigma, "mu": 1e-5}
    if method == "m3d":
        return {
            "source_labels": np.random.RandomState(LABEL_SEED).choice([1, 2, 3], len(x)),
            "stage1": {"method": "tca", "control": tca},
            "stage2": {"method": "sa", "control": {"k": K}},
            "l_iter": 5, "max_dim": K,
        }
    return {
        "tca": tca,
        "mida": {"k": K, "sigma": sigma, "mu": 0.1, "max": False},
        "sa": {"k": K},
        "coral": {"lambda": 1e-5, "center": False},
        "gfk": {"dim_subspace": K},
    }.get(method, {})


def compute_metrics(x, y, sigma):
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Non-finite feature matrix")
    values = {
        "mmd2": float(compute_mmd(x, y, sigma=sigma)),
        "energy": float(compute_energy(x, y)),
        "mahal": float(compute_mahalanobis(x, y)),
    }
    if not all(np.isfinite(v) for v in values.values()):
        raise ValueError("Non-finite distribution metric")
    return values


def save_comparison_plot(x, y, xs, yt, method, dist, out):
    """Fit a separate two-component PCA to each pooled pair."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), constrained_layout=True)
    for ax, a, b, label in zip(axes, (x, xs), (y, yt), ("Before", "After")):
        fit = PCA(n_components=2, svd_solver="full")
        scores = fit.fit_transform(np.vstack((a, b)))
        for data, color, key in [(scores[:len(a)], "#2655AB", "Source"),
                                 (scores[len(a):], "#D8651D", "Target")]:
            ax.scatter(data[:, 0], data[:, 1], alpha=0.35, s=8,
                       c=color, linewidths=0, label=key)
        ax.set_title(f"{label}  ·  {a.shape[1]} features", fontsize=11)
        var = fit.explained_variance_ratio_ * 100
        ax.set_xlabel(f"PC1 ({var[0]:.1f}%)")
        ax.set_ylabel(f"PC2 ({var[1]:.1f}%)")
        ax.legend(fontsize=8, markerscale=2, loc="upper right")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    fig.suptitle(f"{method.upper()}   /   {dist:02d}   {DIST_NAMES[dist]}", fontsize=14)
    fig.supxlabel("PCA fits and axis limits are independent in each panel.", fontsize=9)
    fig.savefig(out / f"{method}_dist_{dist}.png", dpi=120)
    plt.close(fig)


def run_one(job):
    method, dist, out = job
    x, y, name = generate_data(10, 10, dist, seed=DATA_SEED)
    sigma = float(sigma_med(x, y, m=400, seed=BANDWIDTH_SEED))
    before = compute_metrics(x, y, sigma)
    control = method_options(method, x, y, sigma)
    start = time.perf_counter()
    fit = domain_adaptation(x, y, method=method, control=control)
    elapsed = (time.perf_counter() - start) * 1000
    xs, yt = fit["weighted_source_data"], fit["target_data"]
    after = compute_metrics(xs, yt, sigma)
    record = {
        "method": method, "dist": dist, "dist_name": name,
        "seed": DATA_SEED + dist, "sigma": sigma, "input_dim": x.shape[1],
        "output_dim": xs.shape[1], "time_ms": round(elapsed, 4), "status": "ok",
        "control": {k: v for k, v in control.items() if k != "source_labels"},
    }
    if method == "m3d":
        record["label_seed"] = LABEL_SEED
    if method == "ot":
        record.update(iterations=int(fit["iterations"]), residual=float(fit["residual"]),
                      converged=bool(fit["converged"]))
        if not record["converged"]:
            raise RuntimeError(f"Sinkhorn did not converge in scenario {dist}: {record}")
    for key in METRICS:
        record[f"{key}_before"] = before[key]
        record[f"{key}_after"] = after[key]
    save_comparison_plot(x, y, xs, yt, method, dist, out)
    print(f"{method.upper():5}  {dist:02d} {name:26} {elapsed:10.1f} ms", flush=True)
    return record


def build_tables(records, workers):
    methods = list(dict.fromkeys(r["method"] for r in records))
    dists = sorted({r["dist"] for r in records})
    rows = {(r["method"], r["dist"]): r for r in records}
    lines = [
        "# Synthetic distribution measurements", "",
        f"{len(methods)} methods × {len(dists)} scenarios. Each domain has 1,500 rows and 50 input features.",
        "See the [protocol](../../README.md) for the distributions and interpretation.",
        "The [JSON records](benchmark_results.json) include all three measures before and after alignment,",
        "bandwidths, parameters and elapsed times.", "",
    ]
    lines += [
        "Read small baselines and projected features with care. Changes in scale and dimension",
        "can affect the distances, and small denominators magnify percentage changes.",
        "The percentages below are rounded to one decimal place. Each cell links to its PCA plot.", "",
        "| Scenario | Source and target pair | Initial MMD² | Initial energy distance | Initial Mahalanobis distance |",
        "| --- | --- | ---: | ---: | ---: |",
    ]
    for dist in dists:
        rec = rows[methods[0], dist]
        values = " | ".join(f"{rec[key + '_before']:.5g}" for key in METRICS)
        lines.append(f"| {dist:02d} | {rec['dist_name']} | {values} |")
    lines.append("")
    for key, title in METRICS.items():
        lines += [f"## {title} change", "",
                  "Each value is 100 × (1 − after / before). Negative values indicate an increase.",
                  "A zero baseline has no defined percentage.", "",
                  "| Method | " + " | ".join(f"{d:02d}" for d in dists) + " |",
                  "| --- |" + " ---: |" * len(dists)]
        for method in methods:
            row = [method.upper()]
            for dist in dists:
                rec = rows[method, dist]
                base = rec[key + "_before"]
                label = "n/a"
                if base > 0:
                    change = 100 * (1 - rec[key + "_after"] / base)
                    label = f"{change:,.1f}%" if abs(change) >= 0.05 else "≈0%"
                row.append(f"[{label}](pic/{method}_dist_{dist}.png)")
            lines.append("| " + " | ".join(row) + " |")
        lines.append("")
    lines += ["## Elapsed time", "",
              "Each call was timed once. The median summarizes the selected scenarios,",
              "which use different distributions. Timing excludes parameter preparation,",
              "distance calculations and plotting. Other workers can affect elapsed time.", "",
              "| Method | Median (ms) | Minimum (ms) | Maximum (ms) |",
              "| --- | ---: | ---: | ---: |"]
    for method in methods:
        times = [r["time_ms"] for r in records if r["method"] == method]
        lines.append(f"| {method.upper()} | {np.median(times):.2f} | {min(times):.2f} | {max(times):.2f} |")
    lines += ["", "## Run environment", "",
              f"- {platform.system()} {platform.release()} on {platform.machine()}. Worker count = {workers}.",
              f"- Python {platform.python_version()}, NumPy {np.__version__}, SciPy {scipy.__version__},",
              f"  scikit-learn {sklearn.__version__}, Matplotlib {matplotlib.__version__}.", ""]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true", help="Run nine cases in results_quick/")
    parser.add_argument("--workers", type=int, default=1, help="Number of concurrent processes")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    methods = ("sa", "coral", "art") if args.quick else METHODS
    dists = (1, 3, 5) if args.quick else tuple(DIST_NAMES)
    output = HERE / ("results_quick" if args.quick else "results")
    # Publish only after every method, metric and figure has completed.
    with TemporaryDirectory(dir=HERE, prefix=".run-") as temp:
        staging = Path(temp)
        (staging / "pic").mkdir()
        jobs = [(m, d, staging / "pic") for m in methods for d in dists]
        if args.workers == 1:
            records = list(map(run_one, jobs))
        else:
            with ProcessPoolExecutor(max_workers=args.workers) as pool:
                records = list(pool.map(run_one, jobs))
        for dist in dists:
            scenario = [r for r in records if r["dist"] == dist]
            for key in ("sigma", "mmd2_before", "energy_before", "mahal_before"):
                values = [r[key] for r in scenario]
                if not np.allclose(values, values[0], rtol=1e-10, atol=1e-12):
                    raise ValueError(f"Scenario {dist} has inconsistent {key}")
        (staging / "benchmark_results.json").write_text(
            json.dumps(records, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        (staging / "summary.md").write_text(build_tables(records, args.workers), encoding="utf-8")
        (output / "pic").mkdir(parents=True, exist_ok=True)
        for file in (staging / "pic").glob("*.png"):
            os.replace(file, output / "pic" / file.name)
        for filename in ("summary.md", "benchmark_results.json"):
            os.replace(staging / filename, output / filename)
    print(f"{len(records)} results written to {output}")


if __name__ == "__main__":
    main()
