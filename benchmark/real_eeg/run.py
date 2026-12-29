"""Run every da4bci method on one participant of the real-data benchmark.

Settings
  session  train on the first session, test on each later session
  subject  train on the other participants' first sessions, test on this one's
  split    train and test on random halves of the first session (no shift)
Experiments
  main       all alignments, features, methods and classifiers, with distances
  size       number of subspace components
  batch      target adapted in consecutive blocks of trials
  imbalance  target subsampled to a 50:50 or 80:20 class ratio
Target labels are used for scoring only.
"""
import argparse
import csv
import time
import warnings
from pathlib import Path

import numpy as np
from pyriemann.tangentspace import tangent_space
from pyriemann.geometry.mean import mean_riemann
from pyriemann.geometry.base import invsqrtm
from scipy.linalg import eigh
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold

from da4bci import distance_summary, domain_adaptation, euclidean_alignment, sigma_med

warnings.filterwarnings("ignore")
SEED = 20261228
SOURCE_LIMIT = 1000   # cross-subject source trials, shared equally by participant and class
DATASETS = ("BNCI2014_001", "BNCI2014_004", "Zhou2016", "Zhou2020", "Kumar2024", "Ma2020", "Ma2022", "Yang2025",
            "Stieger2021")
# Participants with a recording that the dataset contains twice (see duplicates.py) are neither targets nor sources.
EXCLUDED = {"Ma2022": (1, 2, 8, 9, 15, 16, 17, 18, 19, 20), "Stieger2021": (33,)}
METHODS = ("none", "center", "zscore", "sa", "coral", "tca", "mida", "mida_inv", "gfk", "rd", "pt",
           "art", "ot", "m3d")
DISTANCES = ("MMD", "Energy", "PAD", "Mahalanobis", "Geodesic", "Wasserstein")
SIZES = (2, 5, 10, 20, 40)
BLOCKS = (10, 20, 40)
FIELDS = ("setting experiment dataset subject target alignment feature method option classifier "
          "accuracy auc n_source n_target n_features n_output seconds converged error").split()


def load(folder, dataset, subject):
    with np.load(Path(folder) / f"{dataset}_{subject:03d}.npz") as z:
        cov, y, session = z["cov"], z["y"], z["session"]
    if dataset == "Ma2020":  # fifteen blocks recorded on three days
        session = session // 5
    return cov, y, session


def participants(folder, dataset):
    numbers = (int(p.stem.split("_")[-1]) for p in Path(folder).glob(f"{dataset}_*.npz"))
    return sorted(n for n in numbers if n not in EXCLUDED.get(dataset, ()))


def shrink(cov, amount=1e-3):
    """Keep low-power or nearly collinear montages positive definite."""
    size = cov.shape[1]
    trace = np.trace(cov, axis1=1, axis2=2)[:, None, None] / size
    return (1 - amount) * cov + amount * trace * np.eye(size)


def align(cov, kind):
    if kind in ("raw", "centered"):
        return cov
    if kind == "ea":
        roots = [np.linalg.cholesky(c) for c in cov]
        return np.array([a @ a.T for a in euclidean_alignment(roots)])
    white = invsqrtm(mean_riemann(cov, tol=1e-7, maxiter=100))
    return white @ cov @ white


def csp_filters(cov, y, count=6):
    first, second = (cov[y == c].mean(axis=0) for c in (0, 1))
    _, vectors = eigh(first, first + second)
    size = vectors.shape[1]
    if size <= count:
        return vectors
    half = count // 2
    return vectors[:, list(range(half)) + list(range(size - half, size))]


def features(kind, train, y, test):
    """Fit on training trials only, then standardize with training statistics."""
    if kind == "csp":
        w = csp_filters(train, y)
        out = [np.log(np.einsum("ji,njk,ki->ni", w, c, w)) for c in (train, test)]
    else:
        reference = mean_riemann(train, tol=1e-7, maxiter=100)
        out = [tangent_space(c, reference) for c in (train, test)]
    mean, scale = out[0].mean(axis=0), out[0].std(axis=0, ddof=1)
    scale[scale < 1e-12] = 1.0
    return [(x - mean) / scale for x in out]


def adapt(method, a, b, y, size=None):
    if method == "none":
        return a, b, True
    if method == "center":
        return a - a.mean(axis=0), b - b.mean(axis=0), True
    if method == "zscore":
        return tuple((x - x.mean(axis=0)) / np.maximum(x.std(axis=0, ddof=1), 1e-12) for x in (a, b)) + (True,)
    control = {}
    if method == "m3d":
        control["source_labels"] = y
    if method.startswith("mida"):
        control["max"] = method == "mida"  # the package default at the benchmarked commit
    if method == "coral":
        control["center"] = False  # the package default at the benchmarked commit
    if size:
        control["dim_subspace" if method == "gfk" else "k"] = size
    out = domain_adaptation(a, b, method.split("_")[0], control)
    return out["weighted_source_data"], out["target_data"], out.get("converged", True)


def classifier(name):
    if name == "lda":
        return LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")
    return LogisticRegression(C=1.0, max_iter=2000)


def distances(a, b):
    """Distances after removing the arbitrary scale that each method returns."""
    pooled = np.vstack([a, b])
    scale = pooled.std(axis=0, ddof=1)
    keep = scale > 1e-10
    a, b = a[:, keep] / scale[keep], b[:, keep] / scale[keep]
    out = {}
    for name in DISTANCES:
        try:
            out[name] = float(np.ravel(list(dict(distance_summary(
                a, b, sigma=sigma_med(a, b), include=[name])).values())[0])[0])
        except Exception:
            out[name] = np.nan
    return out


class Task:
    def __init__(self, setting, experiment, dataset, subject):
        self.key = dict(setting=setting, experiment=experiment, dataset=dataset, subject=subject)
        self.rows = []

    def evaluate(self, target, alignment, feature, method, a, b, ys, yt, option="", size=None,
                 models=("lda",), measure=False, blocks=None):
        row = dict(self.key, target=target, alignment=alignment, feature=feature, method=method,
                   option=option, n_source=len(a), n_target=len(b), n_features=a.shape[1], error="")
        start = time.perf_counter()
        try:
            if blocks is None:
                parts = [adapt(method, a, b, ys, size)]
            else:
                parts = [adapt(method, a, b[i], ys, size) for i in blocks]
            row["seconds"] = time.perf_counter() - start
            row["converged"] = int(all(bool(p[2]) for p in parts))
            row["n_output"] = parts[0][0].shape[1]
            if not all(np.isfinite(p[0]).all() and np.isfinite(p[1]).all() for p in parts):
                raise FloatingPointError("non-finite output")
            if measure:
                row.update(distances(parts[0][0], parts[0][1]))
            truth = yt if blocks is None else np.concatenate([yt[i] for i in blocks])
            for name in models:
                score = np.concatenate([classifier(name).fit(p[0], ys).decision_function(p[1]) for p in parts])
                self.rows.append(dict(row, classifier=name, accuracy=balanced_accuracy_score(truth, score > 0),
                                      auc=roc_auc_score(truth, score)))
        except Exception as problem:
            for name in models:
                self.rows.append(dict(row, classifier=name, error=f"{type(problem).__name__}: {problem}"[:160]))

    def within(self, target, cov, y, feature):
        """Cross-validation inside the target session, as a reference with target labels."""
        score = np.zeros(len(y))
        for train, test in StratifiedKFold(5, shuffle=True, random_state=SEED).split(cov, y):
            a, b = features(feature, cov[train], y[train], cov[test])
            score[test] = classifier("lda").fit(a, y[train]).decision_function(b)
        self.rows.append(dict(self.key, target=target, alignment="raw", feature=feature, method="within",
                              option="", classifier="lda", accuracy=balanced_accuracy_score(y, score > 0),
                              auc=roc_auc_score(y, score), n_source=len(y), n_target=len(y), error=""))


def pairs(folder, dataset, subject, setting):
    """Yield the name, source and target of each adaptation problem."""
    cov, y, session = load(folder, dataset, subject)
    cov = shrink(cov)
    numbers = np.unique(session)
    if setting == "session":
        first = session == numbers[0]
        for number in numbers[1:]:
            now = session == number
            yield int(number), [cov[first]], y[first], cov[now], y[now]
        return
    first = session == numbers[0]
    if setting == "split":
        c, label = cov[first], y[first]
        rng = np.random.default_rng([SEED, subject])
        half = np.zeros(len(label), bool)
        for k in (0, 1):
            members = rng.permutation(np.flatnonzero(label == k))
            half[members[:len(members) // 2]] = True
        yield int(numbers[0]), [c[half]], label[half], c[~half], label[~half]
        return
    others = [other for other in participants(folder, dataset) if other != subject]
    rng = np.random.default_rng([SEED, subject])
    share = max(2, SOURCE_LIMIT // (2 * len(others)))
    groups, labels = [], []
    for other in others:
        c, label, s = load(folder, dataset, other)
        c, label = shrink(c[s == s.min()]), label[s == s.min()]
        chosen = np.sort(np.concatenate([
            rng.permutation(np.flatnonzero(label == k))[:share] for k in (0, 1)]))
        groups.append((c, chosen))
        labels.append(label[chosen])
    yield int(numbers[0]), groups, np.concatenate(labels), cov[first], y[first]


def aligned_source(groups, kind):
    """Align each participant with all of its unlabeled trials before pooling."""
    if isinstance(groups[0], tuple):
        return np.concatenate([align(c, kind)[chosen] for c, chosen in groups])
    return np.concatenate([align(c, kind) for c in groups])


def run(folder, setting, experiment, dataset, subject):
    task = Task(setting, experiment, dataset, subject)
    for target, groups, ys, ct, yt in pairs(folder, dataset, subject, setting):
        for alignment in ("raw", "centered", "ea", "ra") if experiment == "main" else ("raw", "ea"):
            source = aligned_source(groups, alignment)
            aligned = align(ct, alignment)
            for feature in ("csp", "ts"):
                a, b = features(feature, source, ys, aligned)
                if alignment == "centered":  # remove each domain's feature mean, then adapt
                    b = b - b.mean(axis=0)
                where = (target, alignment, feature)
                if experiment == "main":
                    if alignment == "raw":
                        task.within(target, ct, yt, feature)
                    for method in METHODS:
                        task.evaluate(*where, method, a, b, ys, yt, models=("lda", "lr"), measure=True)
                elif experiment == "size":
                    for method in ("sa", "tca", "mida", "mida_inv", "gfk"):
                        for size in SIZES:
                            if size <= a.shape[1]:
                                task.evaluate(*where, method, a, b, ys, yt, option=size, size=size)
                elif experiment == "batch":
                    for length in BLOCKS:
                        count = len(yt) // length
                        blocks = [np.arange(i * length, (i + 1) * length) for i in range(count)]
                        if count < 2:
                            continue
                        inputs = b
                        if alignment == "ea":  # the reference also comes from one block
                            inputs = b.copy()
                            for i in blocks:
                                inputs[i] = features(feature, source, ys, align(ct[i], "ea"))[1]
                        for method in METHODS:
                            task.evaluate(*where, method, a, inputs, ys, yt, option=length, blocks=blocks)
                else:
                    rng = np.random.default_rng([SEED, subject, target])
                    groups_t = [np.flatnonzero(yt == k) for k in (0, 1)]
                    total = int(min(len(g) for g in groups_t) / 0.8)
                    for minority in (0.5, 0.2):
                        for rare in (0, 1):
                            counts = [0, 0]
                            counts[rare] = int(round(total * minority))
                            counts[1 - rare] = total - counts[rare]
                            chosen = np.sort(np.concatenate([
                                rng.permutation(g)[:n] for g, n in zip(groups_t, counts)]))
                            inputs = features(feature, source, ys, align(ct[chosen], alignment))[1]
                            for method in METHODS:
                                task.evaluate(*where, method, a, inputs, ys, yt[chosen],
                                              option=f"{minority}/{rare}")
    return task.rows


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("setting", choices=("session", "subject", "split"))
    parser.add_argument("experiment", choices=("main", "size", "batch", "imbalance"))
    parser.add_argument("dataset")
    parser.add_argument("subject", type=int)
    parser.add_argument("--data", required=True)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.subject in EXCLUDED.get(args.dataset, ()):
        parser.error("this participant is excluded, see EXCLUDED")
    start = time.time()
    path = args.output / f"{args.setting}_{args.experiment}_{args.dataset}_{args.subject:03d}.csv"
    if path.exists():
        print(path.name, "exists, 0 errors")
        return
    args.output.mkdir(parents=True, exist_ok=True)
    lock = path.with_suffix(".lock")
    try:
        lock.touch(exist_ok=False)
    except FileExistsError:
        print(path.name, "is running elsewhere, 0 errors")
        return
    try:
        rows = run(args.data, args.setting, args.experiment, args.dataset, args.subject)
    finally:
        lock.unlink()
    with open(path.with_suffix(".tmp"), "w", newline="") as stream:
        writer = csv.DictWriter(stream, FIELDS + list(DISTANCES), restval="")
        writer.writeheader()
        writer.writerows(rows)
    path.with_suffix(".tmp").rename(path)
    print(path.name, len(rows), "rows", sum(bool(r["error"]) for r in rows), "errors", round(time.time() - start, 1), "s")


if __name__ == "__main__":
    main()
