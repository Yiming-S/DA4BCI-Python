"""Does label-shift centering (LSC) keep the gain of centering when the target classes are imbalanced?

LSC was designed on simulated data and on the three datasets in DEVELOPMENT. This plan was fixed before the other
six datasets were used:
- Primary: LSC minus centering in 80:20 targets without covariance alignment, on the six other datasets, for each
  problem and feature. Holm's correction covers these four contrasts.
- Secondary: the same in 50:50 targets, in the complete target session and in its consecutive blocks of 20 trials;
  after Euclidean alignment; and the bias of the source classifier tuned by information maximization, as in the
  baselines of SPDIM (Li et al., 2025).
Targets are subsampled as in run.py. Target labels are used for this and for scoring only.

    python lsc.py run DATA RESULTS          # one process; finished participants are skipped
    python lsc.py table RESULTS OUTPUT.csv
"""
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from pyriemann.geometry.mean import mean_riemann
from pyriemann.tangentspace import tangent_space
from scipy.optimize import minimize_scalar
from scipy.special import expit
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

from analyze import DATASETS, holm, pooled
from da4bci.methods.lsc import domain_adaptation_lsc
from run import SEED, align, aligned_source, classifier, csp_filters, pairs

DEVELOPMENT = ("BNCI2014_001", "BNCI2014_004", "Zhou2016")
METHODS = ("none", "center", "im", "lsc")


def fitted_features(kind, train, y):
    """The features of run.py, with the transform kept for several targets."""
    if kind == "csp":
        w = csp_filters(train, y)
        raw = lambda c: np.log(np.einsum("ji,njk,ki->ni", w, c, w))
    else:
        reference = mean_riemann(train, tol=1e-7, maxiter=100)
        raw = lambda c: tangent_space(c, reference)
    x = raw(train)
    mean, scale = x.mean(axis=0), x.std(axis=0, ddof=1)
    scale[scale < 1e-12] = 1.0
    return (x - mean) / scale, lambda c: (raw(c) - mean) / scale


def information_maximization(score):
    """Threshold with confident but, on average, balanced class probabilities."""
    entropy = lambda p: -(p * np.log(p + 1e-12) + (1 - p) * np.log(1 - p + 1e-12))
    loss = lambda t: entropy(expit(score - t)).mean() - entropy(expit(score - t).mean())
    grid = np.linspace(*np.quantile(score, [0.05, 0.95]), 41)
    best, step = grid[np.argmin([loss(t) for t in grid])], grid[1] - grid[0]
    return minimize_scalar(loss, bounds=(best - step, best + step), method="bounded").x if step > 0 else best


def predict(method, a, ys, b, model):
    """Scores of the target trials; model is the classifier trained without adaptation."""
    if method == "none":
        return model.decision_function(b), np.nan, 1
    if method == "center":
        return classifier("lda").fit(a - a.mean(axis=0), ys).decision_function(b - b.mean(axis=0)), np.nan, 1
    if method == "im":
        score = model.decision_function(b)
        return score - information_maximization(score), np.nan, 1
    out = domain_adaptation_lsc(a, ys, b)
    score = classifier("lda").fit(out["weighted_source_data"], ys).decision_function(out["target_data"])
    return score, out["target_priors"][1], int(out["converged"])


def targets(yt, subject, target):
    """Yield the name and the blocks of trials of each version of the target session."""
    yield "all", [np.arange(len(yt))]
    if len(yt) >= 40:
        yield "blocks20", [np.arange(i, i + 20) for i in range(0, len(yt) - 19, 20)]
    rng = np.random.default_rng([SEED, subject, target])
    groups = [np.flatnonzero(yt == k) for k in (0, 1)]
    total = int(min(len(g) for g in groups) / 0.8)
    for minority in (0.5, 0.2):
        for rare in (0, 1):
            counts = [0, 0]
            counts[rare] = int(round(total * minority))
            counts[1 - rare] = total - counts[rare]
            yield f"{minority}/{rare}", [np.sort(np.concatenate([
                rng.permutation(g)[:n] for g, n in zip(groups, counts)]))]


def one(folder, setting, dataset, subject):
    rows, problems = [], list(pairs(folder, dataset, subject, setting))
    _, groups, ys, _, _ = problems[0]  # every target of a participant has the same source
    for alignment in ("raw", "ea"):
        source = aligned_source(groups, alignment)
        for feature in ("csp", "ts"):
            a, transform = fitted_features(feature, source, ys)
            model = classifier("lda").fit(a, ys)
            for target, _, _, ct, yt in problems:
                for option, blocks in targets(yt, subject, target):
                    truth = yt[np.concatenate(blocks)]
                    inputs = [transform(align(ct[i], alignment)) for i in blocks]
                    for method in METHODS:
                        parts = [predict(method, a, ys, b, model) for b in inputs]
                        score = np.concatenate([p[0] for p in parts])
                        rows.append(dict(setting=setting, dataset=dataset, subject=subject, target=target,
                                         alignment=alignment, feature=feature, option=option, method=method,
                                         accuracy=balanced_accuracy_score(truth, score > 0),
                                         auc=roc_auc_score(truth, score), n_target=len(truth),
                                         share=(truth == 1).mean(), estimate=np.mean([p[1] for p in parts]),
                                         converged=np.mean([p[2] for p in parts])))
    return rows


def run(folder, output):
    warnings.filterwarnings("ignore")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    for dataset in DATASETS:
        for path in sorted(Path(folder).glob(f"{dataset}_*.npz")):
            subject = int(path.stem.rsplit("_", 1)[1])
            for setting in ("session", "subject"):
                done = output / f"{setting}_{dataset}_{subject:03d}.csv"
                if done.exists() or (setting, dataset) == ("subject", "Zhou2020"):
                    continue
                start = time.time()
                pd.DataFrame(one(folder, setting, dataset, subject)).to_csv(done.with_suffix(".tmp"), index=False)
                done.with_suffix(".tmp").rename(done)
                print(done.name, round(time.time() - start, 1), "s", flush=True)
                time.sleep(0.2)


def table(folder, output):
    frame = pd.concat([pd.read_csv(p) for p in sorted(Path(folder).glob("*.csv"))])
    frame["option"] = frame.option.str.replace(r"/\d$", "", regex=True)  # average over which class is rare
    keys = ["setting", "alignment", "feature", "option"]
    people = frame.groupby(keys + ["dataset", "subject", "method"], as_index=False)[["accuracy", "auc"]].mean()
    rows = []
    for name, part in (("confirmation", people[~people.dataset.isin(DEVELOPMENT)]),
                       ("development", people[people.dataset.isin(DEVELOPMENT)])):
        for key, group in part.groupby(keys):
            for outcome in ("accuracy", "auc"):
                wide = group.pivot_table(index=["dataset", "subject"], columns="method", values=outcome)
                for method, base in (("lsc", "center"), ("im", "center"), ("lsc", "im"), ("lsc", "none"),
                                     ("center", "none")):
                    levels = wide.groupby("dataset").mean().mean()
                    rows.append(dict(data=name, **dict(zip(keys, key)), outcome=outcome, method=method, base=base,
                                     method_mean=levels[method], base_mean=levels[base],
                                     **pooled((wide[method] - wide[base]).dropna())))
    out = pd.DataFrame(rows)
    primary = ((out.data == "confirmation") & (out.outcome == "accuracy") & (out.alignment == "raw")
               & (out.option == "0.2") & (out.method == "lsc") & (out.base == "center"))
    out["p_holm"] = np.nan
    out.loc[primary, "p_holm"] = holm(out.loc[primary, "p"].to_numpy())
    out.to_csv(output, index=False, float_format="%.6g")
    print(out[primary].round(4).to_string())


if __name__ == "__main__":
    {"run": run, "table": table}[sys.argv[1]](*sys.argv[2:])
