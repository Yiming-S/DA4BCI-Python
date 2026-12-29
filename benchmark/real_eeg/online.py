"""Does online recentering keep the gain of alignment when each trial is decoded as it arrives?

Online recentering uses the current and earlier target trials only, in recording order. The starting weight and the
smallest step (rate) were chosen on the datasets in DEVELOPMENT; everything else was fixed before the other six
datasets were used:
- Primary: online Riemannian recentering of the covariance matrices minus no adaptation, on the six other datasets,
  for each problem and feature. Holm's correction covers these four contrasts.
- Secondary: online minus batch recentering, which needs the complete target session; the start from the first trial;
  online centering of the features; Euclidean instead of Riemannian means; and the first 20 trials.

    python online.py run DATA RESULTS [development]   # one process; finished participants are skipped
    python online.py table RESULTS OUTPUT.csv
"""
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from pyriemann.geometry.mean import mean_riemann
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

from analyze import DATASETS, holm, pooled
from da4bci import recenter_init, recenter_update
from lsc import DEVELOPMENT, fitted_features
from run import align, aligned_source, classifier, pairs

GRID = [(w, r) for w in (None, 5, 10, 20, 40) for r in (0, 0.02, 0.05)]
CHOSEN = (5, 0.05)  # (weight, rate) with the highest mean accuracy of the three uses on the development datasets
SPANS = {"all": slice(None), "first20": slice(0, 20), "after20": slice(20, None)}


def stream(xs, start, weight, rate, metric="riemann"):
    state = recenter_init(None if weight is None else start, weight, rate, metric)
    out = np.empty_like(xs)
    for i, x in enumerate(xs):
        step = recenter_update(state, x)
        state, out[i] = step["state"], step["output"]
    return out


def one(folder, setting, dataset, subject, configs):
    rows, problems = [], list(pairs(folder, dataset, subject, setting))
    _, groups, ys, _, _ = problems[0]  # every target of a participant has the same source
    sources = {kind: aligned_source(groups, kind) for kind in ("raw", "ea", "ra")}
    start = {"riemann": mean_riemann(sources["raw"], tol=1e-7, maxiter=100), "euclid": sources["raw"].mean(axis=0)}
    streams = {}  # recentered covariances do not depend on the feature
    for feature in ("csp", "ts"):
        fits = {}
        for kind, source in sources.items():
            a, transform = fitted_features(feature, source, ys)
            fits[kind] = transform, classifier("lda").fit(a, ys)
        for target, _, _, ct, yt in problems:
            transform, model = fits["raw"]
            b = transform(ct)
            scores = {"none": model.decision_function(b), "center": model.decision_function(b - b.mean(axis=0))}
            for kind in ("ea", "ra"):
                scores[kind] = fits[kind][1].decision_function(fits[kind][0](align(ct, kind)))
            for weight, rate in configs:
                tag = f"_{weight}_{rate}"
                scores["online_center" + tag] = model.decision_function(stream(b, np.zeros(b.shape[1]), weight, rate))
                for kind, metric in (("ra", "riemann"), ("ea", "euclid")):
                    key = target, kind, weight, rate
                    if key not in streams:
                        streams[key] = stream(ct, start[metric], weight, rate, metric)
                        if kind == "ea":  # run.align() passes c x c factors as trials, divided by c - 1
                            streams[key] *= ct.shape[1] - 1
                    scores[f"online_{kind}" + tag] = fits[kind][1].decision_function(fits[kind][0](streams[key]))
            for method, score in scores.items():
                for span, part in SPANS.items():
                    truth = yt[part]
                    if len(np.unique(truth)) == 2:
                        rows.append(dict(setting=setting, dataset=dataset, subject=subject, target=target,
                                         feature=feature, span=span, method=method, n_target=len(truth),
                                         accuracy=balanced_accuracy_score(truth, score[part] > 0),
                                         auc=roc_auc_score(truth, score[part])))
    return rows


def run(folder, output, phase=""):
    warnings.filterwarnings("ignore")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    configs = GRID if phase == "development" else [CHOSEN, (None, 0)]
    for dataset in DEVELOPMENT if phase == "development" else DATASETS:
        for path in sorted(Path(folder).glob(f"{dataset}_*.npz")):
            subject = int(path.stem.rsplit("_", 1)[1])
            for setting in ("session", "subject"):
                done = output / f"{setting}_{dataset}_{subject:03d}.csv"
                if done.exists() or (setting, dataset) == ("subject", "Zhou2020"):
                    continue
                begin = time.time()
                rows = one(folder, setting, dataset, subject, configs)
                pd.DataFrame(rows).to_csv(done.with_suffix(".tmp"), index=False)
                done.with_suffix(".tmp").rename(done)
                print(done.name, round(time.time() - begin, 1), "s", flush=True)
                time.sleep(0.2)


def table(folder, output):
    frame = pd.concat([pd.read_csv(p) for p in sorted(Path(folder).glob("*.csv"))])
    chosen, first = "_{}_{}".format(*CHOSEN), "_None_0"
    frame["method"] = frame.method.str.replace(chosen, "", regex=False).str.replace(first, "_first", regex=False)
    keys = ["setting", "feature", "span"]
    people = frame.groupby(keys + ["dataset", "subject", "method"], as_index=False)[["accuracy", "auc"]].mean()
    contrasts = [(f"online_{k}", base) for k in ("ra", "ea", "center") for base in ("none", k, f"online_{k}_first")]
    contrasts += [(k, "none") for k in ("ra", "ea", "center")] + [("online_ra", "online_center"),
                                                                 ("online_ra", "online_ea")]
    rows = []
    for name, part in (("confirmation", people[~people.dataset.isin(DEVELOPMENT)]),
                       ("development", people[people.dataset.isin(DEVELOPMENT)])):
        for key, group in part.groupby(keys):
            for outcome in ("accuracy", "auc"):
                wide = group.pivot_table(index=["dataset", "subject"], columns="method", values=outcome)
                levels = wide.groupby("dataset").mean().mean()
                for method, base in contrasts:
                    rows.append(dict(data=name, **dict(zip(keys, key)), outcome=outcome, method=method, base=base,
                                     method_mean=levels[method], base_mean=levels[base],
                                     **pooled((wide[method] - wide[base]).dropna())))
    out = pd.DataFrame(rows)
    primary = ((out.data == "confirmation") & (out.outcome == "accuracy") & (out.span == "all")
               & (out.method == "online_ra") & (out.base == "none"))
    out["p_holm"] = np.nan
    out.loc[primary, "p_holm"] = holm(out.loc[primary, "p"].to_numpy())
    out.to_csv(output, index=False, float_format="%.6g")
    print(out[primary].round(4).to_string())


if __name__ == "__main__":
    {"run": run, "table": table}[sys.argv[1]](*sys.argv[2:])
