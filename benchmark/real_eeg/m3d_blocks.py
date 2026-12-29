"""Why did M3D fail on short target blocks? Compare a first stage with and without a cap on its components.

The second stage (SA) keeps at most one component fewer than the number of target trials. In the version that was
benchmarked, the first stage did not know this limit. Both component counts are passed explicitly here, so the result
does not depend on the default of the installed version.

    python m3d_blocks.py DATA OUTPUT.csv WORKERS
"""
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score

from da4bci import domain_adaptation
from run import BLOCKS, DATASETS, aligned_source, classifier, features, pairs, participants

DATA = sys.argv[1]
COUNT = 8  # blocks per session


def default_size(a, b):
    """The component count that the benchmarked M3D picked: 90% of the variance, at most 30."""
    x = np.vstack([a, b])
    scale = x.std(axis=0)
    values = np.linalg.svd((x - x.mean(axis=0)) / np.where(scale == 0, 1, scale), compute_uv=False) ** 2
    return min(int(np.argmax(np.cumsum(values) / values.sum() >= 0.9)) + 1, 30)


def one(problem):
    warnings.filterwarnings("ignore")
    dataset, subject = problem
    rows = []
    for target, groups, ys, ct, yt in list(pairs(DATA, dataset, subject, "session"))[:2]:
        a, b = features("ts", aligned_source(groups, "raw"), ys, ct)
        for length in BLOCKS:
            blocks = [np.arange(i * length, (i + 1) * length) for i in range(min(COUNT, len(yt) // length))]
            if len(blocks) < 2 or len(np.unique(yt[np.concatenate(blocks)])) < 2:
                continue
            for method in ("none", "uncapped", "capped"):
                score = []
                for i in blocks:
                    x, z = a, b[i]
                    if method != "none":
                        size = default_size(a, b[i])
                        if method == "capped":
                            size = min(size, length - 1)
                        control = dict(source_labels=ys, stage1=dict(method="tca", control=dict(k=size)))
                        out = domain_adaptation(a, b[i], "m3d", control)
                        x, z = out["weighted_source_data"], out["target_data"]
                    score.append(classifier("lda").fit(x, ys).decision_function(z))
                truth = yt[np.concatenate(blocks)]
                rows.append(dict(dataset=dataset, subject=subject, target=target, length=length, method=method,
                                 accuracy=balanced_accuracy_score(truth, np.concatenate(score) > 0)))
    return rows


if __name__ == "__main__":
    from analyze import contrasts
    with ProcessPoolExecutor(int(sys.argv[3])) as pool:
        problems = [(d, s) for d in DATASETS for s in participants(DATA, d)]
        frame = pd.DataFrame([row for part in pool.map(one, problems) for row in part])
    people = frame.groupby(["dataset", "subject", "length", "method"], as_index=False)["accuracy"].mean()
    table = contrasts(people.rename(columns=dict(accuracy="score")), "none", ["uncapped", "capped"], ["length"])
    table.to_csv(sys.argv[2], index=False, float_format="%.6g")
    print(table.round(4).to_string())
