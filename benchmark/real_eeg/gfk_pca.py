"""Is the gain of GFK across participants a gain of adaptation or of dimension reduction?

Centered tangent space features, cross-participant problem. GFK is compared with a plain principal component projection
that is fitted on the pooled unlabeled trials of both domains.

    python gfk_pca.py DATA OUTPUT.csv WORKERS
"""
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

from run import adapt, aligned_source, classifier, features, pairs

DATA = sys.argv[1]


def one(path):
    warnings.filterwarnings("ignore")
    dataset, subject = path.stem.rsplit("_", 1)
    rows = []
    for target, groups, ys, ct, yt in pairs(DATA, dataset, int(subject), "subject"):
        a, b = features("ts", aligned_source(groups, "raw"), ys, ct)
        b = b - b.mean(axis=0)
        axes = np.linalg.svd(np.vstack([a, b]), full_matrices=False)[2]
        inputs = {"center": (a, b), "gfk": adapt("gfk", a, b, ys)[:2]}
        for count in (10, 20):
            inputs[f"pca{count}"] = a @ axes[:count].T, b @ axes[:count].T
        for method, (x, z) in inputs.items():
            score = classifier("lda").fit(x, ys).decision_function(z)
            rows.append(dict(dataset=dataset, subject=int(subject), method=method,
                             accuracy=balanced_accuracy_score(yt, score > 0), auc=roc_auc_score(yt, score)))
    return rows


if __name__ == "__main__":
    from analyze import contrasts
    paths = [p for p in sorted(Path(DATA).glob("*.npz")) if not p.stem.startswith("Zhou2020")]
    with ProcessPoolExecutor(int(sys.argv[3])) as pool:
        frame = pd.DataFrame([row for part in pool.map(one, paths) for row in part])
    tables = []
    for measure in ("accuracy", "auc"):
        people = frame.assign(measure=measure).rename(columns={measure: "score"})
        tables.append(contrasts(people, "center", ["gfk", "pca10", "pca20"], ["measure"]))
        tables.append(contrasts(people, "gfk", ["pca10", "pca20"], ["measure"]))
    table = pd.concat(tables)
    table.to_csv(sys.argv[2], index=False, float_format="%.6g")
    print(table[["measure", "method", "base", "mean", "low", "high", "p", "k", "participants"]].round(4).to_string())
