"""Find recordings that a dataset contains twice.

Two trials are close when their covariances agree in all channel correlations and relative channel amplitudes. Strong
artifacts also make trials of one session look alike, but at every distance in time. A copied recording repeats the
trials in the same order. A pair of sessions is therefore reported if at least ten close pairs share one offset between
the trial numbers and these are more than half of all close pairs.

    python duplicates.py DATA OUTPUT.csv
"""
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from run import DATASETS

CLOSE = 0.004  # squared distance, relative to the squared lengths of the two centered vectors
STEP = 1000


def describe(cov):
    """Correlations between channels and log channel amplitudes, both free of the unit."""
    scale = np.sqrt(np.diagonal(cov, axis1=1, axis2=2))
    first, second = np.triu_indices(cov.shape[1], 1)
    level = np.log(scale)
    return np.hstack([(cov / (scale[:, :, None] * scale[:, None, :]))[:, first, second],
                      level - level.mean(axis=1, keepdims=True)]).astype("f4")


def close_pairs(x):
    x = x - x.mean(axis=0)
    length = (x ** 2).sum(axis=1)
    for start in range(0, len(x), STEP):
        block, rest = x[start:start + STEP], x[start:]
        total = length[start:start + STEP, None] + length[None, start:]
        near = total - 2 * block @ rest.T < CLOSE * total
        near[np.tril_indices(len(block))] = False
        for i, j in zip(*np.nonzero(near)):
            yield start + i, start + j


def search(folder, dataset):
    groups = defaultdict(list)  # montages of different size cannot be compared
    for path in sorted(Path(folder).glob(f"{dataset}_*.npz")):
        with np.load(path) as z:
            cov, y, session = z["cov"], z["y"], z["session"]
        number = np.concatenate([np.arange((session == s).sum()) for s in np.unique(session)])
        info = pd.DataFrame(dict(subject=int(path.stem.split("_")[-1]), session=session + 1, number=number, y=y))
        groups[cov.shape[1]].append((describe(cov), info))
    rows = []
    for parts in groups.values():
        info = pd.concat([p[1] for p in parts], ignore_index=True).to_numpy()
        found = defaultdict(list)
        for i, j in close_pairs(np.concatenate([p[0] for p in parts])):
            found[tuple(info[i, :2]) + tuple(info[j, :2])].append((info[j, 2] - info[i, 2], info[i, 3] != info[j, 3]))
        for key, pairs in found.items():
            offset, count = Counter(p[0] for p in pairs).most_common(1)[0]
            if count >= 10 and count > len(pairs) / 2:
                rows.append((dataset, *key, count, offset, sum(p[1] for p in pairs if p[0] == offset)))
    return rows


if __name__ == "__main__":
    names = "dataset subject session copy_subject copy_session trials offset labels_differ".split()
    table = pd.DataFrame([row for dataset in DATASETS for row in search(sys.argv[1], dataset)], columns=names)
    table.sort_values(names[:5]).to_csv(sys.argv[2], index=False)
    print(table.to_string())
