"""Time each method on simulated features. Run on an idle machine."""
import sys
import time

import numpy as np
import pandas as pd

from run import METHODS, adapt

rows = []
rng = np.random.default_rng(0)
for n_source, n_target, width in ((150, 150, 6), (150, 150, 231), (1000, 150, 231), (120, 120, 861)):
    mix = rng.normal(size=(width, width)) / np.sqrt(width) + np.eye(width)
    a, b = rng.normal(size=(n_source, width)) @ mix, rng.normal(size=(n_target, width)) @ mix + 0.3
    y = (a[:, 0] > 0).astype(int)
    for method in METHODS[3:]:
        taken = []
        for _ in range(3):
            start = time.perf_counter()
            adapt(method, a, b, y)
            taken.append(time.perf_counter() - start)
        rows.append(dict(method=method, n_source=n_source, n_target=n_target, width=width, seconds=np.median(taken)))
table = pd.DataFrame(rows)
table.to_csv(sys.argv[1], index=False, float_format="%.4g")
print(table.pivot(index="method", columns=["n_source", "width"], values="seconds").round(3).to_string())
