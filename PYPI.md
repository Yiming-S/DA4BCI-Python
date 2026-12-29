# DA4BCI

Compare eleven domain adaptation methods for EEG features across recording sessions or participants. The package accepts two numeric matrices with one trial per row and the same features in the same order. The two recordings can contain different numbers of trials.

## Installation

Use Python 3.9 or later.

```sh
python -m pip install da4bci
```

For the optional POT backend for Wasserstein distance, install `da4bci[transport]`. The default installation uses SciPy when POT is unavailable.

## Align two recordings

This example uses simulated features. CORAL aligns the mean and covariance of the source with those of the target.

```python
import numpy as np
from da4bci import domain_adaptation, distance_summary, sigma_med

rng = np.random.default_rng(42)
source = rng.normal(size=(60, 3))
target = rng.normal(size=(45, 3)) * [2.0, 0.5, 1.5]
fit = domain_adaptation(source, target, method="coral")
a, b = fit["weighted_source_data"], fit["target_data"]

bandwidth = sigma_med(source, target)
for x, y in [(source, target), (a, b)]:
    print(distance_summary(x, y, sigma=bandwidth, include=["MMD", "Energy"]))
```

Use both matrices returned by the same call. For example, subspace alignment can change the number of columns in both matrices. To evaluate classification, train on the returned source matrix and its labels, predict on the returned target matrix, and use target labels only for scoring.

## Examples and documentation

- [EEG tutorial with derived features and optional EDF extraction](https://github.com/Yiming-S/DA4BCI-Python/blob/main/examples/eeg/README.md)
- [Documentation website with one page per method](https://yiming-s.github.io/DA4BCI-Python/)
- [Method parameters, label requirements and output dimensions](https://github.com/Yiming-S/DA4BCI-Python/blob/main/docs/parameters.md)
- [R and Python validation](https://github.com/Yiming-S/DA4BCI-Python/blob/main/validation/README.md)
- [R implementation](https://github.com/Yiming-S/DA4BCI)
- [Software citation](https://github.com/Yiming-S/DA4BCI-Python/blob/main/CITATION.cff)

The tutorials and benchmark data are available in the linked repositories. The Python package includes the numerical methods, metrics and plotting functions.
