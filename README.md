# DA4BCI-Python

EEG features can shift between recording sessions or participants, making it harder to reuse a trained decoder. **DA4BCI-Python lets you compare 10 domain adaptation methods in Python and measure the shift before and after alignment.**

[Quick start](#quick-start) · [Methods](#methods) · [Synthetic benchmark](benchmark/README.md) · [DA4BCI](https://github.com/Yiming-S/DA4BCI) · [Citation](https://github.com/Yiming-S/DA4BCI-Python/blob/main/CITATION.cff)

![Source and target EEG features from two sessions and example alignment methods](docs/cover.svg)

## Installation

Use Python 3.9 or later. From a terminal with Git installed, run

```bash
python -m pip install git+https://github.com/Yiming-S/DA4BCI-Python.git
```

The package installs NumPy, SciPy, scikit-learn and Matplotlib. POT is an optional accelerator for Wasserstein distance. SciPy provides the fallback.

## Quick start

Start after feature extraction, before training or evaluating a classifier. Use two numeric matrices with one observation per row and the same features in the same column order. The source contains earlier recordings. The target contains the recordings you want to adapt to.

This example changes the scales of three features. CORAL uses unlabeled target observations to match the source covariance to the target covariance.

```python
import numpy as np
from da4bci import domain_adaptation, distance_summary, sigma_med

# Six simulated trials per session, with the same three features.
source = np.array([[1, 2, 3], [2, 0, 1], [3, 2, 0],
                   [2, 4, 1], [0, 2, 3], [1, 1, 4]], dtype=float)
source -= source.mean(axis=0)
target = source * [2.0, 0.5, 1.5]
fit = domain_adaptation(source, target, method="coral", control={"lambda": 1e-5})
aligned = fit["weighted_source_data"]

def gap(x):
    return np.linalg.norm(np.cov(x.T) - np.cov(target.T), "fro")

print(f"Before {gap(source):.6f}  After {gap(aligned):.6f}")
```

```text
Before 6.111107  After 0.000876
```

The gap is the Frobenius norm of the difference between the two sample covariance matrices. A value of zero means that the covariances match. For other methods, use both returned matrices, `weighted_source_data` and `target_data`, since some methods transform both domains.

## Measure distribution shift

`distance_summary()` compares one pair of matrices. Use the same kernel bandwidth before and after alignment to compare maximum mean discrepancy (MMD).

```python
bandwidth = sigma_med(source, target)
for x in (source, aligned):
    print(distance_summary(x, target, sigma=bandwidth, include=["MMD", "Energy"]))
```

| Metric | Before | After CORAL |
| --- | ---: | ---: |
| MMD | 0.207036 | 0.173156 |
| Energy distance | 0.665737 | 0.693489 |

The covariance gap and MMD decrease, while energy distance increases. To measure decoder performance, compare predictions with and without adaptation on held-out labels. Restrict target data to features available at the intended prediction time.

The summary also supports `MMD2` (squared MMD), `PAD`, `Geodesic`, `Mahalanobis` and `Wasserstein`. Use `compute_distance_matrix()` for pairwise Euclidean distances. `evaluate_shift()` reports MMD with bandwidth 1 and Wasserstein distance. `compute_mmd()` returns MMD squared.

## Methods

Call `domain_adaptation()` with a lowercase `method` value. For a first comparison, try CORAL for covariance shifts and SA for subspace shifts.

| Method | Argument | Main operation |
| --- | --- | --- |
| Correlation Alignment | `"coral"` | Match the target covariance. |
| Subspace Alignment | `"sa"` | Align principal subspaces. |
| Transfer Component Analysis | `"tca"` | Learn shared kernel components. |
| Maximum Independence Domain Adaptation | `"mida"` | Control dependence on domain labels. |
| Geodesic Flow Kernel | `"gfk"` | Integrate along a path between subspaces. |
| Riemannian Distance alignment | `"rd"` | Rotate covariance eigenvectors. |
| Parallel Transport | `"pt"` | Transport the source covariance and match the target mean. |
| Aligned Riemannian Transport | `"art"` | Align features using shrinkage estimates and Riemannian transport. |
| Optimal Transport | `"ot"` | Map observations using a regularized transport plan. Check `converged` and `residual`. |
| Manifold-based Multi-step Domain Adaptation | `"m3d"` | Refine alignment using source labels and target pseudo-labels. |

OT now selects regularization from the data and allows 1,000 iterations. Check the returned `epsilon`, `converged` and `residual` before using the result. To reproduce the earlier settings, specify `eps` of 0.05 and `maxit` of 500.

For M3D, pass `control = {"source_labels": y}` with one label per source row. For MIDA, use `control = {"max": False}` to penalize domain dependence. The historical default emphasizes dependence. See the [method selection guide](https://github.com/Yiming-S/DA4BCI/blob/main/ALGORITHM_SELECTION_GUIDE.md) for input formats and method assumptions.

## Development and support

From the root of a local clone, run the following commands.

```bash
python -m pip install -e ".[dev]"
python -m pytest -q
```

The [R and Python comparison](validation/README.md) checks the two local implementations on the same simulated inputs and optional EEG features.

The [benchmark guide](benchmark/README.md) describes the data, settings, limitations and results for all ten methods. A quick run writes to a separate directory.

Report issues with a minimal simulated example, input dimensions and package versions in [GitHub Issues](https://github.com/Yiming-S/DA4BCI-Python/issues).

## Authors and citation

- [Yiming Shen](https://yimings.com.cn) (maintainer) · [ORCID](https://orcid.org/0009-0004-6282-3755) · yiming.shen001@umb.edu
- David Degras · david.degras@umb.edu

Use the [software citation](https://github.com/Yiming-S/DA4BCI-Python/blob/main/CITATION.cff) and record the exact commit used for an analysis.

[Project page](https://yimings.com.cn/portfolio/2026-python-package-da4bci/) · [Changes](https://github.com/Yiming-S/DA4BCI-Python/blob/main/CHANGELOG.md) · [MIT license](https://github.com/Yiming-S/DA4BCI-Python/blob/main/LICENSE)
