# DA4BCI-Python

[![PyPI](https://img.shields.io/pypi/v/da4bci.svg)](https://pypi.org/project/da4bci/) [![Zenodo DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25343489.svg)](https://doi.org/10.5281/zenodo.25343489) [![Tests](https://github.com/Yiming-S/DA4BCI-Python/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/Yiming-S/DA4BCI-Python/actions/workflows/ci.yml) [![Python version](https://img.shields.io/badge/Python-3.9%2B-2557a7)](#installation) [![MIT license](https://img.shields.io/badge/license-MIT-13795b)](https://github.com/Yiming-S/DA4BCI-Python/blob/main/LICENSE) [![Documentation](https://img.shields.io/badge/docs-website-325570)](https://yiming-s.github.io/DA4BCI-Python/) [![Compare R and Python](https://img.shields.io/badge/R_%2B_Python-validation_guide-535a76)](validation/README.md)

**DA4BCI is a Python package for EEG domain adaptation.** Compare 11 methods for aligning features across sessions or participants and measure the distribution shift before and after alignment.

The [cross-session EEG decoding tutorial](https://yiming-s.github.io/DA4BCI-Python/eeg.html) uses MNE-Python and scikit-learn to train a decoder on one recording and adapt to unlabeled trials from another. The [R package](https://yiming-s.github.io/DA4BCI/) implements the same 11 methods.

**[Documentation website](https://yiming-s.github.io/DA4BCI-Python/)** · [Install](#installation) · [Quick start](#quick-start) · [EEG tutorial](examples/eeg/README.md) · [Methods](#methods) · [Python parameters](docs/parameters.md) · [Benchmarks](benchmark/README.md) · [R version](https://github.com/Yiming-S/DA4BCI) · [Citation](#authors-and-citation)

![CORAL aligns the covariance ellipses of six simulated trials. The three-feature gap falls from 6.111107 to 0.000058.](docs/cover.svg)

The plot shows the first two features of the quick start on identical axes. The ellipses show one standard deviation along the principal axes. The covariance gap uses all three features.

## Installation

With Python 3.9 or later, install the latest release from [PyPI](https://pypi.org/project/da4bci/) and check the installed version.

```bash
python -m pip install da4bci
python -c "import da4bci; print(da4bci.__version__)"
```

Pip installs NumPy, SciPy, scikit-learn and Matplotlib automatically. Wasserstein distance uses SciPy by default. To use the optional POT solver, run `python -m pip install "da4bci[transport]"`.

## Quick start

Start with **two numeric feature matrices**. Each row is a trial. Keep the same columns in the same order. The two domains can have different numbers of trials. For raw EEG files, start with the [feature extraction example](examples/eeg/README.md).

The example changes the scale of three features. CORAL uses unlabeled target trials to align the source covariance with the target covariance.

```python
import numpy as np
from da4bci import domain_adaptation, distance_summary, sigma_med

source = np.array([[1, 2, 3], [2, 0, 1], [3, 2, 0],
                   [2, 4, 1], [0, 2, 3], [1, 1, 4]], dtype=float)
source -= source.mean(axis=0)
target = source * [2.0, 0.5, 1.5]

fit = domain_adaptation(source, target, method="coral")
Xs, Xt = fit["weighted_source_data"], fit["target_data"]

def gap(a, b):
    return np.linalg.norm(np.cov(a.T) - np.cov(b.T), "fro")

print(f"Before {gap(source, target):.6f}  After {gap(Xs, Xt):.6f}")
```

```text
Before 6.111107  After 0.000058
```

The gap is the Frobenius norm of the difference between the sample covariances. **Always pair the two matrices returned by the same call.** CORAL keeps the target unchanged. SA and several other methods transform it.

### Measure distribution shift

Keep the same kernel bandwidth before and after CORAL when comparing maximum mean discrepancy (MMD).

```python
bandwidth = sigma_med(source, target)
for stage, a, b in [("Before", source, target), ("After", Xs, Xt)]:
    m = distance_summary(a, b, sigma=bandwidth, include=["MMD", "Energy"])
    print(f"{stage}  MMD {m['MMD']:.6f}  Energy {m['Energy']:.6f}")
```

| Metric | Before | After CORAL |
| --- | ---: | ---: |
| MMD | 0.207036 | 0.015587 |
| Energy distance | 0.665737 | 0.263359 |

Both distances decrease here. Neither metric measures classification accuracy. The summary also supports `MMD2`, `PAD`, `Geodesic`, `Mahalanobis` and `Wasserstein`. `compute_mmd()` returns MMD squared. `evaluate_shift()` reports MMD with bandwidth 1 and Wasserstein distance.

### Switch methods

Subspace alignment (SA) below returns two 6 × 2 matrices. Comparing either output to the original three-column target would mix different feature spaces.

```python
sa = domain_adaptation(source, target, method="sa", control={"k": 2})
print(sa["weighted_source_data"].shape, sa["target_data"].shape)
```

## Working with EEG

For example, seven channels and two frequency bands give 14 features per trial. Train a classifier on the returned source features and their original labels. Predict on the returned target features. Keep target labels for scoring.

The [EEG tutorial](examples/eeg/README.md) includes 45 trials from three recordings, a ridge LDA baseline, CORAL, SA and PT. After installing the package, run this command from a local copy of this repository. The included feature table works offline.

```sh
python examples/eeg/tutorial.py
```

The example uses an entire unlabeled target run during adaptation. For online use, restrict adaptation to observations available when making each prediction.

### Decode trials as they arrive

`recenter_update()` recenters one trial at a time from the current and earlier trials, without labels. It accepts a feature vector or a trial covariance matrix.

```python
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from da4bci import recenter_init, recenter_update

labels = np.arange(len(source)) % 2  # replace with the source labels
decoder = LinearDiscriminantAnalysis().fit(source - source.mean(axis=0), labels)
state = recenter_init(reference=source.mean(axis=0), weight=5, rate=0.05)
for trial in target:
    step = recenter_update(state, trial)
    state = step["state"]
    prediction = decoder.predict(step["output"][None])
```

The [parameter guide](docs/parameters.md#online-recentering) shows the same for covariance matrices.

## Methods

[Choose a method](https://yiming-s.github.io/DA4BCI-Python/choose.html) · [Python parameters](docs/parameters.md)

Call `domain_adaptation()` with the argument shown below. Here `p` is the input feature count. The output column count applies to both matrices. None of the eleven methods requires target class labels.

| Method | Argument | When to use it | Source labels | Target transformed | Columns |
| --- | --- | --- | --- | --- | --- |
| Correlation Alignment | `coral` | Means, variances or correlations change | No | No | p |
| Subspace Alignment | `sa` | Principal directions change | No | Yes | Up to k |
| Transfer Component Analysis | `tca` | Learn shared kernel components | No | Yes | Up to k |
| Maximum Independence Domain Adaptation | `mida` | Control dependence on domain identity | No | Yes | Up to k |
| Geodesic Flow Kernel | `gfk` | Integrate between PCA subspaces | No | Yes | p |
| Riemannian Distance alignment | `rd` | Rotate covariance eigenvectors | No | No | p |
| Parallel Transport | `pt` | Align the mean and shrinkage covariance | No | No | p |
| Aligned Riemannian Transport | `art` | Transport shrinkage covariance estimates | No | No | p |
| Optimal Transport | `ot` | Map observations via a transport plan | No | No | p |
| Multi-step adaptation | `m3d` | Refine alignment using class structure | Yes | Yes | Final projection size |
| Label-shift centering | `lsc` | Remove a mean shift when the target has other class proportions | Yes | Yes | p |

- M3D and LSC take `control = {"source_labels": y}` with one label per source observation.
- LSC only helps when the classes are well separated. On six EEG datasets not used to design it, LSC gained about 3 points of balanced accuracy over centering across sessions for participants decoded above 80%, with an 80:20 target. For most participants it gave the same accuracy as centering ([benchmark](benchmark/real_eeg/README.md)).
- MIDA penalizes dependence on the domain by default. To reward it instead, use `control = {"max": True}`, the default up to version 0.2.0.
- For OT, check `converged` and `residual` before using the output. The selected regularization is returned as `epsilon`.

## Validation and reproducibility

[Compare R and Python](validation/README.md) on identical features or start from the same EDF recordings. The [synthetic benchmark](https://github.com/Yiming-S/DA4BCI-Python/tree/main/benchmark) measures changes in feature distributions. Compare decoders on held-out labels when choosing a method, especially if the methods change scale or dimension.

To reproduce an analysis, record the package and dependency versions. To install an exact version, name it, for example `python -m pip install da4bci==0.4.0`.

For a development snapshot, install Git and replace `<sha>` with the full commit ID in `python -m pip install "git+https://github.com/Yiming-S/DA4BCI-Python.git@<sha>"`.

## Development and support

From the root of a local clone, run the following commands.

```bash
python -m pip install -e ".[dev]"
python -m pytest -q
```

The [benchmark guide](benchmark/README.md) describes the data, settings, limitations and results for ten of the methods. It does not include LSC.

Report issues with a minimal simulated example, input dimensions and package versions in [GitHub Issues](https://github.com/Yiming-S/DA4BCI-Python/issues).

## Authors and citation

- [Yiming Shen](https://yimings.com.cn) (maintainer) · [ORCID](https://orcid.org/0009-0004-6282-3755) · sym0574@gmail.com
- David Degras · david.degras@umb.edu

If you used the Python package, cite the archived release and give the version. This DOI covers all versions.

> Shen, Y., & Degras, D. (2026). *DA4BCI-Python* (v0.4.0) [Computer software]. Zenodo. [https://doi.org/10.5281/zenodo.25343489](https://doi.org/10.5281/zenodo.25343489)

[All versions on Zenodo](https://doi.org/10.5281/zenodo.25343489) · [Version 0.4.0](https://doi.org/10.5281/zenodo.25763114) · [Citation metadata](https://github.com/Yiming-S/DA4BCI-Python/blob/main/CITATION.cff)

[Project page](https://yimings.com.cn/portfolio/2026-python-package-da4bci/) · [Changes](https://github.com/Yiming-S/DA4BCI-Python/blob/main/CHANGELOG.md) · [MIT license](https://github.com/Yiming-S/DA4BCI-Python/blob/main/LICENSE)
