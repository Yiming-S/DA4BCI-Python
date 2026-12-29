# Python method parameters

Use `domain_adaptation(source, target, method="sa", control=None)`. The source and target must be finite numeric matrices with the same ordered features. Let `ns` and `nt` be the row counts, `p` the number of columns and `n = ns + nt`. The output dictionary keeps the source and target row order. Always use the two returned matrices together.

```python
import numpy as np
from da4bci import domain_adaptation, distance_summary, sigma_med

rng = np.random.default_rng(20)
source = rng.normal(size=(24, 5))
target = rng.normal(size=(18, 5)) * [1, 2, 1, 0.5, 1]
fit = domain_adaptation(source, target, method="sa", control={"k": 3})
a, b = fit["weighted_source_data"], fit["target_data"]
assert a.shape == (24, 3) and b.shape == (18, 3)
print(distance_summary(a, b, sigma=sigma_med(a, b), include=["MMD", "Energy"]))
```

## Controls accepted by the [dispatcher](../src/da4bci/methods/__init__.py)

The last column applies to both outputs. Pass the keys below in the `control` dictionary. Only M3D and LSC require source class labels. None requires target labels.

| Method | Defaults | Use | Output columns |
| --- | --- | --- | --- |
| `sa` | `k=10` | Align standardized principal subspaces. Use at least two rows per domain. | min(k, p, ns−1, nt−1) |
| `coral` | `lambda=None, center=True` | Regularize covariance estimates. Use either `{"lambda": 1e-4}` or `{"lam": 1e-4}`. The default is 1e-5, multiplied by the mean variance when this is below 1. CORAL also matches the target mean. Set `center=False` to map the uncentered source, as versions up to 0.3.0 did. | p |
| `tca` | `k=10, sigma=None, mu=1` | Choose component count, Gaussian kernel bandwidth and positive regularization. | up to min(k, n) |
| `mida` | `k=10, sigma=None, mu=0.1, max=False` | Set the component count, bandwidth and positive variance weight. The default penalizes dependence on domain identity. Set `max=True` to reward it, as versions up to 0.2.0 did. | up to min(k, n) |
| `gfk` | `dim_subspace=10` | Choose the internal subspace size. Use a value below p: with `dim_subspace` equal to p, GFK only multiplies all features by the same factor. GFK does not remove a mean difference, so center each domain first. | p |
| `rd` | None | Rotate the source covariance axes. | p |
| `pt` | None | Align the mean and shrinkage covariance. | p |
| `art` | None | Transport shrinkage covariance estimates. | p |
| `ot` | `eps=None, maxit=1000, tol=1e-7, cost="sqeuclidean"` | Choose entropic regularization, iteration limit, tolerance and cost. The other cost is `"euclidean"`. | p |
| `m3d` | `source_labels` required | Supply one class per source trial. See below for the two stages. | final projection size, at most n |
| `lsc` | `source_labels` required, `prior_strength=10, maxit=500, tol=1e-6` | Supply one class per source trial, at least three trials per class. See below. | p |

### Kernel bandwidth

With `sigma=None`, TCA and MIDA use `sigma_med(source, target)`, the median distance between input trials. Pass a number to fix the bandwidth. MIDA also gives its kernel a 0/1 domain column, so its result depends on the units of the features. Rescale features that are much smaller than 1, such as EEG in volts, before using MIDA.

### OT diagnostics

With `eps=None`, OT takes the larger of 5% of the median cost and 1/500 of the maximum cost after removing column and then row minima. If both values vanish it uses 1. Check the returned `converged`, `residual`, `iterations` and `epsilon` before using the mapping.

```python
ot = domain_adaptation(source, target, "ot", {"maxit": 3000})
print(ot["converged"], ot["residual"], ot["iterations"], ot["epsilon"])
```

### M3D stages

```python
labels = (source[:, 0] > 0).astype(int)
model = domain_adaptation(source, target, "m3d", {"source_labels": labels})
print(model["weighted_source_data"].shape, model["target_data"].shape)
```

- `stage1` defaults to `{"method": "tca", "control": {}}`, with automatic component count and bandwidth. The component count uses standardized pooled PCA with `expl_var=0.90` and `max_dim=30`. When stage 2 is SA, the automatic count is also at most the number of trials in the smaller domain minus one, because SA cannot keep more. If you set `k` yourself, keep it within that limit.
- `stage2` defaults to `{"method": "sa", "control": {}}`. Its `k` controls SA and defaults to the first stage's k. SA then only standardizes each domain and rotates the components. A smaller k can discard class information, because TCA components have equal variance. Its `control["dim_subspace"]` sets the final projection size and defaults to the smaller of the first stage's k and `max_dim`, capped at n.
- The remaining defaults are `l_iter=10`, `lambda_ridge=0.01`, `eta_kernel=0.1` and `label_offset=0`. See the [implementation](../src/da4bci/methods/m3d.py) for the iterative update.

### LSC

Subtracting the target mean also removes part of the class difference when one class is more frequent in the target than in the source. LSC estimates the target class proportions from the unlabeled target trials and removes only the rest of the mean.

```python
fit = domain_adaptation(source, target, "lsc", {"source_labels": labels})
print(fit["classes"], fit["target_priors"], fit["converged"])
```

- `prior_strength` is the weight, in trials, of the assumption that the target has the class proportions of the source. Large values give ordinary centering.
- The proportions can only be estimated when the classes are well separated. Otherwise `target_priors` stays near the source proportions and the result is close to ordinary centering.
- LSC only translates the two domains. With two classes, a linear classifier changes its threshold and not its area under the ROC curve.

## Online recentering

`recenter_init()` starts a state and `recenter_update(state, x)` handles one target trial. The update uses only the current and earlier trials. It moves the reference toward the trial, then recenters the trial.

```python
from da4bci import recenter_init, recenter_update

trials = rng.normal(size=(20, 4, 100))  # trials x channels x samples
state = recenter_init()
for trial in trials:
    step = recenter_update(state, trial @ trial.T / trial.shape[1])
    state = step["state"]
    aligned_covariance = step["output"]
    aligned_trial = step["transform"] @ trial
```

| Argument | Default | Use |
| --- | --- | --- |
| `reference` | `None` | Starting reference. None starts from the first trial, whose output is then zero or the identity matrix. |
| `weight` | 1 with a reference | Number of trials that the starting reference counts for. |
| `rate` | 0 | Smallest step, from 0 to 1. With 0 the reference is the mean of all trials so far. A larger value follows a drift. |
| `metric` | `"riemann"` | Mean of covariance matrices. `"euclid"` is the online form of `euclidean_alignment()`. |

- A feature vector `x` becomes `x - reference`. A covariance matrix `C` becomes `W C W`, where `W` is the inverse square root of the reference. The result has the key `transform` for `W`.
- Recenter the source with its complete mean before you train the classifier. Scale the source and target covariance matrices in the same way.
- Riemannian recentering follows Generic Recentering in [Kumar et al. (2024)](https://doi.org/10.1093/pnasnexus/pgae076).
- `weight=5` and `rate=0.05` worked well in the [real EEG benchmark](../benchmark/real_eeg/README.md), where online recentering was as accurate as recentering with the complete session. Other settings differed little.
- Like other forms of centering, it assumes that the classes are about equally frequent.

## Distance measures

Use `distance_summary(a, b, include=[...])` to select from `MMD`, `MMD2`, `Energy`, `PAD`, `Geodesic`, `Mahalanobis` and `Wasserstein`. Omit `include` to request all seven. `Geodesic` compares the subspaces that the two domains span, so it is zero when both have more trials than features. Set `sigma` explicitly for comparable kernel bandwidths. PAD uses `pad_folds=5`, `pad_ridge=1e-3` and `pad_seed=0` by default. The default `format="list"` returns a dictionary. Use `format="table"` for metric and value columns.

[Quick start](../README.md#quick-start) · [EEG example](../examples/eeg/README.md) · [R and Python comparisons](../validation/README.md)
