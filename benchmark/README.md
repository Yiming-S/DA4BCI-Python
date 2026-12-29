# DA4BCI synthetic distribution benchmark

How much do two feature distributions differ after an adaptation step?
The benchmark applies 10 methods to the same 10 pairs of synthetic datasets.
Each pair has 1,500 source observations and 1,500 target observations, with
50 features per observation. A single draw per scenario illustrates how the
metrics behave. This experiment contains no recorded EEG or decoder accuracy data.

[Results for all 100 runs](dist_benchmark/results/summary.md) · [Raw measurements](dist_benchmark/results/benchmark_results.json) · [Benchmark script](dist_benchmark/run_benchmark.py)

## Reading the results

In the [standard deviation example](dist_benchmark/results/pic/coral_dist_5.png),
CORAL reduced the energy distance from 2.0344 to 0.0778. In the
[mean shift example](dist_benchmark/results/pic/coral_dist_3.png), the same
method increased it from 11.0882 to 11.1807. The benchmark runs CORAL without
centering, so it targets covariance and leaves the mean shift uncorrected. The
package default also matches the target mean.

Each [table](dist_benchmark/results/summary.md) reports the percentage
reduction from the common baseline for each scenario. Small baselines can
produce large percentages. Select any percentage to see the source and target
observations on the first two principal components. The axes and PCA fits are
separate for the two panels. Axis labels show the proportion of variance captured.

- **MMD²** is the squared maximum mean discrepancy with a Gaussian kernel.
  Each scenario keeps the same bandwidth before and after adaptation.
  The JSON fields are `mmd2_before` and `mmd2_after`.
- **Energy distance** depends on the scale and dimensionality of the features.
  Projection into fewer dimensions or shrinking a representation can reduce
  both energy distance and MMD², even if the features lose class information.
- **Mahalanobis distance** measures the gap between the two sample means
  using the pooled covariance. ART and PT explicitly match target means.
  Their distance can approach zero even if the distributions differ in other ways.

The same samples are used for fitting and measurement. These numbers alone
cannot rank methods for a decoding task. Test that question separately using
held-out class labels and a defined target-data access policy.

## Input distributions

Each feature is drawn independently. Normal parameters below are the mean
and standard deviation. Scenarios 01, 02 and 04 draw both samples from the
same distribution to show changes that can occur without a population shift.

| ID | Source | Target |
| --- | --- | --- |
| 01 | Normal(0, 1) | Normal(0, 1) |
| 02 | Uniform(0, 1) | Uniform(0, 1) |
| 03 | Normal(5, 1) | Normal(−5, 1) |
| 04 | Exponential with mean 1 | Exponential with mean 1 |
| 05 | Normal(0, 2) | Normal(0, 0.5) |
| 06 | Poisson(3) | Poisson(10) |
| 07 | Student t, 5 degrees of freedom | Student t, 10 degrees of freedom |
| 08 | Binomial(10, 0.3) | Binomial(10, 0.7) |
| 09 | Normal(0, 1) | Normal(0, 3) |
| 10 | Normal(0, 1) | Standard Cauchy |

In scenario 10 the Cauchy distribution has no finite mean or variance.
The distances describe this finite sample and can be dominated by extreme
observations. The stress case is included in all three tables.

## Parameters

The script uses NumPy `RandomState(2025 + scenario_id)`, drawing the source
first and the target second. For each pair, `sigma_med` estimates a bandwidth
from 400 pooled input rows sampled with seed 0. The same value is used for
MMD² and the kernels in TCA, MIDA and the first stage of M3D. The JSON
records the bandwidth, control arguments and output dimension of each run.

| Method | Settings |
| --- | --- |
| TCA | 10 components, `mu = 1e-5` |
| SA | 10 components |
| MIDA | 10 components, `mu = 0.1`, `max = False` to penalize domain dependence |
| RD | Package defaults |
| CORAL | `lambda = 1e-5`, `center = False` |
| GFK | Subspace dimension 10 |
| ART | Package defaults |
| PT | Package defaults |
| OT | Squared Euclidean cost, scenario-specific regularization, tolerance 1e-7, at most 15,000 iterations |
| M3D | TCA followed by SA with the settings above, 5 iterations, maximum dimension 10 |

The source labels for M3D are independent draws from classes 1, 2 and 3
using `RandomState(42)`. They exercise its supervised interface without
providing a meaningful prediction target.

OT uses the larger of 5% of the median cross-domain squared distance and
the maximum adjusted cost divided by 500. The adjustment subtracts each
column minimum followed by each row minimum. The second term protects the
kernel from numerical underflow on heavy-tailed data. Larger regularization
also smooths the transport plan. The JSON records the selected value, final
marginal residual, iteration count and convergence flag for every OT run.

## Reproduction

From the repository root, install the local package and run the script.

```bash
python -m pip install -e .
python benchmark/dist_benchmark/run_benchmark.py --quick
python benchmark/dist_benchmark/run_benchmark.py
```

The quick run writes nine cases to `dist_benchmark/results_quick/`.
The full run replaces the files in `dist_benchmark/results/` after all 100
cases finish successfully. The default is one worker. The included run used
four workers with one numerical library thread per worker.

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
    python benchmark/dist_benchmark/run_benchmark.py --workers 4
```

The [environment and timing table](dist_benchmark/results/summary.md#elapsed-time)
covers the Python adaptation calls only. Each scenario has one elapsed time
per method. Hardware, numerical libraries and concurrent processes affect it.
