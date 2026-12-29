# Compare the R and Python implementations

Both packages changed CORAL and the scaling of small regularization constants after
Python version 0.3.0 and R version 0.2.0. Compare checkouts that both have these changes.

## Independent EEG feature extraction and classification

Install the two packages' dependencies plus MNE-Python and the R package edfReader. Keep the three original EDF files in the R checkout as described in the [EEG tutorial](../examples/eeg/README.md). From this Python checkout run

```sh
python validation/compare_eeg.py --r-repo ../DA4BCI --output eeg-comparison
```

The script prints SHA-256 hashes of the EDF inputs, installs the local R package in a temporary library and runs each language's tutorial twice. First, each reads the same three EDF recordings independently. Then each reads its bundled feature table. The script compares R with Python for both inputs and checks each reader against the feature table.

Trial identifiers, labels, counts, dimensions and predictions must match exactly. The absolute tolerance is 1e-10 for 630 feature values and 1e-7 for the output matrices, MMD, energy distance, accuracy and classifier scores. Each comparison covers 120 predictions across two targets and four conditions (baseline, CORAL, SA and PT). See `checks.csv` and the individual results under `edf/` and `csv/`. The 120 predictions reuse 30 target trials.

## All eleven methods on shared features

With local clones of both repositories and their dependencies installed, run this
command from the Python repository. It uses this checkout's Python source and
installs the supplied R package into a temporary library.

```sh
python validation/compare.py --r-repo ../DA4BCI --output parity-results
```

Add `--eeg` to include two comparisons from three local EDF files in the R
repository. This option needs MNE-Python. The script does not download data.

- The five simulated pairs include both former README examples, unequal
  sample counts, correlated features and a change of scale. Simulated source
  labels indicate a positive first feature.
- The optional EEG cases compare S001 run 04 with run 08 and with S002 run 04.
  The script takes the first three seconds of each T1/T2 interval, demeans
  each channel in microvolts, applies a Hann window, and sums the squared
  magnitudes of the length-normalized Fourier coefficients in 8–12 and
  13–30 Hz. Natural logs for FC3, FC4, C3, Cz, C4, CP3 and CP4 give 14
  features per trial. M3D uses the T1/T2 source annotations. Both implementations
  receive the same extracted features. This checks software agreement only.
- The two processes read the same little-endian doubles. Each case records
  an input hash. The script checks the input round trip exactly. It compares
  every source and target output without rotating, rescaling or flipping
  any columns. All eleven methods run through the public dispatcher.
- The output matrices are checked at package defaults for all methods, with
  source labels supplied for M3D and LSC. OT must converge with the automatic epsilon.
  A second run overrides seven methods while keeping the other four unchanged.
  In this run SA, TCA, MIDA, GFK and M3D use three components or subspace dimensions.
  TCA and MIDA use the input median bandwidth, with MIDA in the
  dependence-minimizing mode. M3D applies TCA and SA, then three refinement
  iterations. OT uses squared Euclidean cost, epsilon equal to one quarter
  of the squared bandwidth, tolerance 1e-9 and at most 5,000 iterations.
  LSC uses a prior strength of 5, tolerance 1e-8 and at most 200 iterations.
  Both OT calls must converge. Other controls use package defaults.
- The seven summary metrics are compared on the inputs and on each pair
  of outputs. A shared input bandwidth keeps the two calls comparable.
  Distances across representations with different dimensions or scales
  should not be used to rank classifiers. Additional checks include the
  three-dimensional geodesic distance, GFK kernel, OT plan, PT transform,
  PT covariance identity, CORAL covariance gap, LSC class proportions and
  `evaluate_shift()`.
- Online recentering processes the target rows one at a time as feature vectors.
  It also processes covariance matrices of blocks of ten rows, plus the identity
  matrix, with the Riemannian and the Euclidean metric. Every output and the final reference are compared.

The report includes `cases.csv` and `parity.csv`. A shape mismatch,
nonfinite result, or maximum absolute difference above 1e-7 fails the run.
The PT relative covariance residual must be below 1e-10 independently in
both languages. Repeated eigenvalues can permit multiple valid bases on
other inputs. These cases cover specific data and controls.
