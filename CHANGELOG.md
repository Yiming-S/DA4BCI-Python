# Changelog

## 0.4.0

The version numbers of the Python and R packages are independent. Version 0.3.0
of the R package has the same changes. The comparison scripts in `validation/`
need that version or a later one.

* CORAL outputs change unless both domains are centered. Results of ART, RD, the
  Mahalanobis distance and PAD change only for features with small variances.
  Recompute analyses that use them, including classification results.
* CORAL now maps the centered source and adds the target mean, as PT and ART do.
  Before, the covariance map also multiplied the source mean, which could move
  the domains further apart. In the EEG tutorial the distance between the means
  of S001R04 and S001R08 grew from 0.51 to 10.2. Pass `center=False` to
  reproduce earlier results.
* EEG in volts, the unit that MNE returns, now gives the same results as
  microvolts in CORAL, ART, `riemannian_mean()`, `matrix_power()`,
  `euclidean_alignment()`, the Riemannian distance of RD and the Mahalanobis
  distance. The same holds for PAD with power in squared volts. Fixed
  tolerances and ridges near 1e-6 swamped such small variances. They now scale
  with the mean variance when it is below 1, and results for larger variances
  are unchanged. Pass `lambda=1e-5` to CORAL to use the earlier fixed value.
  MIDA still needs rescaled features.
* Page-Hinkley no longer reports the level of a stationary stream as a change.
  The mean started at 0, so a constant stream of 10 raised an alarm after six
  observations. It is now the plain average of the first `1 / (1 - alpha)`
  observations and then forgets old ones as before.

## 0.3.0

* CORAL now uses the symmetric square roots of Sun et al. (2016). The earlier
  Cholesky factors matched the target covariance but also rotated the source,
  even for identical domains, and the result depended on the column order.
* RD pairs each source eigenvector with the nearer direction of its target
  eigenvector. Orienting each domain separately could reflect an axis after
  a small change in the data.
* CORAL raises `ValueError` for missing or infinite features.
* TCA, MIDA and the first stage of M3D now default to the median input
  distance, `sigma_med(source, target)`, instead of `sigma=1`. With many or
  widely spread features, a bandwidth of 1 leaves each trial similar only to
  itself, so the components lose the class information. Pass `sigma=1` to
  reproduce earlier results.
* The second stage of M3D now keeps as many components as the first unless you
  set its `k`. The earlier default of 10 could discard the class information
  when the first stage kept more than 10.
* The automatic component count of the first stage of M3D now stays below the
  number of trials in each domain when the second stage is SA. With 30 or fewer
  source or target trials, SA had to discard components, and the class
  information could be lost. Results with more trials in both domains are
  unchanged for the default `max_dim=30`. A `k` that you set is used as given.
* MIDA now penalizes dependence on the domain by default, the objective of Yan
  et al. (2018). The earlier default rewarded dependence, so the domains stayed
  apart. Pass `max=True` (`maximize=True` in `domain_adaptation_mida()`) to
  reproduce earlier results.
* New method `lsc`, label-shift centering. It removes the mean of each domain,
  corrected for the class proportions of the target, which it estimates without
  target labels. It needs `source_labels`. In the real EEG benchmark it helped
  only participants with well separated classes.
* New functions `recenter_init()` and `recenter_update()` recenter feature
  vectors or covariance matrices one trial at a time, for online decoding.
* TCA and MIDA raise `ValueError` when the data give no usable default
  bandwidth, for example when most trials are identical.
* CORAL and RD outputs change, as do TCA, MIDA and M3D outputs that used these
  defaults. Recompute analyses that use them, including classification results.

## 0.2.0

* Pairwise distances use SciPy coordinate differences to avoid cancellation for nearly identical rows.
* The EEG tutorial compares a source-only classifier with CORAL, SA and PT.
  The quick start uses both returned matrices for every comparison.
* PT now uses a symmetric similarity transform to compute the principal
  square root, including when the two covariance matrices do not commute.
* `evaluate_shift()` now reports MMD at bandwidth 1. Older values labeled
  MMD were squared. `compute_mmd()` still returns MMD squared.
* TCA uses a symmetric reduction of the generalized eigenproblem. MIDA
  uses the leading eigenvectors of the centered dependence and variance
  objective. Use the dependence-minimizing mode for domain invariance.
* SA uses sample standard deviations. The two implementations share an
  orientation convention for principal axes. RD reports the covariance
  of the right-multiplied features using the regularized source covariance.
* A shared seeded permutation makes the bandwidth subsample and stratified
  domain-classification folds reproducible across R and Python. OT removes
  large row and column cost offsets before computing its kernel.
* Principal angles use residuals to retain precision near zero.
* OT now scales its default regularization to the costs and allows 1,000
  iterations. To select the earlier settings, pass `eps = 0.05` and
  `maxit = 500`. Check the convergence flag in either case.
* M3D and GFK suppress numerical noise in null-space directions before
  taking square roots.
* These changes affect numerical results. Recompute affected analyses.

* CORAL uses the lower factor for right-side whitening. The dispatcher
  accepts both `lambda` and its former example spelling `lam`.
* GFK uses principal angles between PCA subspaces. Geodesic distance now
  accepts unequal sample counts. The SciPy Wasserstein fallback uses sparse
  constraints. POT is optional.
* The synthetic benchmark reports all ten methods. Quick runs write to
  their own output directory.
