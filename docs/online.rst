.. meta::
   :description: Online EEG decoding with recentering in Python. Update the reference with every trial, without labels, for feature vectors or covariance matrices.

Online EEG decoding: recenter trial by trial
============================================

In an online session you cannot wait for all trials. :func:`~da4bci.recenter_update` keeps a running reference and
recenters each trial as it arrives. It uses the current and earlier trials only, and no labels.

Feature vectors
---------------

The example trains a decoder on session 1. In session 2 the features start at another place and drift further.

.. example::
   :figure: online
   :plot: Line chart of the share of correct predictions in blocks of 20 trials. The decoder with recentering stays above the fixed decoder.
   :caption: Correct predictions in blocks of 20 trials of session 2. The gray line marks chance.

   import numpy as np
   from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
   from da4bci import recenter_init, recenter_update

   rng = np.random.default_rng(3)
   n = 200
   labels, target_labels = np.arange(n) % 2, rng.permutation(np.arange(n) % 2)
   source = rng.normal(size=(n, 4)) + 2.5 * labels[:, None] * [1, 0, 1, 0]
   target = rng.normal(size=(n, 4)) + 2.5 * target_labels[:, None] * [1, 0, 1, 0]
   target += [1.5, -1, 1.5, 0.5] + np.linspace(0, 2, n)[:, None]

   fixed = LinearDiscriminantAnalysis().fit(source, labels)
   decoder = LinearDiscriminantAnalysis().fit(source - source.mean(axis=0), labels)

   state = recenter_init(reference=source.mean(axis=0), weight=5, rate=0.05)
   correct = {"Fixed decoder": [], "Recentered online": []}
   for trial, truth in zip(target, target_labels):
       step = recenter_update(state, trial)
       state = step["state"]
       correct["Fixed decoder"].append(fixed.predict([trial])[0] == truth)
       correct["Recentered online"].append(decoder.predict([step["output"]])[0] == truth)

   for name, values in correct.items():
       print(f"{name:18} {np.mean(values):.0%}")

Train the decoder on the source after removing its complete mean, as above.

Covariance matrices
-------------------

A covariance matrix is recentered with the inverse square root of the reference, as in the Generic Recentering of
Kumar et al. (2024). You can apply the same matrix to the EEG of the trial.

.. example::
   :continue:

   trials = rng.normal(size=(30, 4, 100))  # trials, channels, samples
   state = recenter_init()
   for trial in trials:
       covariance = trial @ trial.T / trial.shape[1]
       step = recenter_update(state, covariance)
       state = step["state"]
       aligned_covariance = step["output"]
       aligned_trial = step["transform"] @ trial

   print(aligned_covariance.shape, aligned_trial.shape)

Settings
--------

.. list-table::
   :header-rows: 1
   :widths: 20 18 62

   * - Argument
     - Default
     - Meaning
   * - ``reference``
     - ``None``
     - Where to start, for example the mean of the source. With ``None`` the first trial becomes the reference.
   * - ``weight``
     - 1 with a reference
     - Number of trials that the starting reference counts for.
   * - ``rate``
     - 0
     - Smallest step, from 0 to 1. With 0 the reference is the mean of all trials so far. A larger value follows a drift.
   * - ``metric``
     - ``"riemann"``
     - Mean of the covariance matrices. ``"euclid"`` gives online Euclidean alignment.

Recentering assumes that the classes are about equally frequent. A long run of one class moves the reference toward that
class.

Reference
---------

Kumar, S., Alawieh, H., Racz, F. S., Fakhreddine, R., & Millán, J. del R. (2024). Transfer learning promotes acquisition
of individual BCI skills. *PNAS Nexus*, 3(2), pgae076. https://doi.org/10.1093/pnasnexus/pgae076
