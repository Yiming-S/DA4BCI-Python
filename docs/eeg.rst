.. meta::
   :description: Cross-session EEG decoding with MNE-Python, scikit-learn and DA4BCI. Go from epochs to band power features, align two sessions and predict without target labels.

Cross-session EEG decoding with MNE and scikit-learn
====================================================

This guide goes from MNE epochs to predictions in a second recording. The code also works for your own epochs. Here the
two recordings are simulated: 80 trials of left and right hand imagery on seven channels. In the second recording every
electrode has another gain.

1. Compute features
-------------------

The log power in 8–12 Hz and 13–30 Hz gives 14 features per trial.

.. example::
   :hidden: two_recordings

   def band_power(epochs):
       spectrum = epochs.compute_psd(method="multitaper", fmin=8, fmax=30, verbose="error")
       power, freqs = spectrum.get_data(return_freqs=True)
       bands = [(freqs >= low) & (freqs <= high) for low, high in [(8, 12), (13, 30)]]
       return np.log(np.hstack([power[:, :, band].sum(axis=2) for band in bands]))

   source, target = band_power(epochs_1), band_power(epochs_2)
   labels = epochs_1.events[:, 2]
   print(source.shape, target.shape)

Both tables must have the same features in the same order, so pick the same channels in the same order for both
recordings.

2. Align the recordings and predict
-----------------------------------

.. example::
   :continue:

   from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
   from da4bci import domain_adaptation

   decoder = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")
   truth = epochs_2.events[:, 2]  # only to count correct predictions

   print(f"No adaptation  {decoder.fit(source, labels).score(target, truth):.0%}")
   for method in ["coral", "sa", "art"]:
       fit = domain_adaptation(source, target, method)
       decoder.fit(fit["weighted_source_data"], labels)
       print(f"{method:14} {decoder.score(fit['target_data'], truth):.0%}")

3. Or align the trials first
----------------------------

Euclidean alignment works on the EEG itself. It gives the trials of each recording the identity matrix as their mean
covariance. Use it before spatial filters such as CSP, or before a neural network.

.. example::
   :continue:

   from da4bci import euclidean_alignment

   def aligned(epochs):
       trials = euclidean_alignment(list(epochs.get_data()))
       return mne.EpochsArray(np.array(trials), epochs.info, epochs.events, verbose=False)

   source, target = band_power(aligned(epochs_1)), band_power(aligned(epochs_2))
   print(f"Euclidean alignment  {decoder.fit(source, labels).score(target, truth):.0%}")

Things to watch
---------------

- **Units.** MNE returns volts. Log power is safe in any unit. If you use features that are much smaller than 1, such as
  variances in volts squared, rescale them before :doc:`MIDA <methods/mida>`.
- **Class proportions.** Removing the mean also removes part of the class difference if one class is much more frequent
  in the target recording. :doc:`LSC <methods/lsc>` corrects for this when the classes are well separated.
- **Several source sessions.** Align each one with the target by itself, then join the returned source matrices. This
  works for methods that leave the target unchanged: CORAL, RD, PT, ART and OT.
- **Time.** This guide uses the complete second recording to align it. To predict trial by trial, see :doc:`online`.

Real recordings
---------------

The repository has a `tutorial with real EEG
<https://github.com/Yiming-S/DA4BCI-Python/blob/main/examples/eeg/README.md>`__: 45 trials from two participants of the
PhysioNet EEG Motor Movement/Imagery Dataset, with a feature table that works offline.

Reference
---------

Euclidean alignment: He, H., & Wu, D. (2020). Transfer learning for brain–computer interfaces: A Euclidean space data
alignment approach. *IEEE Transactions on Biomedical Engineering*, 67(2), 399–410.
https://doi.org/10.1109/TBME.2019.2913914
