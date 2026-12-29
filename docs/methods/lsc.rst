.. meta::
   :description: Label-shift centering (LSC) in Python for EEG: remove a mean shift when one class is more frequent in the target session. Example and settings.

Label-shift centering (LSC) for EEG features
============================================

Removing the mean of each session is a strong correction, but it goes wrong when session 2 has more trials of one class.
The mean then also holds a part of the class difference. LSC estimates the class proportions of session 2 without its
labels and removes only the rest of the mean.

When to use it
--------------

- One class is more frequent in session 2 than in session 1.
- The classes are well separated.

If the classes overlap strongly, the proportions cannot be estimated. LSC then gives nearly the same result as ordinary
centering.

Example
-------

The example trains a classifier on session 1 and tests it on session 2.

.. example::
   :data: imbalanced_sessions
   :plot: Two scatter plots of the trials along the classifier score. Before, session 2 lies far on one side of the decision line. After LSC nearly all its trials lie on the correct side.
   :caption: Color marks the session, shape marks the class. The classifier was trained on session 1 and decides at the dashed line.

   def accuracy(train, test):
       model = LinearDiscriminantAnalysis().fit(train, labels)
       return balanced_accuracy_score(target_labels, model.predict(test))

   centered = source - source.mean(axis=0), target - target.mean(axis=0)
   fit = domain_adaptation(source, target, method="lsc", control={"source_labels": labels})
   print("Estimated proportions:", fit["target_priors"].round(2))

   print(f"Before    {accuracy(source, target):.0%}")
   print(f"Centered  {accuracy(*centered):.0%}")
   print(f"LSC       {accuracy(fit['weighted_source_data'], fit['target_data']):.0%}")

The true proportions are 0.2 and 0.8. The accuracy is the mean of the two classes.

Settings
--------

Pass them in the dictionary ``control``.

.. list-table::
   :header-rows: 1
   :widths: 24 18 58

   * - Setting
     - Default
     - Meaning
   * - ``source_labels``
     - required
     - One class label per trial of session 1, at least three trials per class.
   * - ``prior_strength``
     - 10
     - Weight, in trials, of the assumption that both sessions have the same class proportions. Large values give ordinary centering.
   * - ``maxit``
     - 500
     - Largest number of iterations.
   * - ``tol``
     - 1e-6
     - Tolerance for the stopping rule.

How it works
------------

LSC projects the trials on the directions that separate the classes of session 1. It fits a mixture of Gaussian
distributions to session 2, in which the classes keep their arrangement. The mixture gives the class proportions, and
these say how much of the mean belongs to the classes. Both returned matrices are the original trials minus one vector
per session. With two classes, a linear classifier changes its threshold and nothing else.

Reference
---------

LSC was developed for this package. The `benchmark
<https://github.com/Yiming-S/DA4BCI-Python/tree/main/benchmark/real_eeg#methods-added-later>`__ describes the tests on real
EEG, where it helped only participants with well separated classes.

See also: :func:`~da4bci.label_shift_em`, :doc:`../online`, :doc:`all methods compared <../choose>`.
