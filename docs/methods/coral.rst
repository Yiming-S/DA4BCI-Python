.. meta::
   :description: CORAL in Python for EEG: give the features of one session the mean and covariance of another. Example with scikit-learn, settings and reference.

Correlation alignment (CORAL) for EEG features
==============================================

CORAL gives the trials of session 1 the mean and the covariance of session 2. It needs no labels and has nothing to tune, so it is a good first method.

When to use it
--------------

- The means, variances or correlations of the features differ between sessions or participants.
- You want to keep all features and their number.

It cannot help when the classes themselves are arranged differently in the two sessions. With few trials per feature the
covariance is unreliable. :doc:`ART <art>` then does the same with shrinkage.

Example
-------

The example trains a classifier on session 1 and tests it on session 2.

.. example::
   :data: two_sessions
   :plot: Two scatter plots of the trials along the classifier score, before and after CORAL. Before, many trials of session 2 lie on the wrong side of the decision line. Afterwards most lie on the correct side.
   :caption: Color marks the session, shape marks the class. The classifier was trained on session 1 and decides at the dashed line.

   def accuracy(train, test):
       return LinearDiscriminantAnalysis().fit(train, labels).score(test, labels)

   fit = domain_adaptation(source, target, method="coral")

   print(f"Before  {accuracy(source, target):.0%}")
   print(f"After   {accuracy(fit['weighted_source_data'], fit['target_data']):.0%}")

Settings
--------

Pass them in the dictionary ``control``.

.. list-table::
   :header-rows: 1
   :widths: 24 18 58

   * - Setting
     - Default
     - Meaning
   * - ``lambda``
     - ``None``
     - Small number added to the variances before inverting. The default is 1e-5, times the mean variance when that is below 1, so EEG in volts and in microvolts give the same result.
   * - ``center``
     - ``True``
     - Match the mean too. ``False`` maps the features without centering, as versions up to 0.3.0 did.

How it works
------------

Let ``Cs`` and ``Ct`` be the two covariance matrices. CORAL removes the mean of session 1, multiplies the trials by
``Cs^(-1/2) Ct^(1/2)`` and adds the mean of session 2. The first factor removes the correlations of session 1 and the
second adds those of session 2. Session 2 does not change.

Reference
---------

Sun, B., Feng, J., & Saenko, K. (2016). Return of frustratingly easy domain adaptation. *Proceedings of the AAAI Conference on
Artificial Intelligence*, 30(1). https://doi.org/10.1609/aaai.v30i1.10306

See also: :doc:`art`, :doc:`pt`, :doc:`all methods compared <../choose>`.
