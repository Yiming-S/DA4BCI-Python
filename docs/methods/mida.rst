.. meta::
   :description: MIDA in Python for EEG: find kernel components that carry little information about the session. Example with scikit-learn, settings and reference.

Maximum independence domain adaptation (MIDA) for EEG
=====================================================

MIDA looks for components from which you can hardly tell the session of a trial. Like TCA it works with a kernel.

When to use it
--------------

- The session leaves a clear mark on the features, and you want components without it.
- You are ready to try several values of ``k``, ``sigma`` and ``mu``.

Rescale features that are much smaller than 1 first, such as variances in volts squared. MIDA adds the session as an
extra column with values 0 and 1, so its result depends on the units.

Example
-------

The example trains a classifier on session 1 and tests it on session 2.

.. example::
   :data: two_sessions
   :plot: Two scatter plots of the trials along the classifier score, before and after MIDA. Before, many trials of session 2 lie on the wrong side of the decision line. Afterwards about a third still do.
   :caption: Color marks the session, shape marks the class. The classifier was trained on session 1 and decides at the dashed line.

   def accuracy(train, test):
       return LinearDiscriminantAnalysis().fit(train, labels).score(test, labels)

   fit = domain_adaptation(source, target, method="mida", control={"k": 4})

   print(f"Before  {accuracy(source, target):.0%}")
   print(f"After   {accuracy(fit['weighted_source_data'], fit['target_data']):.0%}")

MIDA gains little on these data. Other values of ``k``, ``sigma`` and ``mu`` can give another result.

Settings
--------

Pass them in the dictionary ``control``.

.. list-table::
   :header-rows: 1
   :widths: 24 18 58

   * - Setting
     - Default
     - Meaning
   * - ``k``
     - 10
     - Number of components.
   * - ``sigma``
     - ``None``
     - Bandwidth of the Gaussian kernel. The default is the median distance between trials.
   * - ``mu``
     - 0.1
     - Weight of the variance of the components.
   * - ``max``
     - ``False``
     - ``True`` rewards the dependence on the session instead of penalizing it. This was the default up to version 0.2.0.

How it works
------------

MIDA measures the dependence between the components and the session with the Hilbert-Schmidt independence criterion. It
keeps the components with much variance and little dependence.

Reference
---------

Yan, K., Kou, L., & Zhang, D. (2018). Learning domain-invariant subspace using domain features and independence
maximization. *IEEE Transactions on Cybernetics*, 48(1), 288–299. https://doi.org/10.1109/TCYB.2016.2633306

See also: :doc:`tca`, :doc:`all methods compared <../choose>`.
