.. meta::
   :description: Transfer component analysis (TCA) in Python for EEG: learn kernel components in which two sessions have similar means. Example, settings and reference.

Transfer component analysis (TCA) for EEG features
==================================================

TCA looks for new features, called transfer components, in which the two sessions have nearly the same mean while the
trials still vary. It works with a kernel, so the components can be nonlinear.

When to use it
--------------

- The sessions differ in a way that a linear map does not capture.
- You have at most a few thousand trials. TCA needs a matrix with one row and column per trial.

Try several values of ``k``. If the sessions differ along the same direction as the classes, TCA removes part of the
class difference as well.

Example
-------

The example trains a classifier on session 1 and tests it on session 2.

.. example::
   :data: two_sessions
   :plot: Two scatter plots of the trials along the classifier score, before and after TCA. Before, many trials of session 2 lie on the wrong side of the decision line. Afterwards more of them lie on the correct side.
   :caption: Color marks the session, shape marks the class. The classifier was trained on session 1 and decides at the dashed line.

   def accuracy(train, test):
       return LinearDiscriminantAnalysis().fit(train, labels).score(test, labels)

   fit = domain_adaptation(source, target, method="tca", control={"k": 4})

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
   * - ``k``
     - 10
     - Number of components.
   * - ``sigma``
     - ``None``
     - Bandwidth of the Gaussian kernel. The default is the median distance between trials.
   * - ``mu``
     - 1
     - Regularization. A larger value cares less about the difference of the means.

How it works
------------

TCA computes a Gaussian kernel between all trials of both sessions. It then finds the components with the largest variance
relative to the maximum mean discrepancy between the sessions. All components have the same variance.

Reference
---------

Pan, S. J., Tsang, I. W., Kwok, J. T., & Yang, Q. (2011). Domain adaptation via transfer component analysis. *IEEE
Transactions on Neural Networks*, 22(2), 199–210. https://doi.org/10.1109/TNN.2010.2091281

See also: :doc:`mida`, :doc:`m3d`, :doc:`all methods compared <../choose>`.
