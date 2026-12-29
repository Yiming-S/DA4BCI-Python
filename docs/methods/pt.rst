.. meta::
   :description: Parallel transport (PT) in Python for EEG: move the covariance of one session to another along the shortest path. Example with scikit-learn and reference.

Parallel transport (PT) for EEG features
========================================

PT gives session 1 the mean and the covariance of session 2, like CORAL. It estimates the covariances with shrinkage and
moves along the shortest path between them.

When to use it
--------------

- The means, variances or correlations differ between the sessions.
- You have few trials for the number of features. Shrinkage makes the covariances more stable.

PT, :doc:`ART <art>` and :doc:`CORAL <coral>` reach the same target covariance and differ in how they turn the trials on the
way. Compare them on your data.

Example
-------

The example trains a classifier on session 1 and tests it on session 2.

.. example::
   :data: two_sessions
   :plot: Two scatter plots of the trials along the classifier score, before and after parallel transport. Before, many trials of session 2 lie on the wrong side of the decision line. Afterwards about a quarter still do.
   :caption: Color marks the session, shape marks the class. The classifier was trained on session 1 and decides at the dashed line.

   def accuracy(train, test):
       return LinearDiscriminantAnalysis().fit(train, labels).score(test, labels)

   fit = domain_adaptation(source, target, method="pt")

   print(f"Before  {accuracy(source, target):.0%}")
   print(f"After   {accuracy(fit['weighted_source_data'], fit['target_data']):.0%}")

Settings
--------


This method has no settings.

How it works
------------

Covariance matrices form a curved space. With the Ledoit-Wolf covariances ``Cs`` and ``Ct``, the transport from one to the
other is ``E = (Ct Cs^(-1))^(1/2)``. PT centers session 1, applies ``E`` to every trial and adds the mean of session 2.
The key ``transformation_matrix`` holds the transpose of ``E``.

Reference
---------

Yair, O., Ben-Chen, M., & Talmon, R. (2019). Parallel transport on the cone manifold of SPD matrices for domain adaptation.
*IEEE Transactions on Signal Processing*, 67(7), 1797–1811. https://doi.org/10.1109/TSP.2019.2894801

See also: :doc:`art`, :doc:`coral`, :doc:`all methods compared <../choose>`.
