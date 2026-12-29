.. meta::
   :description: Aligned Riemannian transport (ART) in Python for EEG: match means and shrinkage covariances of two sessions. Example with scikit-learn and reference.

Aligned Riemannian transport (ART) for EEG features
===================================================

ART gives session 1 the mean and the covariance of session 2. It uses shrinkage covariances, which are reliable with
fewer trials.

When to use it
--------------

- You would use :doc:`CORAL <coral>`, but you have few trials for the number of features.
- The means, variances or correlations differ between the sessions.

The more trials you have, the closer the results of ART and CORAL become.

Example
-------

The example trains a classifier on session 1 and tests it on session 2.

.. example::
   :data: two_sessions
   :plot: Two scatter plots of the trials along the classifier score, before and after ART. Before, many trials of session 2 lie on the wrong side of the decision line. Afterwards most lie on the correct side.
   :caption: Color marks the session, shape marks the class. The classifier was trained on session 1 and decides at the dashed line.

   def accuracy(train, test):
       return LinearDiscriminantAnalysis().fit(train, labels).score(test, labels)

   fit = domain_adaptation(source, target, method="art")

   print(f"Before  {accuracy(source, target):.0%}")
   print(f"After   {accuracy(fit['weighted_source_data'], fit['target_data']):.0%}")

Settings
--------


This method has no settings.

How it works
------------

ART moves the Ledoit-Wolf covariance of session 1 to that of session 2 in the space of covariance matrices. With one
matrix per session, as here, this equals the CORAL map ``Cs^(-1/2) Ct^(1/2)`` with shrinkage covariances. ART centers
session 1 before the map and adds the mean of session 2 after it. To transport many covariance matrices, use
:func:`~da4bci.align_riemannian_transport`.

Reference
---------

Zanini, P., Congedo, M., Jutten, C., Said, S., & Berthoumieu, Y. (2018). Transfer learning: A Riemannian geometry framework
with applications to brain–computer interfaces. *IEEE Transactions on Biomedical Engineering*, 65(5), 1107–1116.
https://doi.org/10.1109/TBME.2017.2742541

See also: :doc:`coral`, :doc:`pt`, :doc:`all methods compared <../choose>`.
