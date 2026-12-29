.. meta::
   :description: Riemannian distance alignment (RD) in Python for EEG: rotate the covariance axes of one session onto another. Example, settings and when not to use it.

Riemannian distance alignment (RD) for EEG features
===================================================

RD rotates the trials of session 1, so that the axes of its covariance point in the same directions as those of session 2.
It changes nothing else. It also reports the Riemannian distance between the two covariance matrices.

When to use it
--------------

- You want a light baseline that only corrects a rotation.
- You need the Riemannian distance between the sessions.

RD keeps the difference of the means, as the figure shows. Remove the mean of each session first if the means differ. RD
pairs the axes by their variance, so it can pair the wrong ones when two variances are similar.

Example
-------

The example trains a classifier on session 1 and tests it on session 2.

.. example::
   :data: two_sessions
   :plot: Two scatter plots of the trials along the classifier score, before and after RD. Before, many trials of session 2 lie on the wrong side of the decision line. Afterwards about a quarter still do.
   :caption: Color marks the session, shape marks the class. The classifier was trained on session 1 and decides at the dashed line.

   def accuracy(train, test):
       return LinearDiscriminantAnalysis().fit(train, labels).score(test, labels)

   fit = domain_adaptation(source, target, method="rd")
   print(f"Riemannian distance {fit['riemannian_distance']:.2f}")

   print(f"Before  {accuracy(source, target):.0%}")
   print(f"After   {accuracy(fit['weighted_source_data'], fit['target_data']):.0%}")

The rotation helps here, but the means still differ.

Settings
--------


This method has no settings.

How it works
------------

RD computes the eigenvectors ``Us`` and ``Ut`` of the two covariance matrices, sorted by variance, and multiplies session 1
by the rotation ``Us Ut'``. The key ``rotation_matrix`` holds this rotation and ``riemannian_distance`` the distance before
the rotation.

Reference
---------

RD is a simple rotation without labels. For the full approach with recentering, scaling and rotation of trial covariances,
see Rodrigues, P. L. C., Jutten, C., & Congedo, M. (2019). Riemannian Procrustes analysis: Transfer learning for
brain–computer interfaces. *IEEE Transactions on Biomedical Engineering*, 66(8), 2390–2401.
https://doi.org/10.1109/TBME.2018.2889705

See also: :doc:`art`, :doc:`pt`, :doc:`all methods compared <../choose>`.
