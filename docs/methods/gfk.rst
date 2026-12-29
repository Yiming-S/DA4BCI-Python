.. meta::
   :description: Geodesic flow kernel (GFK) in Python for EEG: average over all subspaces between two sessions. Example with scikit-learn, settings and reference.

Geodesic flow kernel (GFK) for EEG features
===========================================

GFK connects the main subspace of session 1 with that of session 2 by a smooth path. It then projects the trials on all
subspaces along this path at once.

When to use it
--------------

- The main directions change gradually between sessions.
- You want the original number of features.

Remove the mean of each session first, because GFK does not. Choose ``dim_subspace`` below the number of features. If
they are equal, GFK only multiplies all features by the same number.

Example
-------

The example trains a classifier on session 1 and tests it on session 2.

.. example::
   :data: two_sessions
   :plot: Two scatter plots of the trials along the classifier score, before and after centering and GFK. Before, many trials of session 2 lie on the wrong side of the decision line. Afterwards about a quarter still do.
   :caption: Color marks the session, shape marks the class. The classifier was trained on session 1 and decides at the dashed line.

   def accuracy(train, test):
       return LinearDiscriminantAnalysis().fit(train, labels).score(test, labels)

   a, b = source - source.mean(axis=0), target - target.mean(axis=0)
   fit = domain_adaptation(a, b, method="gfk", control={"dim_subspace": 3})

   print(f"Before    {accuracy(source, target):.0%}")
   print(f"Centered  {accuracy(a, b):.0%}")
   print(f"With GFK  {accuracy(fit['weighted_source_data'], fit['target_data']):.0%}")

On these data centering gives the whole gain and GFK adds nothing.

Settings
--------

Pass them in the dictionary ``control``.

.. list-table::
   :header-rows: 1
   :widths: 24 18 58

   * - Setting
     - Default
     - Meaning
   * - ``dim_subspace``
     - 10
     - Number of principal components of each session.

How it works
------------

The path runs along the Grassmann manifold, the space of all subspaces of one dimension. Averaging the projections over
the path gives a matrix ``G``. DA4BCI multiplies both sessions by ``G^(1/2)``, so that ordinary inner products of the
returned features equal the kernel. The result also has the key ``G``.

Reference
---------

Gong, B., Shi, Y., Sha, F., & Grauman, K. (2012). Geodesic flow kernel for unsupervised domain adaptation. *IEEE Conference
on Computer Vision and Pattern Recognition*, 2066–2073. https://doi.org/10.1109/CVPR.2012.6247911

See also: :doc:`sa`, :doc:`all methods compared <../choose>`.
