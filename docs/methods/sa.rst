.. meta::
   :description: Subspace alignment in Python for EEG: rotate the principal components of one session onto those of another. Example with scikit-learn and reference.

Subspace alignment (SA) for EEG features
========================================

SA describes each session by its main directions of variation. It then rotates those of session 1 onto those of session 2.
The result has fewer columns than the input.

When to use it
--------------

- You have many correlated features, such as band power of neighboring channels.
- The main directions change between sessions.
- You want a fast method without a kernel.

SA standardizes both sessions, so differences of mean and scale disappear too. A small ``k`` can drop the direction that
separates the classes, because the components are chosen by variance and not by class.

Example
-------

The example trains a classifier on session 1 and tests it on session 2.

.. example::
   :data: two_sessions
   :plot: Two scatter plots of the trials along the classifier score, before and after subspace alignment. Before, many trials of session 2 lie on the wrong side of the decision line. Afterwards most lie on the correct side.
   :caption: Color marks the session, shape marks the class. The classifier was trained on session 1 and decides at the dashed line.

   def accuracy(train, test):
       return LinearDiscriminantAnalysis().fit(train, labels).score(test, labels)

   fit = domain_adaptation(source, target, method="sa", control={"k": 4})
   print(fit["weighted_source_data"].shape, fit["target_data"].shape)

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
     - Number of components. It is at most the number of features and one less than the trials of the smaller session.

How it works
------------

Each session is standardized and described by its first ``k`` principal components, ``Ps`` and ``Pt``. Session 1 becomes
``Xs Ps (Ps' Pt)`` and session 2 becomes ``Xt Pt``. The matrix in brackets rotates the first basis onto the second.

Reference
---------

Fernando, B., Habrard, A., Sebban, M., & Tuytelaars, T. (2013). Unsupervised visual domain adaptation using subspace
alignment. *IEEE International Conference on Computer Vision*, 2960–2967. https://doi.org/10.1109/ICCV.2013.368

See also: :doc:`gfk`, :doc:`tca`, :doc:`all methods compared <../choose>`.
