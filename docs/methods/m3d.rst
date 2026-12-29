.. meta::
   :description: M3D in Python for EEG: align two sessions in two steps, then refine with predicted labels of the target. Example with scikit-learn and reference.

M3D: manifold-based domain adaptation for EEG
=============================================

M3D first aligns the sessions with :doc:`TCA <tca>` and :doc:`SA <sa>`. It then predicts labels for session 2 and uses them to
bring the same classes of both sessions closer together, in several rounds.

When to use it
--------------

- Simpler methods bring the sessions together, but the classes do not match.
- You have reliable labels for session 1 and enough trials in both sessions.

Wrong predicted labels can strengthen themselves. Compare M3D with TCA and SA alone.

Example
-------

The example trains a classifier on session 1 and tests it on session 2.

.. example::
   :data: two_sessions
   :plot: Two scatter plots of the trials along the classifier score, before and after M3D. Before, many trials of session 2 lie on the wrong side of the decision line. Afterwards most lie on the correct side.
   :caption: Color marks the session, shape marks the class. The classifier was trained on session 1 and decides at the dashed line.

   def accuracy(train, test):
       return LinearDiscriminantAnalysis().fit(train, labels).score(test, labels)

   fit = domain_adaptation(source, target, method="m3d", control={"source_labels": labels})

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
   * - ``source_labels``
     - required
     - One class label per trial of session 1.
   * - ``stage1``
     - TCA
     - First step, as ``{"method": ..., "control": {...}}``. The number of components is chosen from the data.
   * - ``stage2``
     - SA
     - Second step, in the same form. It keeps as many components as the first step.
   * - ``l_iter``
     - 10
     - Number of rounds with predicted labels.
   * - ``lambda_ridge``
     - 0.01
     - Regularization of the classifier that predicts the labels.
   * - ``eta_kernel``
     - 0.1
     - Weight of the class alignment.

How it works
------------

After the two steps, M3D trains a kernel classifier on session 1 and predicts session 2. From these labels it computes how
far the sessions are apart, overall and for each class, and trains the classifier again. The final components come from
the kernel with this correction. M3D never sees the true labels of session 2.

Reference
---------

Luo, T., Zhang, J., Qiu, Y., Zhang, L., Hu, Y., Yu, Z., & Liang, Z. (2024). M3D: Manifold-based domain adaptation with
dynamic distribution for non-deep transfer learning in cross-subject and cross-session EEG-based emotion recognition.
arXiv:2404.15615. https://arxiv.org/abs/2404.15615

See also: :doc:`tca`, :doc:`sa`, :doc:`all methods compared <../choose>`.
