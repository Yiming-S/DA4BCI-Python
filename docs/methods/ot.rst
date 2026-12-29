.. meta::
   :description: Optimal transport domain adaptation in Python for EEG, with automatic regularization and a convergence check. Example with scikit-learn and reference.

Optimal transport (OT) for EEG features
=======================================

OT finds the cheapest way to move the trials of session 1 onto those of session 2. Each trial then becomes a weighted
average of the trials that it was matched with.

When to use it
--------------

- The clusters change their shape, and matching means and covariances is not enough.
- Both sessions have similar class proportions. OT matches all trials, so extra trials of one class are matched with the
  other class.

OT is slower than the linear methods. Check ``converged`` before you use the result.

Example
-------

The example trains a classifier on session 1 and tests it on session 2.

.. example::
   :data: two_sessions
   :plot: Two scatter plots of the trials along the classifier score, before and after optimal transport. Before, many trials of session 2 lie on the wrong side of the decision line. Afterwards nearly all lie on the correct side.
   :caption: Color marks the session, shape marks the class. The classifier was trained on session 1 and decides at the dashed line.

   def accuracy(train, test):
       return LinearDiscriminantAnalysis().fit(train, labels).score(test, labels)

   fit = domain_adaptation(source, target, method="ot")
   print("Converged:", fit["converged"])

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
   * - ``eps``
     - ``None``
     - Regularization. The default follows from the distances between the trials. A larger value gives a smoother result and is faster.
   * - ``maxit``
     - 1000
     - Largest number of iterations.
   * - ``tol``
     - 1e-7
     - Tolerance for the stopping rule.
   * - ``cost``
     - ``"sqeuclidean"``
     - Cost of a move: squared distance, or ``"euclidean"`` for the distance.

How it works
------------

The Sinkhorn algorithm finds a transport plan, a table that says how much of each trial of session 1 goes to each trial of
session 2. The plan is stored under ``ot_plan``. The keys ``epsilon``, ``iterations``, ``residual`` and ``converged``
describe the computation.

Reference
---------

Courty, N., Flamary, R., Tuia, D., & Rakotomamonjy, A. (2017). Optimal transport for domain adaptation. *IEEE Transactions
on Pattern Analysis and Machine Intelligence*, 39(9), 1853–1865. https://doi.org/10.1109/TPAMI.2016.2615921

See also: :doc:`coral`, :doc:`all methods compared <../choose>`.
