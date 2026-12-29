.. meta::
   :description: Which domain adaptation method suits your EEG features? Start from the kind of shift, compare eleven methods on the same data, and test them on held-out labels.

Choose a domain adaptation method for EEG
=========================================

No method is best for every data set. Start with a simple one, compare it with no adaptation, and keep it only if it
predicts better on trials that it has not seen.

Start here
----------

1. Remove the mean of each session. This is often most of the gain, and every other method has to beat it.
2. Try :doc:`CORAL <methods/coral>` or :doc:`ART <methods/art>` if the spread or the correlations of the features differ.
3. Try :doc:`SA <methods/sa>` if you also want fewer features.
4. Try the slower methods, such as :doc:`OT <methods/ot>`, :doc:`TCA <methods/tca>` or :doc:`M3D <methods/m3d>`, only
   after these.

By kind of shift
----------------

.. list-table::
   :header-rows: 1
   :widths: 44 56

   * - What differs between the sessions
     - Methods to try
   * - Means
     - Centering, :doc:`CORAL <methods/coral>`, :doc:`PT <methods/pt>`, :doc:`ART <methods/art>`
   * - Variances or correlations
     - :doc:`CORAL <methods/coral>`, :doc:`PT <methods/pt>`, :doc:`ART <methods/art>`, :doc:`SA <methods/sa>`
   * - Main directions
     - :doc:`SA <methods/sa>`, :doc:`TCA <methods/tca>`, :doc:`GFK <methods/gfk>`, :doc:`MIDA <methods/mida>`
   * - Shape of the clusters
     - :doc:`OT <methods/ot>`, :doc:`TCA <methods/tca>`, :doc:`MIDA <methods/mida>`
   * - Class proportions
     - :doc:`LSC <methods/lsc>`, or :func:`~da4bci.label_shift_em` if only the proportions differ

All methods on the same data
----------------------------

These are the simulated sessions of the :doc:`first example <index>`. Each panel shows the two matrices that a method
returns.

.. example::
   :data: two_sessions
   :figure: all_methods
   :plot: Twelve small scatter plots, one without adaptation and one per method. In most panels the two sessions overlap after adaptation. With RD they stay apart.
   :caption: Color marks the session, shape marks the class. Each classifier was trained on session 1 and decides at the dashed line.

   def accuracy(train, test):
       return LinearDiscriminantAnalysis().fit(train, labels).score(test, labels)

   controls = {
       "coral": {}, "sa": {"k": 4}, "tca": {"k": 4}, "mida": {"k": 4},
       "gfk": {"dim_subspace": 3}, "rd": {}, "pt": {}, "art": {}, "ot": {},
       "m3d": {"source_labels": labels}, "lsc": {"source_labels": labels},
   }

   fits = {}
   print(f"{'none':6} {accuracy(source, target):.0%}")
   for method, control in controls.items():
       a, b = source, target
       if method == "gfk":  # GFK does not remove a difference of the means
           a, b = a - a.mean(axis=0), b - b.mean(axis=0)
       fit = domain_adaptation(a, b, method, control)
       fits[method.upper()] = fit["weighted_source_data"], fit["target_data"]
       print(f"{method:6} {accuracy(*fits[method.upper()]):.0%}")

One simulated pair of sessions shows what the methods do. It does not rank them. For your own data, repeat the
comparison over several sessions or participants.

Compare them fairly
-------------------

- Keep the target labels for scoring. If you choose a method or a setting by its target accuracy, report the accuracy on
  other sessions or participants.
- Train a new classifier for every method, on the returned source matrix.
- A smaller distance between the sessions does not guarantee better predictions. See :doc:`measure`.
- With few trials, use few components and a method with shrinkage (PT or ART).

The repository has a `benchmark on nine public motor imagery data sets
<https://github.com/Yiming-S/DA4BCI-Python/tree/main/benchmark/real_eeg>`__ with all result tables.
