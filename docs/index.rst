.. meta::
   :description: DA4BCI is a Python package with eleven domain adaptation methods for EEG. Align features across sessions or participants and decode without target labels.

DA4BCI: domain adaptation for EEG in Python
===========================================

.. toctree::
   :hidden:
   :caption: Start

   Overview <self>
   Choose a method <choose>
   Cite <cite>

.. toctree::
   :hidden:
   :caption: Guides

   EEG with MNE <eeg>
   Online decoding <online>
   Measure a shift <measure>

.. toctree::
   :hidden:
   :caption: Methods

   CORAL <methods/coral>
   SA <methods/sa>
   TCA <methods/tca>
   MIDA <methods/mida>
   GFK <methods/gfk>
   RD <methods/rd>
   PT <methods/pt>
   ART <methods/art>
   OT <methods/ot>
   M3D <methods/m3d>
   LSC <methods/lsc>

.. toctree::
   :hidden:
   :caption: Reference

   All functions <api>

An EEG decoder that works in one session often fails in the next. The electrodes sit elsewhere, the signals have
another strength, and the features move. DA4BCI brings the trials of both sessions back together, so that a classifier
trained on the first session can be used on the second. It needs no class labels from the second session.

The package has eleven methods behind one function. The input is a table of features per session, with one trial per row.

Install
-------

.. code-block:: sh

   python -m pip install da4bci

It needs Python 3.9 or later, NumPy, SciPy, scikit-learn and Matplotlib.

First example
-------------

The example simulates two sessions. It trains a classifier on session 1 and tests it on session 2, before and after
:doc:`CORAL <methods/coral>`.

.. example::
   :data: two_sessions
   :plot: Two scatter plots. Before adaptation the trials of session 2 lie away from those of session 1. After CORAL the two classes of both sessions lie over each other.
   :caption: Color marks the session, shape marks the class. The classifier was trained on session 1 and decides at the dashed line.

   def accuracy(train, test):
       return LinearDiscriminantAnalysis().fit(train, labels).score(test, labels)

   fit = domain_adaptation(source, target, method="coral")

   print(f"Before  {accuracy(source, target):.0%}")
   print(f"After   {accuracy(fit['weighted_source_data'], fit['target_data']):.0%}")

The labels of session 2 are used only to count correct predictions.

Always use the two returned matrices together. Several methods change both sessions, and some return fewer columns.

Methods
-------

.. list-table::
   :header-rows: 1
   :widths: 34 46 20

   * - Method
     - What it does
     - Needs labels
   * - :doc:`Correlation alignment (CORAL) <methods/coral>`
     - Gives session 1 the mean and covariance of session 2
     - No
   * - :doc:`Subspace alignment (SA) <methods/sa>`
     - Rotates the main directions of session 1 onto those of session 2
     - No
   * - :doc:`Transfer component analysis (TCA) <methods/tca>`
     - Finds components in which the two sessions have similar means
     - No
   * - :doc:`Maximum independence domain adaptation (MIDA) <methods/mida>`
     - Finds components that say little about the session
     - No
   * - :doc:`Geodesic flow kernel (GFK) <methods/gfk>`
     - Averages over all subspaces between the two sessions
     - No
   * - :doc:`Riemannian distance alignment (RD) <methods/rd>`
     - Rotates the covariance axes only
     - No
   * - :doc:`Parallel transport (PT) <methods/pt>`
     - Moves the covariance along the shortest path between the sessions
     - No
   * - :doc:`Aligned Riemannian transport (ART) <methods/art>`
     - Matches means and shrinkage covariances
     - No
   * - :doc:`Optimal transport (OT) <methods/ot>`
     - Moves each trial of session 1 toward similar trials of session 2
     - No
   * - :doc:`M3D <methods/m3d>`
     - Aligns in two steps, then refines with predicted labels
     - Session 1
   * - :doc:`Label-shift centering (LSC) <methods/lsc>`
     - Centers a session in which one class is more frequent
     - Session 1

:doc:`choose` compares them on the same data.

Next steps
----------

- :doc:`Use it with MNE-Python and scikit-learn <eeg>`, from epochs to predictions.
- :doc:`Decode while the trials arrive <online>`, without waiting for the end of the session.
- :doc:`Measure how far two sessions are apart <measure>`.
- `R package <https://yiming-s.github.io/DA4BCI/>`__ with the same methods. Python 0.4.0 and R 0.3.0 give the same results.
