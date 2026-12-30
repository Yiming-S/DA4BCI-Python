.. meta::
   :description: Compare 11 EEG domain adaptation methods in Python. Align features across sessions or participants, measure distribution shift and decode unlabeled target trials.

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

DA4BCI is a Python package for aligning EEG features across recording sessions or participants.
Use :func:`~da4bci.domain_adaptation` to compare 11 methods on the same two feature matrices.
Each row represents one trial. Both matrices must have the same features in the same order.

For :doc:`cross-session EEG decoding with MNE-Python and scikit-learn <eeg>`, use labeled trials
from the first session to train a classifier. DA4BCI uses unlabeled target trials from the second
session for alignment. Keep their labels for scoring.

:doc:`Choose a method <choose>` · :doc:`Cite DA4BCI <cite>` ·
`Python project overview <https://yimings.com.cn/portfolio/2026-python-package-da4bci/>`__ ·
`R documentation <https://yiming-s.github.io/DA4BCI/>`__

Install
-------

.. code-block:: sh

   python -m pip install da4bci

It needs Python 3.9 or later, NumPy, SciPy, scikit-learn and Matplotlib.

.. _first-example:

Align two sessions with CORAL
-----------------------------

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

Working with EEG trials
-----------------------

In Python, the :doc:`motor imagery tutorial <eeg>` uses MNE-Python to turn each trial into
14 band-power features. It compares three alignment methods against a classifier trained
without adaptation.

In R, you can whiten the signals with `eegwhiten <https://yiming-s.github.io/eegwhiten/>`__
and extract trial features with `BCIFeatR <https://yiming-s.github.io/BCIFeatR/>`__.
Fit these transforms on the training session and reuse them on the second session.
The `cross-session classification tutorial in R <https://yimings.com.cn/eeg-cross-session-classification-in-r/>`__
shows how to use the resulting feature matrices with DA4BCI.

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

- :doc:`Extract band power from EEG epochs and classify motor imagery <eeg>`.
- :doc:`Decode while the trials arrive <online>`, without waiting for the end of the session.
- :doc:`Measure how far two sessions are apart <measure>`.
- `Compare the Python and R implementations <https://github.com/Yiming-S/DA4BCI-Python/blob/main/validation/README.md>`__
  on the same recordings, or use the `R package documentation <https://yiming-s.github.io/DA4BCI/>`__.
