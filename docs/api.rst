.. meta::
   :description: Reference of all functions in the DA4BCI Python package: domain adaptation, online recentering, distances between EEG sessions, reweighting and plots.

All functions
=============

.. currentmodule:: da4bci

Import every function from ``da4bci``.

Adapt
-----

Use :func:`domain_adaptation` for all methods. The functions of the single methods take the same settings as arguments.

.. autofunction:: domain_adaptation
.. autofunction:: domain_adaptation_coral
.. autofunction:: domain_adaptation_sa
.. autofunction:: domain_adaptation_tca
.. autofunction:: domain_adaptation_mida
.. autofunction:: domain_adaptation_gfk
.. autofunction:: domain_adaptation_riemannian
.. autofunction:: domain_adaptation_pt
.. autofunction:: domain_adaptation_art
.. autofunction:: domain_adaptation_ot
.. autofunction:: domain_adaptation_m3d
.. autofunction:: domain_adaptation_lsc

Align trials
------------

.. autofunction:: euclidean_alignment
.. autofunction:: recenter_init
.. autofunction:: recenter_update

Reweight
--------

.. autofunction:: kmm_weights
.. autofunction:: label_shift_em

Measure
-------

.. autofunction:: distance_summary
.. autofunction:: evaluate_shift
.. autofunction:: compute_mmd
.. autofunction:: compute_energy
.. autofunction:: compute_wasserstein
.. autofunction:: compute_mahalanobis
.. autofunction:: compute_geodesic
.. autofunction:: proxy_a_distance
.. autofunction:: ph_init
.. autofunction:: ph_update

Covariance matrices
-------------------

.. autofunction:: LW_covariance
.. autofunction:: riemannian_mean
.. autofunction:: matrix_power
.. autofunction:: log_map
.. autofunction:: exp_map
.. autofunction:: align_riemannian_transport

Kernels and helpers
-------------------

.. autofunction:: rbf_kernel
.. autofunction:: sigma_med
.. autofunction:: compute_distance_matrix
.. autofunction:: orthonormal_complement

Plot
----

.. autofunction:: plot_data_comparison
