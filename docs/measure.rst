.. meta::
   :description: Measure distribution shift between EEG sessions in Python with MMD, energy distance, Wasserstein distance, proxy A-distance and more, and detect a drift online.

Measure the shift between EEG sessions
======================================

:func:`~da4bci.distance_summary` reports how far two sets of trials are apart. Compare the values before and after
adaptation.

.. example::
   :data: two_sessions

   from da4bci import distance_summary, sigma_med

   fit = domain_adaptation(source, target, method="coral")
   bandwidth = sigma_med(source, target)
   before = distance_summary(source, target, sigma=bandwidth)
   a, b = fit["weighted_source_data"], fit["target_data"]
   after = distance_summary(a, b, sigma=bandwidth)

   for name in ["MMD", "Energy", "Wasserstein", "Mahalanobis", "PAD"]:
       print(f"{name:12} {before[name]:6.3f} {after[name]:6.3f}")

Keep the bandwidth of the maximum mean discrepancy (MMD) fixed, as above. With a new bandwidth the two values cannot be
compared.

Measures
--------

.. list-table::
   :header-rows: 1
   :widths: 22 78

   * - Name
     - What it compares
   * - ``MMD``, ``MMD2``
     - Means in a kernel space. ``MMD2`` is the square.
   * - ``Energy``
     - Distances between trials of different sessions with those inside each session. It has no settings.
   * - ``Wasserstein``
     - The average distance that trials must move to turn one session into the other.
   * - ``Mahalanobis``
     - The means only, in units of the pooled spread.
   * - ``PAD``
     - How well a classifier can tell the sessions apart. Values near 0 mean that it cannot.
   * - ``Geodesic``
     - The subspaces that the trials span. It is 0 when both sessions have more trials than features.

What a distance does not tell you
---------------------------------

- A method can bring the sessions together and still mix the classes. Check the predictions on held-out labels.
- Scale and number of columns change every distance. Values of CORAL and SA, for example, are not comparable.

Notice a drift during a session
-------------------------------

The Page-Hinkley test raises an alarm when the mean of a stream increases. Feed it any number that you can compute for
each trial, such as the distance from the training mean.

.. example::

   import numpy as np
   from da4bci import ph_init, ph_update

   rng = np.random.default_rng(0)
   # The mean rises after trial 150.
   stream = np.r_[rng.normal(10, 1, 150), rng.normal(12, 1, 100)]

   state = ph_init(delta=0.5, lambda_=10)
   for trial, value in enumerate(stream, start=1):
       step = ph_update(state, value)
       state = step["state"]
       if step["change"]:
           print("Change reported at trial", trial)
           break

``delta`` is the increase that you tolerate and ``lambda_`` the size of the alarm threshold, both in the units of the
stream. To notice a decrease, pass the negative values.
