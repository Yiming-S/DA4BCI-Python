"""Online recentering, one trial at a time."""

import numpy as np


def _observation(x, name):
    x = np.array(x, dtype=float)
    if not np.isfinite(x).all():
        raise ValueError(f"{name} must be finite.")
    if x.ndim == 2:
        if x.shape[0] != x.shape[1]:
            raise ValueError(f"{name} has shape {x.shape}; a covariance matrix must be square.")
        if not np.allclose(x, x.T, rtol=1e-8, atol=1e-8 * np.abs(x).max()):
            raise ValueError(f"{name} must be symmetric.")
        x = (x + x.T) / 2
    elif x.ndim != 1:
        raise ValueError(f"{name} has shape {x.shape}; pass one feature vector or one covariance matrix.")
    return x


def _power(A, power, name="x"):
    values, vectors = np.linalg.eigh((A + A.T) / 2)
    if values[0] <= 1e-14 * abs(values[-1]):
        raise ValueError(f"{name} must be positive definite. Regularize the covariance matrix first.")
    return (vectors * values ** power) @ vectors.T


def recenter_init(reference=None, weight=None, rate=0.0, metric="riemann"):
    """Start online recentering.

    Parameters
    ----------
    reference : ndarray (p,) or (c, c), or None
        Starting reference, for example the mean of the source. None starts from
        the first trial, as in the Generic Recentering of Kumar et al. (2024).
        They step by 1/(i+1) at trial i; the step here is 1/i, so that the
        reference is the mean of all trials seen so far.
    weight : float or None
        Number of trials that the starting reference counts for. The default is 1.
    rate : float
        Smallest step, from 0 to 1. With 0 every trial has the same weight. A
        larger value forgets old trials, which follows a drift.
    metric : str
        Mean of covariance matrices: 'riemann' or 'euclid'. 'euclid' is the
        online form of Euclidean alignment. Feature vectors do not use it.

    Returns
    -------
    dict state for recenter_update().
    """
    if metric not in ("riemann", "euclid"):
        raise ValueError("metric must be 'riemann' or 'euclid'.")
    if not 0 <= rate <= 1:
        raise ValueError("rate must be between 0 and 1.")
    if reference is None:
        if weight is not None:
            raise ValueError("weight needs a starting reference.")
        count = 0.0
    else:
        reference = _observation(reference, "reference")
        if reference.ndim == 2:
            _power(reference, 1, "reference")
        count = 1.0 if weight is None else float(weight)
        if not (count > 0 and np.isfinite(count)):
            raise ValueError("weight must be positive and finite.")
    return {"reference": reference, "count": count, "rate": float(rate), "metric": metric}


def recenter_update(state, x):
    """Update the reference with one trial, then recenter this trial.

    Only the current and earlier trials are used, and no labels. A feature vector
    becomes x - reference. A covariance matrix C becomes W @ C @ W, where W is the
    inverse square root of the reference; apply W to the EEG trial itself with
    ``transform @ trial``.

    Recenter the source with its complete mean before you train the classifier.

    Parameters
    ----------
    state : dict
        From recenter_init or the previous recenter_update.
    x : ndarray (p,) or (c, c)
        Feature vector or covariance matrix of one trial.

    Returns
    -------
    dict with 'state', 'output' and 'transform' (None for a feature vector).
    """
    x = _observation(x, "x")
    reference, count = state["reference"], state["count"] + 1
    if reference is None:
        reference = x
    elif reference.shape != x.shape:
        raise ValueError(f"x has shape {x.shape} but the reference has shape {reference.shape}.")
    else:
        step = max(1 / count, state["rate"])
        if x.ndim == 2 and state["metric"] == "riemann":
            root, inverse = _power(reference, 0.5), _power(reference, -0.5)
            reference = root @ _power(inverse @ x @ inverse, step) @ root
            reference = (reference + reference.T) / 2
        else:
            reference = reference + step * (x - reference)

    transform = None
    if x.ndim == 1:
        output = x - reference
    else:
        transform = _power(reference, -0.5)
        output = transform @ x @ transform
        output = (output + output.T) / 2
    return {"state": {**state, "reference": reference, "count": count},
            "output": output, "transform": transform}
