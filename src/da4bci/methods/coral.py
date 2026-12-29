"""Correlation Alignment (CORAL)."""

import numpy as np
from da4bci.geometry.spd import _unit_scale


def domain_adaptation_coral(source_data, target_data, lam=None, center=True):
    """CORAL: map the source by Cs^(-1/2) Ct^(1/2) with symmetric roots.

    Parameters
    ----------
    source_data : ndarray (n_s, p)
    target_data : ndarray (n_t, p)
    lam : float or None
        Regularization for covariance. By default use 1e-5,
        multiplied by the mean variance of the domain when this is below 1.
        A number is used as given.
    center : bool
        Map the centered source and add the target mean. With False
        the map also multiplies the source mean, which can move the domains
        further apart. False was the behavior up to version 0.3.0.

    Returns
    -------
    dict with 'weighted_source_data', 'target_data'.
    """
    source_data = np.asarray(source_data, dtype=float)
    target_data = np.asarray(target_data, dtype=float)
    if not np.isfinite(source_data).all() or not np.isfinite(target_data).all():
        raise ValueError("CORAL requires finite features")
    p = source_data.shape[1]

    def regularized_cov(x):
        C = np.atleast_2d(np.cov(x, rowvar=False, ddof=1))
        eps = 1e-5 if lam is None else lam
        C = C + (eps * _unit_scale(C) if lam is None else eps) * np.eye(p)
        return C + np.diag(eps * np.diag(C))

    cov_source = regularized_cov(source_data)
    cov_target = regularized_cov(target_data)

    def spd_power(C, power):
        # Invert only directions above roundoff, as a pseudoinverse does.
        values, vectors = np.linalg.eigh(C)
        keep = values > p * np.finfo(float).eps * values[-1]
        scale = np.zeros(p)
        scale[keep] = values[keep] ** power
        return (vectors * scale) @ vectors.T

    # Any whitening factor matches the covariances, including factors that
    # rotate the classes. The symmetric roots of Sun et al. (2016) leave the
    # source unchanged when the domains agree and ignore the column order.
    M = spd_power(cov_source, -0.5) @ spd_power(cov_target, 0.5)
    if center:
        source_aligned = (source_data - source_data.mean(axis=0)) @ M + target_data.mean(axis=0)
    else:
        source_aligned = source_data @ M

    return {
        "weighted_source_data": source_aligned,
        "target_data": target_data,
    }
