"""Correlation Alignment (CORAL)."""

import numpy as np


def domain_adaptation_coral(source_data, target_data, lam=1e-5):
    """CORAL: map the source by Cs^(-1/2) Ct^(1/2) with symmetric roots.

    Parameters
    ----------
    source_data : ndarray (n_s, p)
    target_data : ndarray (n_t, p)
    lam : float, regularization for covariance.

    Returns
    -------
    dict with 'weighted_source_data', 'target_data'.
    """
    source_data = np.asarray(source_data, dtype=float)
    target_data = np.asarray(target_data, dtype=float)
    if not np.isfinite(source_data).all() or not np.isfinite(target_data).all():
        raise ValueError("CORAL requires finite features")
    p = source_data.shape[1]

    def regularize_cov(C, eps=1e-6):
        return C + np.diag(eps * np.diag(C))

    cov_source = np.cov(source_data, rowvar=False, ddof=1) + lam * np.eye(p)
    cov_target = np.cov(target_data, rowvar=False, ddof=1) + lam * np.eye(p)
    cov_source = regularize_cov(cov_source, lam)
    cov_target = regularize_cov(cov_target, lam)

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
    source_aligned = source_data @ M

    return {
        "weighted_source_data": source_aligned,
        "target_data": target_data,
    }
