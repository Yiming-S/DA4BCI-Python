"""Riemannian-Distance-Based Alignment (RD)."""

import numpy as np
from scipy.linalg import svd
from da4bci.geometry.spd import _unit_scale


def domain_adaptation_riemannian(source_data, target_data, ridge=None, pinv_tol=1e-10):
    """Procrustes-like alignment using Riemannian distance.

    Parameters
    ----------
    source_data : ndarray (n_s, p)
    target_data : ndarray (n_t, p)
    ridge : float or None
        Added to the diagonal of both covariances. By default use 1e-6,
        multiplied by the mean variance of the domain when this is below 1.
        A number is used as given.
    pinv_tol : float

    Returns
    -------
    dict with 'weighted_source_data', 'target_data', 'rotation_matrix',
         'cov_source_aligned', 'riemannian_distance'.
    """
    source_data = np.asarray(source_data, dtype=float)
    target_data = np.asarray(target_data, dtype=float)
    p = source_data.shape[1]

    # Covariance with ridge
    def regularized_cov(x):
        C = np.atleast_2d(np.cov(x, rowvar=False, ddof=1))
        return C + (1e-6 * _unit_scale(C) if ridge is None else ridge) * np.eye(p)

    C_source = regularized_cov(source_data)
    C_target = regularized_cov(target_data)

    # Invert C_source
    try:
        inv_Cs = np.linalg.inv(C_source)
    except np.linalg.LinAlgError:
        U, s, Vt = svd(C_source)
        d_inv = np.where(s > pinv_tol, 1.0 / s, 0.0)
        inv_Cs = Vt.T @ np.diag(d_inv) @ U.T

    # Riemannian distance
    eig_vals = np.linalg.eigvals(inv_Cs @ C_target)
    riem_dist = float(np.sqrt(np.sum(np.log(np.real(eig_vals)) ** 2)))

    # Procrustes alignment
    U_s = svd(C_source)[0]
    U_t = svd(C_target)[0]
    # Eigenvectors have arbitrary signs. Pair each source axis with the nearer
    # direction of its target axis. Orienting the domains separately can
    # reflect an axis after a small change in the data.
    signs = np.where(np.sum(U_s * U_t, axis=0) < 0, -1.0, 1.0)
    R = (U_s * signs) @ U_t.T

    C_source_aligned = R.T @ C_source @ R

    return {
        "weighted_source_data": source_data @ R,
        "target_data": target_data,
        "rotation_matrix": R,
        "cov_source_aligned": C_source_aligned,
        "riemannian_distance": riem_dist,
    }
