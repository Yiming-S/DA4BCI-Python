"""Parallel Transport (PT) on the SPD cone manifold."""

import numpy as np
from da4bci.geometry.spd import LW_covariance


def domain_adaptation_pt(source_data, target_data):
    """PT: E = (C_T C_S^{-1})^{1/2}, map source covariance to target.

    Parameters
    ----------
    source_data : ndarray (n_s, p)
    target_data : ndarray (n_t, p)

    Returns
    -------
    dict with 'weighted_source_data', 'target_data', 'transformation_matrix'.
    """
    source_data = np.asarray(source_data, dtype=float)
    target_data = np.asarray(target_data, dtype=float)

    mu_S = source_data.mean(axis=0)
    mu_T = target_data.mean(axis=0)
    Xs_c = source_data - mu_S

    C_S = LW_covariance(Xs_c)
    C_T = LW_covariance(target_data - mu_T)

    # For Cs = L L.T, Ct @ inv(Cs) is similar to the symmetric matrix
    # B = inv(L) @ Ct @ inv(L.T). Its principal root is L @ sqrt(B) @ inv(L).
    # Symmetrizing Ct @ inv(Cs) itself changes the transport for noncommuting Cs, Ct.
    L = np.linalg.cholesky(C_S)
    B = np.linalg.solve(L, C_T)
    B = np.linalg.solve(L, B.T).T
    values, vectors = np.linalg.eigh((B + B.T) * 0.5)
    if values.min() <= 0:
        raise ValueError("PT requires positive definite covariance estimates.")
    root = (vectors * np.sqrt(values)) @ vectors.T
    M = np.linalg.solve(L.T, (L @ root).T)

    Xs_aligned = Xs_c @ M + mu_T

    return {
        "weighted_source_data": Xs_aligned,
        "target_data": target_data,
        "transformation_matrix": M,
    }
