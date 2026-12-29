"""Subspace Alignment (SA)."""

import numpy as np
from da4bci.methods.tca import _orient_columns


def domain_adaptation_sa(source_data, target_data, k=10):
    """Subspace Alignment via PCA.

    Parameters
    ----------
    source_data : ndarray (n_s, p)
    target_data : ndarray (n_t, p)
    k : int
        Number of principal components.

    Returns
    -------
    dict with 'weighted_source_data', 'target_data', 'eigenvalue' (W matrix).
    """
    source_data = np.asarray(source_data, dtype=float)
    target_data = np.asarray(target_data, dtype=float)
    if source_data.shape[1] != target_data.shape[1]:
        raise ValueError("Source and target must have the same feature count")
    k = min(k, source_data.shape[1], len(source_data) - 1, len(target_data) - 1)
    if k < 1 or int(k) != k:
        raise ValueError("SA requires positive integer k and at least two rows per domain")

    def pca(x):
        # Sample standard deviations match R's prcomp(scale. = TRUE).
        sd = x.std(axis=0, ddof=1)
        scaled = (x - x.mean(axis=0)) / np.where(sd == 0, 1, sd)
        vt = np.linalg.svd(scaled, full_matrices=False)[2]
        basis = _orient_columns(vt[:int(k)].T)
        return basis, scaled @ basis

    Z_s, scores_s = pca(source_data)
    Z_t, scores_t = pca(target_data)
    W = Z_s.T @ Z_t
    return {
        "weighted_source_data": scores_s @ W,
        "target_data": scores_t,
        "eigenvalue": W,
    }
