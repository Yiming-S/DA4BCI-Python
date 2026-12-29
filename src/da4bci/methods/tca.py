"""Transfer Component Analysis (TCA)."""

import numpy as np
from scipy.sparse.linalg import ArpackNoConvergence, eigsh

from da4bci.metrics.kernels import _bandwidth, rbf_kernel


def domain_adaptation_tca(source_data, target_data, k=10, sigma=None, mu=1):
    """TCA: project source/target onto shared latent space to reduce MMD.

    Parameters
    ----------
    source_data : ndarray (n_s, p)
    target_data : ndarray (n_t, p)
    k : int
        Number of latent components.
    sigma : float or None
        RBF bandwidth. By default use
        ``sigma_med(source_data, target_data)``.
    mu : float
        Regularization.

    Returns
    -------
    dict with 'weighted_source_data', 'target_data', 'eigenvalue'.
    """
    source_data = np.asarray(source_data, dtype=float)
    target_data = np.asarray(target_data, dtype=float)

    X = np.vstack([source_data, target_data])
    n_s = source_data.shape[0]

    if not np.isfinite(mu) or mu <= 0:
        raise ValueError("mu must be positive")
    K = rbf_kernel(X, X, _bandwidth(source_data, target_data, sigma))
    np.fill_diagonal(K, 1.0)
    a = K[:, :n_s].mean(axis=1) - K[:, n_s:].mean(axis=1)

    # For A = mu I + a a', apply sqrt(mu) A^(-1/2) in O(n^2).
    # Transform the generalized eigenproblem by congruence, then map
    # the eigenvectors back to the original coordinates.
    size = a @ a

    def whiten(v):
        if size == 0:
            return v
        return v - ((1 - np.sqrt(mu / (mu + size))) / size) * np.outer(a, a @ v)

    C = whiten(K - K.mean(axis=1, keepdims=True))
    W = whiten(_leading_vectors(C @ C.T, k))
    Z = K @ W
    norms = np.linalg.norm(Z - Z.mean(axis=0), axis=0)
    valid = norms > norms.max() * np.sqrt(np.finfo(float).eps * len(X))
    if not np.any(valid):
        raise ValueError("TCA requires a nonconstant kernel")
    W = _orient_columns(W[:, valid] / norms[valid])
    Z = K @ W
    return {
        "weighted_source_data": Z[:n_s],
        "target_data": Z[n_s:],
        "eigenvalue": W,
    }


def _leading_vectors(matrix, k):
    """Select the largest algebraic eigenvalues, including for indefinite MIDA."""
    if not np.isfinite(k) or k < 1 or k != int(k):
        raise ValueError("k must be a positive integer")
    n = len(matrix)
    k = min(int(k), n)
    if n > 512 and k < n / 2:
        try:
            values, V = eigsh(matrix, k=k, which="LA", v0=np.sin(np.arange(1, n+1)),
                              tol=1e-12)
            return V[:, np.argsort(values)[::-1]]
        except ArpackNoConvergence:
            pass
    return np.linalg.eigh(matrix)[1][:, -k:][:, ::-1]


def _orient_columns(vectors):
    """Make the largest absolute loading in each column positive."""
    pivots = np.argmax(np.abs(vectors), axis=0)
    return vectors * np.where(vectors[pivots, np.arange(len(pivots))] < 0, -1, 1)
