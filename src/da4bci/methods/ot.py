"""Entropy-Regularized Optimal Transport (Sinkhorn-Knopp) with Barycentric Mapping."""

import numpy as np


def domain_adaptation_ot(source_data, target_data, eps=None, maxit=1000,
                         tol=1e-7, cost="sqeuclidean"):
    """Sinkhorn OT with barycentric mapping.

    Parameters
    ----------
    source_data : ndarray (n, d)
    target_data : ndarray (m, d)
    eps : positive float or None
        By default use the larger of 5% of the median cost and 1/500 of
        the largest cost after subtracting column and then row minima.
        For zero costs any positive value works and we use 1.
    maxit : int
        Largest number of iterations.
    tol : float
    cost : str
        'sqeuclidean' or 'euclidean'.

    Returns
    -------
    dict with 'weighted_source_data', 'target_data', 'ot_plan', 'cost',
         'epsilon', 'iterations', 'converged', 'residual'.
    """
    Xs = np.asarray(source_data, dtype=float)
    Xt = np.asarray(target_data, dtype=float)
    if Xs.ndim != 2 or Xt.ndim != 2 or Xs.shape[1] != Xt.shape[1] or not len(Xs) or not len(Xt):
        raise ValueError("Provide nonempty matrices with equal feature counts")
    if eps is not None and (not np.isfinite(eps) or eps <= 0):
        raise ValueError("eps must be positive")
    if not np.isfinite(maxit) or maxit < 1 or maxit != int(maxit):
        raise ValueError("maxit must be a positive integer")
    maxit = int(maxit)
    if not np.isfinite(tol) or tol <= 0:
        raise ValueError("tol must be positive")
    if cost not in ("euclidean", "sqeuclidean"):
        raise ValueError("cost must be 'euclidean' or 'sqeuclidean'")

    n = Xs.shape[0]
    m = Xt.shape[0]

    # Cost matrix
    XXs = np.sum(Xs ** 2, axis=1)
    XXt = np.sum(Xt ** 2, axis=1)
    Csq = XXs[:, None] + XXt[None, :] - 2.0 * Xs @ Xt.T
    Csq = np.maximum(Csq, 0.0)
    C = np.sqrt(Csq) if cost == "euclidean" else Csq

    # Sinkhorn
    r = np.ones(n) / n
    c = np.ones(m) / m

    # Row/column offsets preserve the balanced OT solution and prevent
    # an entire row or column from underflowing at large costs.
    shifted = C
    if not np.isfinite(C).all():
        raise ValueError("OT requires finite costs")
    if eps is None or C.max() / eps > 500:
        shifted = C - C.min(axis=0)
        shifted = shifted - shifted.min(axis=1, keepdims=True)
    if eps is None:
        eps = float(max(0.05 * np.median(C), shifted.max() / 500))
        if eps == 0:
            eps = 1.0
        if C.max() / eps <= 500:
            shifted = C
    K = np.exp(-shifted / eps)
    tiny = np.finfo(float).tiny
    K = np.maximum(K, tiny)

    u = np.ones(n)
    v = np.ones(m)

    residual = np.inf
    iters = 0
    for it in range(1, maxit + 1):
        iters = it
        Kv = K @ v
        Kv = np.maximum(Kv, tiny)
        u = r / Kv

        Ktu = K.T @ u
        Ktu = np.maximum(Ktu, tiny)
        v = c / Ktu

        # Marginal residual without materializing the full n*m plan:
        # the row marginal of P is u * (K @ v), the column marginal is v * (K.T @ u).
        residual = max(np.max(np.abs(u * (K @ v) - r)),
                       np.max(np.abs(v * Ktu - c)))
        if not np.isfinite(residual) or residual <= tol:
            break

    converged = np.isfinite(residual) and residual <= tol

    # Transport plan (built once) + barycentric mapping
    P = (u[:, None] * K) * v[None, :]
    rs = P.sum(axis=1)
    rs = np.maximum(rs, tiny)
    Xs_map = (P @ Xt) / rs[:, None]

    return {
        "weighted_source_data": Xs_map,
        "target_data": Xt,
        "ot_plan": P,
        "cost": C,
        "epsilon": eps,
        "iterations": iters,
        "converged": converged,
        "residual": float(residual),
    }
