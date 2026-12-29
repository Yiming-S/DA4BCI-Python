"""Maximum Independence Domain Adaptation (MIDA)."""

import numpy as np
from da4bci.metrics.kernels import _bandwidth, rbf_kernel
from da4bci.methods.tca import _leading_vectors, _orient_columns


def domain_adaptation_mida(source_data, target_data, k=10, sigma=None, mu=0.1,
                           maximize=False):
    """MIDA: HSIC-based domain adaptation.

    Parameters
    ----------
    source_data : ndarray (n_s, p)
    target_data : ndarray (n_t, p)
    k : int
        Components to keep.
    sigma : float or None
        RBF bandwidth. By default use
        ``sigma_med(source_data, target_data)``. The kernel also sees a 0/1
        domain column, so rescale features that are much smaller than 1.
    mu : float
        Regularization.
    maximize : bool
        Maximize (True) or minimize (False) domain dependence.
        Corresponds to R's ``max`` parameter. The default False is the
        independence objective in Yan et al., Eq. (7),
        doi:10.1109/TCYB.2016.2633306. True rewards dependence instead and was
        the default up to version 0.2.0.

    Returns
    -------
    dict with 'weighted_source_data', 'target_data', 'eigenvalue'.
    """
    source_data = np.asarray(source_data, dtype=float)
    target_data = np.asarray(target_data, dtype=float)

    n_s = source_data.shape[0]
    n_t = target_data.shape[0]
    if not np.isfinite(mu) or mu <= 0:
        raise ValueError("mu must be positive")
    domain = np.r_[np.zeros(n_s), np.ones(n_t)]
    augmented = np.column_stack((np.vstack((source_data, target_data)), domain))
    K = rbf_kernel(augmented, augmented,
                   _bandwidth(source_data, target_data, sigma))
    np.fill_diagonal(K, 1.0)
    # KH K and KH Kd H K, with Kd given by equality of the two domains.
    # The centered binary domain indicators are negatives of each other.
    KH = K - K.mean(axis=1, keepdims=True)
    direction = KH @ domain
    objective = mu * (KH @ KH.T) + (2 if maximize else -2) * np.outer(direction, direction)
    W = _orient_columns(_leading_vectors(objective, k))
    Z = K @ W
    return {
        "weighted_source_data": Z[:n_s],
        "target_data": Z[n_s:],
        "eigenvalue": W,
    }
