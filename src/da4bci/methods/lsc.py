"""Label-shift centering (LSC)."""

import numpy as np
from scipy.special import logsumexp

from da4bci.geometry.spd import LW_covariance

_FOLDS = 5


def _discriminant(X, y, classes):
    """Shrinkage LDA directions (p, classes - 1) and the class means."""
    means = np.array([X[y == k].mean(axis=0) for k in range(classes)])
    cov = LW_covariance(X - means[y])
    cov[np.diag_indices_from(cov)] += 1e-6 * np.trace(cov) / len(cov)
    return np.linalg.solve(cov, (means[1:] - means[0]).T), means


def _clip_eigenvalues(V, floor=1e-3):
    values, vectors = np.linalg.eigh((V + V.T) / 2)
    return (vectors * np.maximum(values, floor)) @ vectors.T


def _fit_mixture(Z, means, V, priors, start, strength, maxit, tol):
    """EM for the mixture sum_k pi_k N(b + c * means_k, V), with 0 <= c <= 1.

    Z has zero mean and unit covariance, and pi has a Dirichlet prior around
    priors. Returns the penalized log-likelihood, pi, c and whether EM converged.
    """
    n = len(Z)
    pi, c, last = start, 1.0, -np.inf
    offset = pi @ means
    for _ in range(maxit):
        diff = Z[:, None, :] - c * means + offset
        precision = np.linalg.inv(V)
        logp = (np.log(pi) - 0.5 * np.einsum("nki,ij,nkj->nk", diff, precision, diff)
                - 0.5 * np.linalg.slogdet(V)[1])
        total = logsumexp(logp, axis=1)
        value = total.sum() + strength * priors @ np.log(pi / priors)
        if abs(value - last) < tol * n:
            return value, pi, c, True
        last = value

        R = np.exp(logp - total[:, None])
        share = R.mean(axis=0)
        pi = (n * share + strength * priors) / (n + strength)
        spread = means - share @ means
        between = np.sum((spread @ precision) * spread, axis=1) @ share
        c = 1.0
        if between > 1e-12:
            c = np.clip(np.sum((Z.T @ R / n).T * (spread @ precision)) / between, 0.0, 1.0)
        offset = c * share @ means
        diff = Z[:, None, :] - c * means + offset
        V = _clip_eigenvalues(np.einsum("nk,nki,nkj->ij", R, diff, diff) / n)
    return value, pi, c, False


def domain_adaptation_lsc(source_data, source_labels, target_data,
                          prior_strength=10, maxit=500, tol=1e-6):
    """LSC: remove each domain's mean, corrected for different class proportions.

    Subtracting the target mean also removes part of the class difference when
    the target has more trials of one class than the source. LSC estimates the
    target class proportions without target labels, by fitting a Gaussian mixture
    to the target trials along the directions that separate the source classes.
    The class means of the mixture keep the arrangement of the source, up to a
    common shift and a common scale. Only the share of the target mean that the
    class proportions do not explain is then removed.

    Both outputs are translations of the inputs, so with two classes a linear
    classifier changes its threshold and not the ranking of the target trials.

    Parameters
    ----------
    source_data : ndarray (n_s, p)
    source_labels : array-like (n_s,)
        At least three trials per class.
    target_data : ndarray (n_t, p)
    prior_strength : float
        Weight, in trials, of the assumption that the target has the class
        proportions of the source. Large values give ordinary centering.
    maxit : int
        Iteration limit for each of the starting points.
    tol : float
        Stop when the log-likelihood per target trial changes by less.

    Returns
    -------
    dict with 'weighted_source_data', 'target_data', 'classes',
         'target_priors' (estimated, in the order of 'classes') and 'converged'.
    """
    Xs = np.asarray(source_data, dtype=float)
    Xt = np.asarray(target_data, dtype=float)
    labels = np.asarray(source_labels)
    if Xs.ndim != 2 or Xt.ndim != 2 or Xs.shape[1] != Xt.shape[1]:
        raise ValueError("Provide two matrices with the same number of features.")
    if labels.ndim != 1 or len(labels) != len(Xs):
        raise ValueError(f"source_labels must have length {len(Xs)}, one label per source row.")
    if not (np.isfinite(Xs).all() and np.isfinite(Xt).all()):
        raise ValueError("source_data and target_data must be finite.")
    if not (prior_strength > 0 and np.isfinite(prior_strength)):
        raise ValueError("prior_strength must be positive and finite.")
    classes, y, counts = np.unique(labels, return_inverse=True, return_counts=True)
    size = len(classes)
    if size < 2:
        raise ValueError("source_labels must contain at least two classes.")
    if counts.min() < 3:
        raise ValueError("LSC needs at least three source trials per class.")

    priors = counts / len(y)
    mean_s, mean_t = Xs.mean(axis=0), Xt.mean(axis=0)
    result = {
        "weighted_source_data": Xs - mean_s,
        "target_data": Xt - mean_t,
        "classes": classes,
        "target_priors": priors,
        "converged": True,
    }

    within = Xs - np.array([Xs[y == k].mean(axis=0) for k in range(size)])[y]
    scale = within.std(axis=0)
    scale[scale <= 1e-12 * np.abs(Xs).max(axis=0)] = 1.0
    A, B = (Xs - mean_s) / scale, (Xt - mean_t) / scale

    # Coordinates in which the source classes have about identity covariance.
    W, means = _discriminant(A, y, size)
    values, vectors = np.linalg.eigh((means[1:] - means[0]) @ W)
    keep = values > 1e-8 * max(values.max(), 0)
    if not keep.any():
        return result
    Q = vectors[:, keep] / np.sqrt(values[keep])

    # Fitted trials exaggerate the class difference, so measure it on held-out ones.
    fold = np.empty(len(y), dtype=int)
    for k in range(size):
        fold[y == k] = np.arange(counts[k]) % min(_FOLDS, counts.min())
    held_out = np.empty((len(y), Q.shape[1]))
    for f in np.unique(fold):
        test = fold == f
        held_out[test] = (A[test] - A[~test].mean(axis=0)) @ _discriminant(A[~test], y[~test], size)[0] @ Q
    fitted = means @ W @ Q
    observed = np.array([held_out[y == k].mean(axis=0) for k in range(size)])
    V = np.cov(held_out - observed[y], rowvar=False, bias=True).reshape(Q.shape[1], -1)
    shrink = np.clip(np.sum(priors[:, None] * fitted * (observed - priors @ observed))
                     / np.sum(priors[:, None] * fitted ** 2), 0.0, 1.0)

    Z = B @ W @ Q
    total = Z.T @ Z / len(Z)
    if shrink == 0 or np.linalg.eigvalsh(total).min() <= 1e-10 * np.trace(V):
        return result
    whiten = np.linalg.inv(np.linalg.cholesky(total)).T
    starts = [priors] + [np.where(np.arange(size) == k, 0.8, 0.2 / (size - 1)) for k in range(size)]
    fits = [_fit_mixture(Z @ whiten, shrink * fitted @ whiten, _clip_eigenvalues(whiten.T @ V @ whiten),
                         priors, start, prior_strength, maxit, tol) for start in starts]
    _, pi, c, converged = max(fits, key=lambda fit: fit[0])

    # The target mean is the common shift plus the class means weighted by pi.
    # Give the second part back, so that only the shift is removed.
    result["target_data"] = Xt - mean_t + c * shrink * (pi @ means) * scale
    result["target_priors"], result["converged"] = pi, converged
    return result
