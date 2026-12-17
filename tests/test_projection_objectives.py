"""Validate the projection objectives directly, independent of eigensolver signs."""

import numpy as np
import pytest
from scipy.linalg import eigh

from da4bci import (domain_adaptation_m3d, domain_adaptation_mida,
                    domain_adaptation_sa, domain_adaptation_tca, rbf_kernel)


@pytest.fixture
def pair():
    rng = np.random.default_rng(57)
    return rng.normal(size=(17, 4)), rng.normal(size=(11, 4)) + 0.7


def test_sa_uses_sample_standard_deviations(pair):
    x, y = pair
    fit = domain_adaptation_sa(x, y, k=4)
    for data, result in [(x, fit["weighted_source_data"]), (y, fit["target_data"])]:
        scaled = (data - data.mean(0)) / data.std(0, ddof=1)
        np.testing.assert_allclose(result @ result.T, scaled @ scaled.T, atol=1e-11)


def test_tca_solves_the_original_generalized_eigenproblem(pair):
    x, y = pair
    both = np.vstack(pair)
    n = len(both)
    K = rbf_kernel(both, both, 2)
    H = np.eye(n) - 1 / n
    d = np.r_[np.full(len(x), 1 / len(x)), np.full(len(y), -1 / len(y))]
    A = 0.01 * np.eye(n) + np.outer(K @ d, K @ d)
    B = K @ H @ K
    W = domain_adaptation_tca(x, y, k=3, sigma=2, mu=0.01)["eigenvalue"]
    values = eigh(B, A, eigvals_only=True)[-3:][::-1]
    np.testing.assert_allclose(W.T @ B @ W, np.eye(3), atol=1e-10)
    np.testing.assert_allclose(B @ W, (A @ W) * values, atol=1e-10)


@pytest.mark.parametrize("maximize", [False, True])
def test_mida_optimizes_orthogonal_projection(pair, maximize):
    x, y = pair
    labels = np.r_[np.zeros(len(x)), np.ones(len(y))]
    augmented = np.column_stack((np.vstack(pair), labels))
    K = rbf_kernel(augmented, augmented, 2)
    H = np.eye(len(labels)) - 1 / len(labels)
    D = np.equal.outer(labels, labels).astype(float)
    sign = 1 if maximize else -1
    objective = K @ (0.1 * H + sign * H @ D @ H) @ K
    W = domain_adaptation_mida(x, y, k=3, sigma=2, maximize=maximize)["eigenvalue"]
    np.testing.assert_allclose(W.T @ W, np.eye(3), atol=1e-10)
    values = np.linalg.eigvalsh(objective)[-3:][::-1]
    np.testing.assert_allclose(objective @ W, W * values, atol=1e-10)


def test_single_component_is_a_matrix_through_m3d(pair):
    x, y = pair
    labels = np.arange(len(x)) % 2
    fit = domain_adaptation_m3d(x, labels, y, stage1={"method": "tca", "control": {"k": 1}})
    assert fit["weighted_source_data"].shape == (len(x), 1)
    assert fit["target_data"].shape == (len(y), 1)
    with pytest.raises(ValueError, match="source_labels"):
        domain_adaptation_m3d(x, labels[:3], y)
