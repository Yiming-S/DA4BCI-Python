"""Regression tests for small distances, including the README data after SA."""

import numpy as np
from da4bci import compute_distance_matrix, compute_energy, domain_adaptation


def test_close_pairs_keep_real_displacements_even_off_diagonal():
    x = np.array([[1e8, -1e8], [3., 4.]])
    y = x[::-1].copy()
    y[:, 0] += [1.e-12, 1.e-5]
    expected = np.linalg.norm(x[:, None] - y[None, :], axis=-1)
    actual = compute_distance_matrix(x, y)
    np.testing.assert_allclose(actual, expected, atol=0, rtol=1e-14)
    assert actual[0, 1] > 0 and actual[1, 0] > 0
    assert compute_energy(x[:1], y[1:]) > 0


def test_readme_sa_energy_and_dimensions():
    x = np.array([[1, 2, 3], [2, 0, 1], [3, 2, 0], [2, 4, 1],
                  [0, 2, 3], [1, 1, 4]], dtype=float)
    x -= x.mean(0)
    for k in (3, 2):
        fit = domain_adaptation(x, x * [2, 0.5, 1.5], "sa", {"k": k})
        a, b = fit["weighted_source_data"], fit["target_data"]
        assert a.shape == b.shape == (6, k)
        assert np.max(abs(a-b)) < 1e-12
        assert compute_energy(a, b) < 1e-7
