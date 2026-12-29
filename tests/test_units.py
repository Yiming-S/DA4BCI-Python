"""EEG readers return volts, so variances near 1e-10 must give the same result as microvolts."""

import numpy as np
import pytest

import da4bci as d


@pytest.fixture
def pair():
    rng = np.random.default_rng(0)
    x = 10 * rng.normal(size=(200, 6)) @ rng.normal(size=(6, 6)) + 5
    y = 10 * rng.normal(size=(180, 6)) @ rng.normal(size=(6, 6))
    return x, y


@pytest.fixture
def covariances():
    rng = np.random.default_rng(1)
    return [np.cov(10 * rng.normal(size=(300, 4)) @ rng.normal(size=(4, 4)), rowvar=False)
            for _ in range(8)]


# 1e-6 converts microvolts to volts. 1e-12 does the same for power features.
SCALES = [1e-6, 1e-12]


@pytest.mark.parametrize("scale", SCALES)
@pytest.mark.parametrize("method", ["coral", "art", "pt", "rd"])
def test_covariance_methods_do_not_depend_on_the_unit(pair, method, scale):
    x, y = pair
    expected = d.domain_adaptation(x, y, method)["weighted_source_data"]
    actual = d.domain_adaptation(x * scale, y * scale, method)["weighted_source_data"]
    # The default regularization of CORAL is up to twice as strong for small units.
    tolerance = 1e-2 if method == "coral" else 1e-3
    np.testing.assert_allclose(actual / scale, expected, rtol=0,
                               atol=tolerance * np.abs(expected).max())


@pytest.mark.parametrize("scale", SCALES)
def test_riemannian_distance_does_not_depend_on_the_unit(pair, scale):
    x, y = pair
    expected = d.domain_adaptation_riemannian(x, y)["riemannian_distance"]
    actual = d.domain_adaptation_riemannian(x * scale, y * scale)["riemannian_distance"]
    assert actual == pytest.approx(expected, rel=1e-3)


@pytest.mark.parametrize("scale", SCALES)
@pytest.mark.parametrize("metric", ["Mahalanobis", "PAD", "Geodesic"])
def test_scale_free_metrics_do_not_depend_on_the_unit(pair, metric, scale):
    x, y = pair
    expected = d.distance_summary(x, y, include=[metric])[metric]
    actual = d.distance_summary(x * scale, y * scale, include=[metric])[metric]
    assert actual == pytest.approx(expected, rel=1e-6)


def test_riemannian_mean_does_not_depend_on_the_unit(covariances):
    expected = d.riemannian_mean(covariances)
    actual = d.riemannian_mean([c * 1e-12 for c in covariances])
    np.testing.assert_allclose(actual * 1e12, expected, rtol=0,
                               atol=1e-4 * np.abs(expected).max())


@pytest.mark.parametrize("power", [0.5, -0.5, -1, 2])
def test_matrix_power_does_not_depend_on_the_unit(covariances, power):
    a = covariances[0]
    expected = d.matrix_power(a, power)
    actual = d.matrix_power(a * 1e-12, power) * 1e12 ** power
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-3 * np.abs(expected).max())


def test_euclidean_alignment_whitens_volts():
    """One weak channel among correlated ones gives a small eigenvalue."""
    rng = np.random.default_rng(2)
    mix = np.eye(6) + 0.9
    sd = np.array([10, 10, 10, 10, 10, 0.5])[:, None]
    trials = [1e-6 * mix @ (sd * rng.normal(size=(6, 480))) for _ in range(20)]
    aligned = d.euclidean_alignment(trials)
    mean = np.mean([t @ t.T / (t.shape[1] - 1) for t in aligned], axis=0)
    np.testing.assert_allclose(mean, np.eye(6), atol=1e-8)
