"""The default kernel bandwidth follows the scale of the input features."""

import numpy as np
import pytest
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

from da4bci import domain_adaptation, sigma_med


def _domains(seed=0, n=150, p=14):
    """Two classes, with a mean shift and feature gains in the target."""
    rng = np.random.default_rng(seed)
    mix = rng.normal(size=(p, p))
    mean = rng.normal(size=p)
    mean *= 2 / np.linalg.norm(mean)

    def draw():
        labels = rng.integers(0, 2, n)
        return (rng.normal(size=(n, p)) + np.outer(2 * labels - 1, mean)) @ mix, labels

    x, labels = draw()
    y, truth = draw()
    return x, labels, y * np.exp(0.3 * rng.normal(size=p)) + rng.normal(size=p), truth


def _pair(fit):
    return np.vstack((fit["weighted_source_data"], fit["target_data"]))


def _control(method, labels, sigma="default"):
    """Controls for a call that leaves out sigma or sets it."""
    kernel = {} if sigma == "default" else {"sigma": sigma}
    if method != "m3d":
        return kernel
    if sigma == "default":
        return {"source_labels": labels}
    return {"source_labels": labels, "stage1": {"method": "tca", "control": kernel}}


@pytest.mark.parametrize("method", ["tca", "mida", "m3d"])
def test_default_is_the_input_median_distance(method):
    x, labels, y, _ = _domains()
    default = _pair(domain_adaptation(x, y, method, _control(method, labels)))
    for sigma in (None, sigma_med(x, y)):
        fit = domain_adaptation(x, y, method, _control(method, labels, sigma))
        np.testing.assert_allclose(_pair(fit), default, atol=1e-12)
    fixed = _pair(domain_adaptation(x, y, method, _control(method, labels, 1)))
    assert np.max(np.abs(fixed - default)) > 1e-3


# With 50 features, the first stage of M3D keeps more than 10 components.
@pytest.mark.parametrize("method, p", [("tca", 14), ("mida", 14), ("m3d", 14), ("m3d", 50)])
def test_default_keeps_class_information(method, p):
    accuracy = []
    for seed in range(5):
        x, labels, y, truth = _domains(seed, p=p)
        fit = domain_adaptation(x, y, method, _control(method, labels))
        model = LinearDiscriminantAnalysis().fit(fit["weighted_source_data"], labels)
        accuracy.append(model.score(fit["target_data"], truth))
    assert np.mean(accuracy) > 0.8  # a fixed bandwidth of 1 stays near 0.5


@pytest.mark.parametrize("method", ["tca", "m3d"])
def test_default_does_not_depend_on_units(method):
    x, labels, y, _ = _domains()
    control = _control(method, labels)
    original = _pair(domain_adaptation(x, y, method, control))
    for scale in (1e-6, 1e3):
        rescaled = _pair(domain_adaptation(scale * x, scale * y, method, control))
        np.testing.assert_allclose(rescaled, original, atol=1e-7)


@pytest.mark.parametrize("method", ["tca", "mida"])
def test_undefined_default_asks_for_sigma(method):
    same = np.full((6, 3), 0.1)
    with pytest.raises(ValueError, match="sigma"):
        domain_adaptation(same, same, method)
    with pytest.raises(ValueError, match="sigma"):
        domain_adaptation(np.zeros((1, 3)), np.ones((1, 3)), method)
