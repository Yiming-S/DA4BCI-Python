"""Tests for online recentering."""

import numpy as np
import pytest

import da4bci
from da4bci import exp_map, log_map, recenter_init, recenter_update, riemannian_mean


def _run(xs, **kwargs):
    state, out = recenter_init(**kwargs), []
    for x in xs:
        step = recenter_update(state, x)
        state = step["state"]
        out.append(step)
    return state, out


def _covariances(n, p=4, seed=0, mix=None):
    rng = np.random.default_rng(seed)
    mix = np.eye(p) if mix is None else mix
    x = mix @ rng.normal(size=(n, p, 60))
    return x @ x.transpose(0, 2, 1) / 60


class TestFeatures:
    def test_reference_is_the_running_mean(self):
        x = np.random.default_rng(0).normal(size=(30, 5)) + 3
        state, out = _run(x)
        for i, step in enumerate(out):
            np.testing.assert_allclose(step["output"], x[i] - x[:i + 1].mean(axis=0), atol=1e-12)
            assert step["transform"] is None
        np.testing.assert_allclose(state["reference"], x.mean(axis=0))
        assert state["count"] == 30

    def test_start_counts_as_weight_trials(self):
        x = np.random.default_rng(1).normal(size=(12, 3))
        start = np.array([1.0, 2.0, 3.0])
        state, _ = _run(x, reference=start, weight=4)
        np.testing.assert_allclose(state["reference"], (4 * start + x.sum(axis=0)) / 16)

    def test_rate_follows_a_jump(self):
        x = np.r_[np.zeros((100, 1)), np.ones((40, 1))]
        assert abs(_run(x, rate=0.1)[1][-1]["output"][0]) < 0.02
        assert abs(_run(x)[1][-1]["output"][0]) > 0.5


class TestCovariances:
    def test_moves_along_the_geodesic(self):
        covs = _covariances(8)
        state, out = _run(covs)
        ref = covs[0]
        for i, c in enumerate(covs):
            if i:
                ref = exp_map(ref, log_map(ref, c) / (i + 1))
            w = out[i]["transform"]
            np.testing.assert_allclose(w @ ref @ w, np.eye(4), atol=1e-9)
            np.testing.assert_allclose(out[i]["output"], w @ c @ w, atol=1e-9)
        np.testing.assert_allclose(state["reference"], ref, atol=1e-9)

    def test_ends_near_the_batch_mean(self):
        covs = _covariances(200, mix=np.diag([1.0, 2, 3, 4]))
        state, _ = _run(covs)
        batch = riemannian_mean(list(covs))
        assert np.linalg.norm(log_map(batch, state["reference"])) < 0.05 * np.linalg.norm(batch)

    def test_euclidean_metric_is_online_euclidean_alignment(self):
        rng = np.random.default_rng(2)
        trials = [rng.normal(size=(3, 50)) for _ in range(20)]
        covs = [x @ x.T / 49 for x in trials]
        state, out = _run(covs, metric="euclid")
        np.testing.assert_allclose(state["reference"], np.mean(covs, axis=0))
        batch = da4bci.euclidean_alignment(trials)[-1]
        np.testing.assert_allclose(out[-1]["transform"] @ trials[-1], batch, atol=1e-9)

    def test_removes_a_mixing_difference(self):
        """Recentred eigenvalues do not depend on a linear change of the channels."""
        mix = np.random.default_rng(3).normal(size=(4, 4))
        covs = _covariances(15)
        a, b = _run(covs)[1], _run(mix @ covs @ mix.T)[1]
        for x, y in zip(a, b):
            np.testing.assert_allclose(np.linalg.eigvalsh(x["output"]), np.linalg.eigvalsh(y["output"]), rtol=1e-6)

    @pytest.mark.parametrize("unit", [1e-12, 1e12])
    def test_any_unit(self, unit):
        """EEG in volts has covariances near 1e-12."""
        covs = _covariances(10)
        for x, y in zip(_run(covs)[1], _run(covs * unit)[1]):
            np.testing.assert_allclose(x["output"], y["output"], atol=1e-8)


class TestContract:
    def test_does_not_change_its_inputs(self):
        start, x = np.zeros(3), np.ones(3)
        state = recenter_init(reference=start, weight=1)
        kept = {**state, "reference": state["reference"].copy()}
        recenter_update(state, x)
        np.testing.assert_array_equal(state["reference"], kept["reference"])
        assert state["count"] == kept["count"]
        np.testing.assert_array_equal(start, 0)
        np.testing.assert_array_equal(x, 1)

    @pytest.mark.parametrize("kwargs, message", [
        (dict(weight=2), "reference"),
        (dict(reference=np.zeros(3), weight=0), "weight"),
        (dict(rate=1.5), "rate"),
        (dict(metric="other"), "metric"),
        (dict(reference=-np.eye(2)), "positive definite"),
    ])
    def test_bad_start(self, kwargs, message):
        with pytest.raises(ValueError, match=message):
            recenter_init(**kwargs)

    @pytest.mark.parametrize("x, message", [
        (np.ones(4), "shape"),
        (np.array([1.0, np.nan, 0]), "finite"),
        (np.ones((2, 3)), "shape"),
    ])
    def test_bad_observation(self, x, message):
        with pytest.raises(ValueError, match=message):
            recenter_update(recenter_init(reference=np.zeros(3)), x)

    def test_bad_covariance(self):
        for x, message in ((np.ones((2, 2)), "positive definite"), (np.array([[1.0, 2], [0, 1]]), "symmetric"),
                           (np.ones((2, 3)), "square")):
            with pytest.raises(ValueError, match=message):
                recenter_update(recenter_init(), x)
