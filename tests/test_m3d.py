"""Tests for M3D."""

import numpy as np
import pytest
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

from da4bci.methods.m3d import domain_adaptation_m3d


def _few_trials(n_s, n_t, seed=0, p=50):
    """Two separated classes in many features, with a mean shift in the target."""
    rng = np.random.default_rng(seed)
    labels, truth = np.arange(n_s) % 2, np.arange(n_t) % 2
    src, tgt = rng.normal(size=(n_s, p)), rng.normal(size=(n_t, p)) + 1
    src[:, :5] += 3 * labels[:, None]
    tgt[:, :5] += 3 * truth[:, None]
    return src, labels, tgt, truth


def _tca(k):
    return {"method": "tca", "control": {"k": k}}


class TestM3D:
    def test_structure(self):
        rng = np.random.RandomState(42)
        src = rng.randn(100, 10)
        tgt = rng.randn(100, 10) + 1
        labels = rng.choice([1, 2, 3], size=100)
        res = domain_adaptation_m3d(src, labels, tgt, l_iter=3, max_dim=10)
        assert isinstance(res, dict)
        assert "weighted_source_data" in res
        assert "target_data" in res

    def test_row_counts(self):
        rng = np.random.RandomState(42)
        n_s, n_t, p = 60, 40, 10
        src = rng.randn(n_s, p)
        tgt = rng.randn(n_t, p) + 1
        labels = rng.choice([1, 2], size=n_s)
        res = domain_adaptation_m3d(src, labels, tgt, l_iter=3, max_dim=8)
        assert res["weighted_source_data"].shape[0] == n_s
        assert res["target_data"].shape[0] == n_t
        assert res["weighted_source_data"].shape[1] == res["target_data"].shape[1]

    def test_different_stages(self):
        rng = np.random.RandomState(42)
        src = rng.randn(80, 8)
        tgt = rng.randn(80, 8) + 1
        labels = rng.choice([1, 2], size=80)

        res1 = domain_adaptation_m3d(
            src, labels, tgt,
            stage1={"method": "tca", "control": {"k": 5, "sigma": 1}},
            stage2={"method": "sa", "control": {"k": 5}},
            l_iter=2, max_dim=8,
        )
        assert np.all(np.isfinite(res1["weighted_source_data"]))

        res2 = domain_adaptation_m3d(
            src, labels, tgt,
            stage1={"method": "sa", "control": {"k": 5}},
            stage2={"method": "sa", "control": {"k": 5}},
            l_iter=2, max_dim=8,
        )
        assert np.all(np.isfinite(res2["weighted_source_data"]))

    def test_deterministic(self):
        def run():
            rng = np.random.RandomState(123)
            src = rng.randn(80, 8)
            tgt = rng.randn(80, 8) + 1
            labels = rng.choice([1, 2, 3], size=80)
            return domain_adaptation_m3d(src, labels, tgt, l_iter=3, max_dim=8)
        r1 = run()
        r2 = run()
        np.testing.assert_allclose(r1["weighted_source_data"],
                                   r2["weighted_source_data"], atol=1e-10)

    def test_reference(self):
        rng = np.random.RandomState(2024)
        src = rng.randn(50, 8)
        tgt = rng.randn(50, 8) + 1
        labels = rng.choice([1, 2], size=50)
        res = domain_adaptation_m3d(src, labels, tgt, l_iter=3, max_dim=6)
        assert np.all(np.isfinite(res["weighted_source_data"]))
        assert np.all(np.isfinite(res["target_data"]))
        assert res["weighted_source_data"].shape[0] == 50

    def test_stage2_keeps_every_stage1_component(self):
        rng = np.random.default_rng(6)
        src, tgt = rng.normal(size=(60, 20)), rng.normal(size=(50, 20)) + 1
        labels = np.arange(60) % 2

        def run(**stage2):
            res = domain_adaptation_m3d(
                src, labels, tgt, l_iter=2,
                stage1={"method": "tca", "control": {"k": 12}}, **stage2)
            return np.vstack((res["weighted_source_data"], res["target_data"]))

        default = run()
        for control in ({}, {"k": None}, {"k": 12}):
            np.testing.assert_array_equal(run(stage2={"method": "sa", "control": control}), default)
        np.testing.assert_array_equal(run(stage2={"method": "sa"}), default)
        # A requested k still limits the second stage.
        limited = run(stage2={"method": "sa", "control": {"k": 10}})
        assert np.max(np.abs(limited - default)) > 1e-3

    @pytest.mark.parametrize("n_s, n_t", [(80, 10), (10, 80), (80, 2)])
    def test_default_stage1_fits_the_smaller_domain(self, n_s, n_t):
        src, labels, tgt, _ = _few_trials(n_s, n_t)
        k = min(n_s, n_t) - 1
        default = domain_adaptation_m3d(src, labels, tgt)
        explicit = domain_adaptation_m3d(src, labels, tgt, stage1=_tca(k))
        assert default["target_data"].shape == (n_t, k)
        for key, value in explicit.items():
            np.testing.assert_array_equal(default[key], value)

    def test_stage1_limit_applies_only_to_the_sa_default(self):
        src, labels, tgt, _ = _few_trials(80, 10)
        # A requested k is kept, and CORAL has no such limit.
        fits = [
            domain_adaptation_m3d(src, labels, tgt, stage1=_tca(20)),
            domain_adaptation_m3d(src, labels, tgt, max_dim=20,
                                  stage2={"method": "coral", "control": {}}),
        ]
        for fit in fits:
            assert fit["target_data"].shape == (10, 20)
        # With more than max_dim trials in each domain, max_dim is the limit.
        src, labels, tgt, _ = _few_trials(80, 31)
        assert domain_adaptation_m3d(src, labels, tgt)["target_data"].shape == (31, 30)

    @pytest.mark.parametrize("n_t", [10, 20])
    def test_few_target_trials_keep_class_information(self, n_t):
        accuracy = []
        for seed in range(10):
            src, labels, tgt, truth = _few_trials(80, n_t, seed)
            fit = domain_adaptation_m3d(src, labels, tgt)
            model = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")
            model.fit(fit["weighted_source_data"], labels)
            accuracy.append(model.score(fit["target_data"], truth))
        assert np.mean(accuracy) > 0.9  # 30 components stay near 0.5
