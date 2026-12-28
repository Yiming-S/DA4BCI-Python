"""Tests for RD (Riemannian)."""

import numpy as np
from da4bci.methods.riemannian import domain_adaptation_riemannian


class TestRD:
    def test_structure(self, src_tgt_large_42):
        src, tgt = src_tgt_large_42
        res = domain_adaptation_riemannian(src, tgt)
        assert isinstance(res, dict)
        for key in ["weighted_source_data", "target_data", "rotation_matrix",
                     "cov_source_aligned", "riemannian_distance"]:
            assert key in res

    def test_preserves_dimensions(self):
        rng = np.random.RandomState(42)
        src = rng.randn(40, 5)
        tgt = rng.randn(30, 5) * 2
        res = domain_adaptation_riemannian(src, tgt)
        assert res["weighted_source_data"].shape == (40, 5)
        assert res["target_data"].shape == (30, 5)
        assert res["rotation_matrix"].shape == (5, 5)

    def test_target_unchanged(self, src_tgt_large_42):
        src, tgt = src_tgt_large_42
        res = domain_adaptation_riemannian(src, tgt)
        np.testing.assert_array_equal(res["target_data"], tgt)

    def test_rotation_orthogonal(self, src_tgt_large_42):
        src, tgt = src_tgt_large_42
        res = domain_adaptation_riemannian(src, tgt)
        R = res["rotation_matrix"]
        np.testing.assert_allclose(R.T @ R, np.eye(5), atol=1e-8)

    def test_distance_non_negative(self, src_tgt_large_42):
        src, tgt = src_tgt_large_42
        res = domain_adaptation_riemannian(src, tgt)
        assert res["riemannian_distance"] >= 0

    def test_distance_zero_identical(self):
        rng = np.random.RandomState(42)
        data = rng.randn(40, 5)
        res = domain_adaptation_riemannian(data, data)
        assert abs(res["riemannian_distance"]) < 1e-6

    def test_deterministic(self):
        def run():
            rng = np.random.RandomState(123)
            s = rng.randn(40, 5)
            t = rng.randn(40, 5) * 2
            return domain_adaptation_riemannian(s, t)
        r1 = run()
        r2 = run()
        np.testing.assert_array_equal(r1["weighted_source_data"], r2["weighted_source_data"])

    def test_reference(self):
        rng = np.random.RandomState(2024)
        src = rng.randn(10, 5)
        tgt = rng.randn(10, 5) * 2 + 1
        res = domain_adaptation_riemannian(src, tgt)
        assert np.all(np.isfinite(res["weighted_source_data"]))
        assert np.isfinite(res["riemannian_distance"])

    def test_small_change_gives_small_rotation(self):
        """Near-tied loadings must not reflect an axis between the domains."""
        rng = np.random.default_rng(0)
        z = rng.normal(size=(200, 2))
        z -= z.mean(axis=0)
        z = z @ np.linalg.inv(np.linalg.cholesky(np.cov(z.T)).T) * [3.0, 1.0]

        def turn(degrees):
            a = np.deg2rad(degrees)
            return np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]])

        # The leading axes sit on either side of the -45 degree diagonal,
        # so the entry with the largest magnitude differs between domains.
        res = domain_adaptation_riemannian(z @ turn(-44), z @ turn(-46))
        np.testing.assert_allclose(res["rotation_matrix"], turn(-2), atol=1e-10)

    def test_signs_pair_axes_without_reflecting_them(self):
        rng = np.random.default_rng(1)
        for _ in range(20):
            src = rng.normal(size=(60, 5)) @ rng.normal(size=(5, 5))
            tgt = rng.normal(size=(60, 5)) @ rng.normal(size=(5, 5))
            res = domain_adaptation_riemannian(src, tgt)
            R = res["rotation_matrix"]
            axes = np.linalg.eigh(np.cov(src.T))[1]
            # Each source axis and its image under R form an acute angle.
            assert np.sum(axes * (R.T @ axes), axis=0).min() > -1e-10
            # R still carries the source eigenvectors to those of the target.
            target_axes = np.linalg.eigh(np.cov(tgt.T))[1]
            np.testing.assert_allclose(np.abs(target_axes.T @ R.T @ axes),
                                       np.eye(5), atol=1e-7)

    def test_column_order_does_not_change_the_alignment(self):
        rng = np.random.default_rng(2)
        src = rng.normal(size=(60, 5)) @ rng.normal(size=(5, 5))
        tgt = rng.normal(size=(50, 5)) @ rng.normal(size=(5, 5))
        order = np.array([3, 0, 4, 1, 2])
        aligned = domain_adaptation_riemannian(src, tgt)["weighted_source_data"]
        reordered = domain_adaptation_riemannian(src[:, order], tgt[:, order])
        np.testing.assert_allclose(reordered["weighted_source_data"],
                                   aligned[:, order], atol=1e-8)
