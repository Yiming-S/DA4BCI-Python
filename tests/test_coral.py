"""Tests for CORAL."""

import numpy as np
import pytest
from scipy.linalg import sqrtm
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

from da4bci import domain_adaptation
from da4bci.methods.coral import domain_adaptation_coral


class TestCORAL:
    def test_structure(self, src_tgt_large_42):
        src, tgt = src_tgt_large_42
        res = domain_adaptation_coral(src, tgt, lam=1e-5)
        assert isinstance(res, dict)
        assert set(res.keys()) == {"weighted_source_data", "target_data"}

    def test_preserves_dimensions(self):
        rng = np.random.RandomState(42)
        src = rng.randn(40, 5)
        tgt = rng.randn(30, 5) + 2
        res = domain_adaptation_coral(src, tgt)
        assert res["weighted_source_data"].shape == (40, 5)
        assert res["target_data"].shape == (30, 5)

    def test_target_unchanged(self, src_tgt_large_42):
        src, tgt = src_tgt_large_42
        res = domain_adaptation_coral(src, tgt)
        np.testing.assert_array_equal(res["target_data"], tgt)

    def test_aligns_covariance(self):
        rng = np.random.RandomState(42)
        n, p = 200, 5
        src = rng.randn(n, p)
        L = rng.randn(p, p)
        tgt = rng.randn(n, p) @ L
        res = domain_adaptation_coral(src, tgt, lam=1e-5)
        cov_before = np.cov(src, rowvar=False)
        cov_after = np.cov(res["weighted_source_data"], rowvar=False)
        cov_tgt = np.cov(tgt, rowvar=False)
        dist_before = np.linalg.norm(cov_before - cov_tgt, "fro")
        dist_after = np.linalg.norm(cov_after - cov_tgt, "fro")
        assert dist_after < dist_before

    def test_deterministic(self):
        def run():
            rng = np.random.RandomState(123)
            s = rng.randn(40, 5)
            t = rng.randn(40, 5) * 2
            return domain_adaptation_coral(s, t, lam=1e-5)
        r1 = run()
        r2 = run()
        np.testing.assert_array_equal(r1["weighted_source_data"], r2["weighted_source_data"])

    def test_reference(self):
        rng = np.random.RandomState(2024)
        src = rng.randn(10, 5)
        tgt = rng.randn(10, 5) * 2 + 1
        res = domain_adaptation_coral(src, tgt, lam=1e-5)
        assert np.all(np.isfinite(res["weighted_source_data"]))
        assert res["weighted_source_data"].shape == (10, 5)

    def test_identical_domains_are_unchanged(self):
        rng = np.random.default_rng(0)
        x = rng.normal(size=(60, 6)) @ rng.normal(size=(6, 6)) + 2
        aligned = domain_adaptation_coral(x, x)["weighted_source_data"]
        np.testing.assert_allclose(aligned, x, atol=1e-10)

    def test_column_order_does_not_change_the_alignment(self):
        rng = np.random.default_rng(1)
        x = rng.normal(size=(60, 6)) @ rng.normal(size=(6, 6))
        y = rng.normal(size=(50, 6)) @ rng.normal(size=(6, 6))
        order = np.array([3, 0, 5, 1, 4, 2])
        aligned = domain_adaptation_coral(x, y)["weighted_source_data"]
        reordered = domain_adaptation_coral(x[:, order], y[:, order])
        np.testing.assert_allclose(reordered["weighted_source_data"],
                                   aligned[:, order], atol=1e-10)

    def test_uses_symmetric_square_roots(self):
        """Sun et al. (2016): Cs^(-1/2) Ct^(1/2). Matching covariances alone
        also accepts maps that rotate the classes."""
        rng = np.random.default_rng(2)
        x = rng.normal(size=(80, 4)) @ rng.normal(size=(4, 4))
        y = rng.normal(size=(70, 4)) @ rng.normal(size=(4, 4))
        lam = 1e-5

        def regularized(z):
            c = np.cov(z, rowvar=False) + lam * np.eye(4)
            return c + lam * np.diag(np.diag(c))

        root = np.linalg.inv(sqrtm(regularized(x))) @ sqrtm(regularized(y))
        aligned = domain_adaptation_coral(x, y, lam=lam)["weighted_source_data"]
        np.testing.assert_allclose(aligned, (x - x.mean(0)) @ root + y.mean(0), atol=1e-9)
        # Without centering this is the map of versions up to 0.3.0.
        aligned = domain_adaptation_coral(x, y, lam=lam, center=False)["weighted_source_data"]
        np.testing.assert_allclose(aligned, x @ root, atol=1e-9)

    def test_matches_the_target_mean(self):
        """Mapping uncentered features multiplies their mean by the covariance
        map, which can move the domains further apart."""
        rng = np.random.default_rng(5)
        x = rng.normal(size=(60, 6)) @ rng.normal(size=(6, 6)) + 5
        y = rng.normal(size=(50, 6)) @ rng.normal(size=(6, 6)) + 5
        gap = np.linalg.norm(x.mean(0) - y.mean(0))
        aligned = domain_adaptation(x, y, "coral")["weighted_source_data"]
        np.testing.assert_allclose(aligned.mean(0), y.mean(0), atol=1e-10)
        raw = domain_adaptation(x, y, "coral", {"center": False})["weighted_source_data"]
        assert np.linalg.norm(raw.mean(0) - y.mean(0)) > gap
        np.testing.assert_allclose(np.cov(raw.T), np.cov(aligned.T), atol=1e-8)

    def test_no_shift_keeps_class_information(self):
        accuracy = {"none": [], "coral": []}
        for seed in range(5):
            x, labels, y, truth = _two_classes(seed)
            aligned = domain_adaptation_coral(x, y)["weighted_source_data"]
            for name, a in (("none", x), ("coral", aligned)):
                model = LinearDiscriminantAnalysis().fit(a, labels)
                accuracy[name].append(model.score(y, truth))
        assert np.mean(accuracy["none"]) > 0.9
        assert np.mean(accuracy["coral"]) > np.mean(accuracy["none"]) - 0.02

    def test_rank_deficient_covariances(self):
        rng = np.random.default_rng(3)
        x, y = rng.normal(size=(5, 8)), 2 * rng.normal(size=(6, 8))
        for lam in (1e-5, 0):
            aligned = domain_adaptation_coral(x, y, lam=lam)["weighted_source_data"]
            assert np.isfinite(aligned).all()

    def test_missing_values_raise(self):
        x = np.random.default_rng(4).normal(size=(20, 3))
        bad = x.copy()
        bad[0, 0] = np.nan
        for a, b in ((bad, x), (x, bad)):
            with pytest.raises((ValueError, np.linalg.LinAlgError)):
                domain_adaptation_coral(a, b)


def _two_classes(seed, n=200, p=8):
    """Source and target drawn from one two-class distribution."""
    rng = np.random.default_rng(seed)
    mix = rng.normal(size=(p, p))
    mean = rng.normal(size=p)
    mean *= 1.5 / np.linalg.norm(mean)

    def draw():
        labels = rng.integers(0, 2, n)
        return (rng.normal(size=(n, p)) + np.outer(2 * labels - 1, mean)) @ mix, labels

    return (*draw(), *draw())
