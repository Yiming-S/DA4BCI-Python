"""Tests for label-shift centering (LSC)."""

import numpy as np
import pytest
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import balanced_accuracy_score

from da4bci import domain_adaptation
from da4bci.methods.lsc import domain_adaptation_lsc


def _domains(counts, seed=0, n_s=60, p=6, distance=2.5, shift=2.0):
    """Balanced source classes; target classes with the given counts and a mean shift."""
    rng = np.random.default_rng(seed)
    classes = len(counts)
    means = distance * np.eye(classes, p) if classes > 2 else distance * np.eye(p)[:1] * [[0], [1]]
    labels, truth = np.repeat(np.arange(classes), n_s), np.repeat(np.arange(classes), counts)
    offset = shift * rng.normal(size=p)
    src = rng.normal(size=(len(labels), p)) + means[labels]
    tgt = rng.normal(size=(len(truth), p)) + means[truth] + offset
    return src, labels, tgt, truth, offset


def _accuracy(a, labels, b, truth):
    model = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto").fit(a, labels)
    return balanced_accuracy_score(truth, model.predict(b))


def _gain(counts, seeds=20, **kwargs):
    """Mean balanced accuracy minus that of ordinary centering."""
    gains = []
    for seed in range(seeds):
        src, labels, tgt, truth, _ = _domains(counts, seed, **kwargs)
        res = domain_adaptation_lsc(src, labels, tgt)
        gains.append(_accuracy(res["weighted_source_data"], labels, res["target_data"], truth)
                     - _accuracy(src - src.mean(0), labels, tgt - tgt.mean(0), truth))
    return np.mean(gains)


class TestAccuracy:
    @pytest.mark.parametrize("counts", [(80, 20), (20, 80)])
    def test_beats_centering_when_target_is_imbalanced(self, counts):
        assert _gain(counts) > 0.03

    def test_three_classes(self):
        assert _gain((90, 15, 15), distance=3.5) > 0.03

    def test_close_to_centering_when_balanced(self):
        assert _gain((50, 50)) > -0.01

    def test_more_features_than_trials(self):
        assert _gain((80, 20), n_s=40, p=120, distance=5) > 0.02


class TestEstimate:
    def test_recovers_shift_and_class_proportions(self):
        src, labels, tgt, _, offset = _domains((400, 100), n_s=300, distance=4)
        res = domain_adaptation_lsc(src, labels, tgt)
        # Both outputs share one origin: the source mean before the shift.
        center = tgt[0] - res["target_data"][0]
        np.testing.assert_allclose(center - src.mean(0), offset, atol=0.25)
        np.testing.assert_allclose(res["target_priors"], [0.8, 0.2], atol=0.03)
        np.testing.assert_array_equal(res["classes"], [0, 1])
        assert res["converged"]

    def test_strong_prior_is_ordinary_centering(self):
        src, labels, tgt, _, _ = _domains((80, 20))
        res = domain_adaptation_lsc(src[20:], labels[20:], tgt, prior_strength=1e12)
        np.testing.assert_allclose(res["target_priors"], [0.4, 0.6], atol=1e-6)
        np.testing.assert_allclose(res["target_data"], tgt - tgt.mean(0), atol=1e-6)

    def test_only_translates(self):
        src, labels, tgt, _, _ = _domains((80, 20))
        before = src.copy(), tgt.copy()
        res = domain_adaptation_lsc(src, labels, tgt)
        np.testing.assert_allclose(res["weighted_source_data"], src - src.mean(0))
        moved = tgt - res["target_data"]
        np.testing.assert_allclose(moved, np.broadcast_to(moved[0], moved.shape))
        np.testing.assert_array_equal(src, before[0])
        np.testing.assert_array_equal(tgt, before[1])

    def test_invariances(self):
        src, labels, tgt, _, _ = _domains((80, 20))
        out = domain_adaptation_lsc(src, labels, tgt)["target_data"]
        scale = 10.0 ** np.arange(-3, 3)
        order = np.random.default_rng(0).permutation(len(tgt))
        names = np.array(["right", "left"])[labels]
        for a, y, b, back in [
            (src, labels, tgt + 100, lambda x: x),
            (src * scale, labels, tgt * scale, lambda x: x / scale),
            (src, names, tgt, lambda x: x),
            (src, labels, tgt[order], lambda x: x[np.argsort(order)]),
        ]:
            np.testing.assert_allclose(back(domain_adaptation_lsc(a, y, b)["target_data"]), out, atol=1e-6)


class TestEdgeCases:
    @pytest.mark.parametrize("rows", [1, 2, 3])
    def test_very_few_target_trials(self, rows):
        src, labels, tgt, _, _ = _domains((80, 20))
        assert np.isfinite(domain_adaptation_lsc(src, labels, tgt[:rows])["target_data"]).all()

    def test_identical_target_trials_are_centered(self):
        src, labels, tgt, _, _ = _domains((80, 20))
        res = domain_adaptation_lsc(src, labels, np.repeat(tgt[:1], 10, axis=0))
        np.testing.assert_allclose(res["target_data"], 0, atol=1e-12)
        np.testing.assert_allclose(res["target_priors"], [0.5, 0.5])

    def test_constant_and_single_feature(self):
        src, labels, tgt, truth, _ = _domains((80, 20))
        src[:, 5] = tgt[:, 5] = 7
        assert np.isfinite(domain_adaptation_lsc(src, labels, tgt)["target_data"]).all()
        three = np.arange(len(src)) % 3
        assert np.isfinite(domain_adaptation_lsc(src[:, :1], three, tgt[:, :1])["target_data"]).all()

    @pytest.mark.parametrize("change, message", [
        (dict(source_labels=np.zeros(120)), "two classes"),
        (dict(source_labels=np.arange(119) % 2), "length"),
        (dict(source_labels=np.r_[np.zeros(118), 1, 1]), "three source trials"),
        (dict(prior_strength=0), "prior_strength"),
        (dict(prior_strength=np.inf), "prior_strength"),
        (dict(target_data=np.ones((5, 1))), "features"),
        (dict(target_data=np.full((5, 6), np.nan)), "finite"),
    ])
    def test_bad_input(self, change, message):
        src, labels, tgt, _, _ = _domains((80, 20))
        with pytest.raises(ValueError, match=message):
            domain_adaptation_lsc(**{**dict(source_data=src, source_labels=labels, target_data=tgt), **change})


class TestDispatcher:
    def test_same_result_and_controls(self):
        src, labels, tgt, _, _ = _domains((80, 20))
        for extra in ({}, {"prior_strength": 40, "maxit": 50, "tol": 1e-4}):
            res = domain_adaptation(src, tgt, "lsc", {"source_labels": labels, **extra})
            direct = domain_adaptation_lsc(src, labels, tgt, **extra)
            np.testing.assert_array_equal(res["target_data"], direct["target_data"])

    def test_needs_labels(self):
        src, _, tgt, _, _ = _domains((80, 20))
        with pytest.raises(ValueError, match="source_labels"):
            domain_adaptation(src, tgt, "lsc")
