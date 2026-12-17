"""Numerical contracts shared with test-alignment-contracts.R."""

import numpy as np
import pytest

import da4bci as d


@pytest.fixture
def domains():
    """Distinct means, noncommuting covariances and over 400 rows combined."""
    i = np.arange(1, 490)
    a = ((11 * i) % 31 - 15) / 9
    b = ((i**2 + 5 * i) % 37 - 18) / 7
    z = ((i**3 + i) % 41 - 20) / 10
    x = np.column_stack((2 * a, 1.5 * a + b, 0.7 * b + z))[:251]
    y = np.column_stack((a + 0.5 * b + 0.6, b + 0.8, -1.7 * b + 2 * z - 0.2))[251:]
    return x, y


def test_pt_transports_noncommuting_shrinkage_covariances_and_means(domains):
    x, y = domains
    xc = x - x.mean(axis=0)
    cs = d.LW_covariance(xc)
    ct = d.LW_covariance(y - y.mean(axis=0))
    assert np.linalg.norm(cs @ ct - ct @ cs) > 1

    fit = d.domain_adaptation_pt(x, y)
    m = fit["transformation_matrix"]
    np.testing.assert_allclose(m.T @ cs @ m, ct, atol=1e-10, rtol=1e-10)
    np.testing.assert_allclose(m.T @ m.T, ct @ np.linalg.inv(cs), atol=1e-10, rtol=1e-10)
    aligned = fit["weighted_source_data"]
    np.testing.assert_allclose(aligned, xc @ m + y.mean(axis=0))
    np.testing.assert_allclose(aligned.mean(axis=0), y.mean(axis=0), atol=1e-10, rtol=1e-10)
    np.testing.assert_array_equal(fit["target_data"], y)


def test_rd_reports_regularized_covariance_of_rotated_observations(domains):
    x, y = domains
    ridge = 0.025
    fit = d.domain_adaptation_riemannian(x, y, ridge=ridge)
    rotation = fit["rotation_matrix"]
    eye = np.eye(x.shape[1])
    np.testing.assert_allclose(rotation.T @ rotation, eye, atol=1e-10, rtol=1e-10)
    np.testing.assert_allclose(fit["weighted_source_data"], x @ rotation)
    actual = np.cov(fit["weighted_source_data"], rowvar=False) + ridge * eye
    np.testing.assert_allclose(fit["cov_source_aligned"], actual, atol=1e-10, rtol=1e-10)


@pytest.mark.parametrize("key", ["lambda", "lam"])
def test_coral_dispatch_forwards_nondefault_lambda(domains, key):
    x, y = domains
    direct = d.domain_adaptation_coral(x, y, lam=0.8)["weighted_source_data"]
    default = d.domain_adaptation_coral(x, y)["weighted_source_data"]
    assert np.max(np.abs(direct - default)) > 0.01
    fit = d.domain_adaptation(x, y, method="coral", control={key: 0.8})
    np.testing.assert_allclose(fit["weighted_source_data"], direct)


def test_coral_dispatch_rejects_conflicting_aliases(domains):
    x, y = domains
    with pytest.raises(ValueError, match="lambda.*lam"):
        d.domain_adaptation(x, y, method="coral", control={"lambda": 0.8, "lam": 0.1})


def test_evaluate_shift_reports_mmd_with_unit_bandwidth_before_and_after(domains):
    x, y = domains[0][:19], domains[1][:15]
    fit = d.domain_adaptation_coral(x, y)
    aligned = fit["weighted_source_data"]
    shift = d.evaluate_shift(x, y, aligned, fit["target_data"])
    row = shift["Metric"].index("MMD")
    for stage, source in (("Before", x), ("After", aligned)):
        mmd2 = d.compute_mmd(source, y, sigma=1)
        metrics = d.distance_summary(source, y, sigma=1, include=["MMD", "MMD2"])
        assert metrics["MMD2"] == pytest.approx(mmd2, abs=1e-10)
        assert metrics["MMD"] == pytest.approx(np.sqrt(max(0, mmd2)), abs=1e-10)
        assert shift[stage][row] == pytest.approx(metrics["MMD"], abs=1e-10)


def test_seeded_bandwidth_and_pad_match_r_and_preserve_global_rng(domains):
    x, y = domains
    state = np.random.get_state()
    sigma = d.sigma_med(x, y, seed=17)
    pad = d.proxy_a_distance(x, y, seed=17)
    metrics = d.distance_summary(x, y, include=["PAD", "MMD2"], pad_seed=17)
    assert d.sigma_med(x, y, seed=17) == sigma
    assert d.proxy_a_distance(x, y, seed=17) == pad
    assert sigma == pytest.approx(4.621262219295589, abs=1e-10)
    assert d.sigma_med(x, y) == pytest.approx(4.665179818999008, abs=1e-10)
    assert pad["err"] == pytest.approx(205 / 489)
    assert pad["pad"] == pytest.approx(2 * (1 - 2 * pad["err"]))
    assert d.proxy_a_distance(x, y)["err"] == pytest.approx(207 / 489)
    assert metrics["PAD"] == pad["pad"]
    expected = d.compute_mmd(x, y, d.sigma_med(x, y, seed=0))
    assert metrics["MMD2"] == pytest.approx(expected, abs=1e-10)
    after = np.random.get_state()
    assert state[0] == after[0] and state[2:] == after[2:]
    np.testing.assert_array_equal(state[1], after[1])


def test_small_principal_angle_and_unequal_transport():
    from da4bci import compute_geodesic, compute_wasserstein
    x = np.arange(-3., 4.)
    a = np.column_stack((x, x * 0))
    b = np.column_stack((x, x * 1e-10))
    assert abs(compute_geodesic(a, b, d=1) - 1e-10) < 1e-14
    assert abs(compute_wasserstein([[0], [10], [20]], [[0], [10]]) - 5) < 1e-12


def test_ot_default_rescales_with_cost_and_honors_explicit_epsilon(domains):
    x, y = domains
    x, y = x[:35], y[:27]
    a = d.domain_adaptation(x, y, "ot")
    b = d.domain_adaptation_ot(10*x, 10*y)
    assert a["converged"] and b["converged"]
    np.testing.assert_allclose(b["epsilon"], a["epsilon"] * 100)
    np.testing.assert_allclose(b["ot_plan"], a["ot_plan"], atol=1e-12)
    fixed = d.domain_adaptation_ot(x, y, eps=a["epsilon"])
    np.testing.assert_allclose(fixed["ot_plan"], a["ot_plan"], atol=1e-12)
    with pytest.raises(ValueError, match="maxit"):
        d.domain_adaptation_ot(x, y, maxit=0)


def test_m3d_zeroes_null_components_without_dropping_columns(domains):
    x, y = domains
    result = d.domain_adaptation_m3d(
        x[:40], np.arange(40) % 2, y[:30],
        stage1=dict(method="tca", control=dict(k=3, sigma=3)),
        stage2=dict(method="sa", control=dict(k=3, dim_subspace=9)))
    z = np.vstack((result["weighted_source_data"], result["target_data"]))
    assert z.shape == (70, 9)
    np.testing.assert_array_equal(z[:, 6:], 0)
