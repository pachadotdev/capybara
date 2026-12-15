import numpy as np
import pandas as pd
import pytest
from scipy import stats

from capybara import feglm, felm, fepoisson, fepoisson_asymmetric


def test_weighted_felm_against_dummy_variable_regression():
    rng = np.random.default_rng(42)
    n = 120
    group = np.arange(n) % 8
    time = np.arange(n) // 8 % 3
    x = rng.normal(size=n)
    weights = rng.uniform(0.5, 2, n)
    y = 1.7 * x + group / 3 + time / 2 + rng.normal(size=n) * 0.1
    data = pd.DataFrame(dict(y=y, x=x, group=group, time=time, weights=weights))
    result = felm("y ~ x | group + time", data, weights="weights")
    design = np.column_stack((x, pd.get_dummies(group, dtype=float),
                              pd.get_dummies(time, dtype=float).iloc[:, 1:]))
    expected = np.linalg.lstsq(design * np.sqrt(weights[:, None]),
                               y * np.sqrt(weights), rcond=None)[0]
    np.testing.assert_allclose(result.coefficients["x"], expected[0], rtol=1e-6)
    np.testing.assert_allclose(result.fitted_values, design @ expected, atol=1e-5)
    assert result.nobs == n and result.converged


def test_poisson_offset_and_feglm_equivalence():
    rng = np.random.default_rng(7)
    n = 150
    x = rng.normal(size=n)
    group = np.arange(n) % 5
    offset = rng.uniform(-0.2, 0.2, n)
    y = np.exp(0.4 * x + group / 8 + offset)
    data = pd.DataFrame(dict(y=y, x=x, group=group, offset=offset))
    fit = fepoisson("y ~ x | group", data, offset="offset", dev_tol=1e-10)
    glm = feglm("y ~ x | group", data, family="poisson",
                offset=offset, dev_tol=1e-10)
    np.testing.assert_allclose(fit.coefficients["x"], 0.4, atol=1e-5)
    np.testing.assert_allclose(fit.fitted_values, y, atol=1e-5)
    np.testing.assert_allclose(fit.coefficients, glm.coefficients)
    assert fit.converged


def test_asymmetric_poisson_symmetric_expectile_matches_standard_fit():
    rng = np.random.default_rng(26)
    x = rng.normal(size=120)
    group = np.arange(120) % 4
    data = pd.DataFrame({
        "x": x, "group": group,
        "y": rng.poisson(np.exp(.4 * x + group / 8)),
    })
    standard = fepoisson("y ~ x | group", data)
    asymmetric = fepoisson_asymmetric(
        "y ~ x | group", data, expectile=.5)
    np.testing.assert_allclose(asymmetric.coefficients, standard.coefficients)
    np.testing.assert_allclose(asymmetric.fitted_values, standard.fitted_values)
    assert asymmetric.outer_converged
    assert asymmetric.outer_iterations == 1
    assert asymmetric.expectile == .5


def test_asymmetric_poisson_reweights_and_reports_diagnostics():
    rng = np.random.default_rng(27)
    x = rng.normal(size=100)
    data = pd.DataFrame({"x": x, "y": rng.poisson(np.exp(.3 + .5*x))},
                        index=np.arange(100) % 50)
    data.iloc[4, data.columns.get_loc("x")] = np.nan
    fit = fepoisson_asymmetric(
        "y ~ x", data, expectile=.2, expectile_iter_max=100)
    standard = fepoisson("y ~ x", data)
    assert fit.converged and fit.outer_converged
    assert fit.outer_iterations <= 100
    assert fit.appml_weights.index.equals(fit.fitted_values.index)
    assert set(fit.appml_weights.unique()) == {.2, .8}
    assert not np.allclose(fit.coefficients, standard.coefficients)
    assert 0 <= fit.negative_residuals_share <= 1
    with pytest.raises(ValueError, match="expectile"):
        fepoisson_asymmetric("y ~ x", data)
    with pytest.raises(ValueError, match="expectile"):
        fepoisson_asymmetric("y ~ x", data, expectile="0.2")


def test_no_fixed_effect_intercept_and_gaussian():
    x = np.arange(20, dtype=float)
    data = pd.DataFrame({"x": x, "y": 2 + 3 * x})
    for estimator in (felm, feglm):
        fit = estimator("y ~ x", data)
        np.testing.assert_allclose(fit.coefficients, [2, 3], atol=1e-7)
        np.testing.assert_allclose(fit.fitted_values, data.y, atol=1e-7)
    np.testing.assert_allclose(felm("y ~ x - 1", data).coefficients,
                               [np.dot(x, data.y) / np.dot(x, x)])


def test_missing_values_preserve_index_and_weights_alignment():
    data = pd.DataFrame({"y": [1., 3., 5., 7., 9., 11.],
                         "x": [0., 1., 2., np.nan, 4., 5.],
                         "g": ["a", "a", "b", "b", None, "b"],
                         "w": [1., 1., 1., 1., 1., np.nan]},
                        index=["a", "a", "b", "c", "d", "e"])
    fit = felm("y ~ x | g", data, weights="w")
    assert fit.nobs == 3
    assert fit.fitted_values.index.tolist() == ["a", "a", "b"]
    np.testing.assert_allclose(fit.coefficients["x"], 2)


def test_collinear_glm_returns_labelled_nan():
    rng = np.random.default_rng(3)
    x = rng.normal(size=80)
    data = pd.DataFrame({"x": x, "twox": 2 * x,
                         "y": np.exp(0.3 + 0.2 * x)})
    fit = fepoisson("y ~ x + twox", data)
    assert fit.coef_table.loc["twox"].isna().all()
    assert fit.vcov.loc["twox"].isna().all()
    assert np.isfinite(fit.coefficients["x"])


def test_poisson_separation_reports_original_index():
    rng = np.random.default_rng(4)
    x = rng.normal(size=60)
    group = np.repeat(["zero", "positive"], 30)
    y = np.r_[np.zeros(30), np.exp(1 + .2 * x[30:])]
    data = pd.DataFrame(dict(x=x, y=y, group=group), index=np.arange(100, 160))
    fit = fepoisson("y ~ x | group", data)
    assert fit.nobs == 30
    assert fit.separated.tolist() == list(range(100, 130))
    assert fit.fitted_values.iloc[:30].isna().all()
    np.testing.assert_allclose(fit.coefficients["x"], .2, atol=1e-4)


@pytest.mark.parametrize("kwargs", [
    {"weights": [1, 2]}, {"weights": [-1] * 5}, {"iter_max": 0},
    {"family": "binomial"}, {"center_tol": float("nan")},
])
def test_invalid_inputs(kwargs):
    data = pd.DataFrame({"x": range(5), "y": range(5)})
    with pytest.raises(ValueError):
        feglm("y ~ x", data, **kwargs)


def test_felm_finite_sample_inference_and_confidence_interval():
    rng = np.random.default_rng(42)
    x = rng.normal(size=16)
    data = pd.DataFrame({"x": x, "y": 2 + 0.4 * x + rng.normal(size=16)})
    fit = felm("y ~ x", data)
    expected = 2 * stats.t.sf(abs(fit.coef_table.loc["x", "statistic"]), 14)
    assert fit.coef_table.loc["x", "p_value"] == pytest.approx(expected)
    assert fit.coef_table.loc["x", "p_value"] > 2 * stats.norm.sf(
        abs(fit.coef_table.loc["x", "statistic"]))
    assert fit.confint().loc["x", "lower"] == pytest.approx(
        fit.coefficients["x"] - stats.norm.ppf(.975) * fit.coef_table.loc["x", "std_error"])


@pytest.mark.parametrize("estimator", [felm, feglm, fepoisson])
def test_prediction_with_fixed_effects_collinearity_and_missing(estimator):
    rng = np.random.default_rng(5)
    x = rng.normal(size=80)
    g = np.arange(80) % 4
    eta = .3 * x + g / 5 + 1
    y = np.exp(eta) if estimator is fepoisson else eta + rng.normal(size=80) * .1
    data = pd.DataFrame({"x": x, "twox": 2*x, "g": g, "y": y})
    model = estimator("y ~ x + twox | g", data)
    predicted = model.predict(data)
    np.testing.assert_allclose(predicted, model.fitted_values, atol=1e-4)
    assert model.fixed_effects["g"].size == 4
    data.loc[0, "x"] = np.nan
    assert np.isnan(model.predict(data).iloc[0])
    assert model.predict().index.equals(model.fitted_values.index)
    if estimator is fepoisson:
        np.testing.assert_allclose(np.exp(model.predict(data, type="link")[1:]),
                                   model.predict(data)[1:])


def test_offset_prediction_requires_new_array_offset():
    x = np.arange(20, dtype=float) / 20
    offset = np.sin(x)
    data = pd.DataFrame({"x": x, "y": np.exp(1 + .3*x + offset)})
    model = fepoisson("y ~ x", data, offset=offset)
    with pytest.raises(ValueError, match="supply offset"):
        model.predict(data)
    np.testing.assert_allclose(model.predict(data, offset=offset),
                               model.fitted_values, atol=1e-5)


def test_clustered_inference_and_validation():
    rng = np.random.default_rng(11)
    x = rng.normal(size=100)
    group = np.arange(100) % 5
    data = pd.DataFrame({"x": x, "y": x + rng.normal(size=100), "group": group})
    iid = felm("y ~ x", data, vcov="iid")
    clustered = felm("y ~ x | 0 | group", data)
    np.testing.assert_allclose(iid.coefficients, clustered.coefficients)
    assert not np.allclose(iid.vcov, clustered.vcov)
    with pytest.warns(RuntimeWarning, match="R currently uses clustered"):
        r_iid = felm("y ~ x | 0 | group", data, vcov="iid")
    np.testing.assert_allclose(r_iid.vcov, clustered.vcov)
    with pytest.raises(ValueError, match="cluster"):
        felm("y ~ x", data, vcov="cluster")


def test_clustered_formula_retains_fixed_effects():
    rng = np.random.default_rng(18)
    x = rng.normal(size=80)
    g = np.arange(80) % 4
    cluster = np.arange(80) % 5
    data = pd.DataFrame({"x": x, "y": 2*x + g + rng.normal(size=80),
                         "g": g, "cluster": cluster})
    model = felm("y ~ x | g | cluster", data)
    plain = felm("y ~ x | g", data)
    np.testing.assert_allclose(model.coefficients, plain.coefficients)
    assert list(model.coefficients.index) == ["x"]
    np.testing.assert_allclose(model.predict(data), model.fitted_values, atol=1e-4)


def test_zero_weights_are_accepted():
    data = pd.DataFrame({"x": np.arange(8.), "y": np.arange(8.) * 2 + 1,
                         "w": [0., 1., 1., 1., 1., 1., 1., 1.]})
    np.testing.assert_allclose(felm("y ~ x", data, weights="w").coefficients,
                               [1, 2], atol=1e-7)
    data["w"] = 0.
    with pytest.raises(ValueError, match="at least one positive"):
        felm("y ~ x", data, weights="w")


@pytest.mark.parametrize("estimator", [felm, fepoisson])
def test_fixed_effects_stable_under_tiny_input_noise(estimator):
    rng = np.random.default_rng(42)
    x = rng.normal(size=80)
    group = np.arange(80) % 4
    y = np.exp(.3*x + group / 5 + 1)
    data = pd.DataFrame({"x": x, "y": y, "g": group})
    a = estimator("y ~ x | g", data)
    data["x"] += np.finfo(float).eps
    b = estimator("y ~ x | g", data)
    np.testing.assert_allclose(a.coefficients, b.coefficients, atol=1e-8)
    np.testing.assert_allclose(a.fixed_effects["g"], b.fixed_effects["g"], atol=1e-8)


def test_nonconverged_fit_does_not_expose_uninitialized_inference():
    rng = np.random.default_rng(4)
    x = rng.normal(size=60)
    group = np.arange(60) % 4
    data = pd.DataFrame({"x": x, "y": np.exp(1 + .6*x + group/4), "g": group})
    with pytest.warns(RuntimeWarning, match="did not converge"):
        fit = fepoisson("y ~ x | g", data, iter_max=1)
    assert fit.coef_table.iloc[:, 1:].isna().all().all()
    assert fit.vcov.isna().all().all()
    with pytest.raises(ValueError, match="fixed effects are unavailable"):
        fit.predict(data)
