import numpy as np
import pandas as pd
import pytest
from scipy import stats

from capybara import (feglm, felm, fepoisson, fepoisson_asymmetric,
                      fenegbin, fepoisson_wild_bootstrap)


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


def test_negative_binomial_fit_reports_dispersion_and_predicts():
    rng = np.random.default_rng(814)
    n = 600
    x = rng.normal(size=n)
    group = np.arange(n) % 6
    mean = np.exp(0.35 + 0.3 * x + group / 10)
    theta = 2.5
    y = rng.negative_binomial(theta, theta / (theta + mean))
    data = pd.DataFrame({"y": y, "x": x, "group": group})

    fit = fenegbin("y ~ x | group", data)

    assert fit.converged and fit.outer_converged
    assert fit.outer_iterations > 0
    assert fit.theta > 0
    np.testing.assert_allclose(fit.coefficients["x"], 0.3, atol=0.15)
    np.testing.assert_allclose(fit.predict(data), fit.fitted_values, atol=1e-5)
    np.testing.assert_allclose(np.exp(fit.predict(data, type="link")),
                               fit.fitted_values, atol=1e-5)


def test_negative_binomial_input_validation():
    data = pd.DataFrame({"x": [0., 1., 2.], "y": [1., 2., 3.]})
    for theta in (0, -1, np.nan, [1]):
        with pytest.raises(ValueError, match="init_theta"):
            fenegbin("y ~ x", data, init_theta=theta)
    with pytest.raises(ValueError, match="only the 'log' link"):
        fenegbin("y ~ x", data, link="identity")
    with pytest.raises(ValueError, match="does not support offsets"):
        fenegbin("y ~ x", data, offset=[0., 0., 0.])
    data.loc[0, "y"] = -1
    with pytest.raises(ValueError, match="non-negative"):
        fenegbin("y ~ x", data)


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


@pytest.mark.parametrize("family", ["binomial", "probit", "gamma", "inverse_gaussian"])
@pytest.mark.parametrize("fixed_effects", [False, True])
def test_additional_families_against_glm_score(family, fixed_effects):
    from scipy import optimize, special

    rng = np.random.default_rng(814)
    n = 400
    x = rng.normal(size=n)
    group = np.arange(n) % 4
    weights = rng.uniform(.5, 2, n)
    offset = rng.uniform(-.05, .05, n)
    eta = (.5 if family in ("gamma", "inverse_gaussian") else .1) + .08*x + group*.03 + offset
    if family == "binomial":
        y = rng.binomial(1, special.expit(eta))
    elif family == "probit":
        y = rng.binomial(1, special.ndtr(eta))
    elif family == "gamma":
        y = rng.gamma(5, 1 / eta / 5)
    else:
        y = rng.wald(1 / np.sqrt(eta), 10)
    data = pd.DataFrame(dict(x=x, y=y, group=group, weights=weights, offset=offset))
    formula = "y ~ x | group" if fixed_effects else "y ~ x"
    fit = feglm(formula, data, family=family, weights="weights", offset="offset",
                vcov="hetero", dev_tol=1e-10, center_tol=1e-10)
    design = (np.column_stack((x, pd.get_dummies(group, dtype=float)))
              if fixed_effects else np.column_stack((np.ones(n), x)))

    def quantities(beta):
        linear = design @ beta + offset
        if family == "binomial":
            mu = special.expit(linear)
            variance = derivative = mu * (1 - mu)
        elif family == "probit":
            mu = special.ndtr(linear)
            variance, derivative = mu * (1 - mu), stats.norm.pdf(linear)
        elif family == "gamma":
            mu = 1 / linear
            variance, derivative = mu**2, -(mu**2)
        else:
            mu = 1 / np.sqrt(linear)
            variance, derivative = mu**3, -.5 * mu**3
        return mu, variance, derivative

    def score(beta):
        mu, variance, derivative = quantities(beta)
        return design.T @ (weights * (y - mu) * derivative / variance)

    start = np.zeros(design.shape[1])
    if family in ("gamma", "inverse_gaussian"):
        if fixed_effects:
            start[1:] = .5
        else:
            start[0] = .5
    reference = optimize.root(score, start, tol=1e-11)
    assert reference.success
    mu, variance, derivative = quantities(reference.x)
    info = design.T @ ((weights * derivative**2 / variance)[:, None] * design)
    obs_scores = design * (weights * (y - mu) * derivative / variance)[:, None]
    bread = np.linalg.inv(info)
    covariance = bread @ (obs_scores.T @ obs_scores) @ bread
    slope = 0 if fixed_effects else 1
    assert fit.converged
    assert fit.coefficients["x"] == pytest.approx(reference.x[slope], abs=1e-6)
    assert fit.vcov.loc["x", "x"] == pytest.approx(covariance[slope, slope], rel=1e-5)
    np.testing.assert_allclose(fit.fitted_values, mu, atol=1e-6)
    np.testing.assert_allclose(fit.predict(data), fit.fitted_values, atol=1e-6)


@pytest.mark.parametrize("family", ["binomial", "probit"])
def test_binary_family_separation_and_validation(family):
    rng = np.random.default_rng(91)
    group = np.repeat(np.arange(4), 30)
    y = rng.binomial(1, .5, len(group))
    y[:30], y[30:60] = 0, 1
    data = pd.DataFrame({"x": rng.normal(size=len(group)), "y": y, "g": group})
    fit = feglm("y ~ x | g", data, family=family)
    assert fit.converged and fit.nobs == 60
    assert fit.separated.tolist() == list(range(60))
    assert fit.fitted_values.iloc[:60].isna().all()
    data.loc[0, "y"] = 2
    with pytest.raises(ValueError, match="between 0 and 1"):
        feglm("y ~ x", data, family=family)
    data["y"] = 0
    with pytest.raises(ValueError, match="all observations are separated"):
        feglm("y ~ x | g", data, family=family)


def test_additional_family_collinearity_and_nonconvergence():
    rng = np.random.default_rng(42)
    x = rng.normal(size=100)
    data = pd.DataFrame({"x": x, "x2": 2*x, "y": rng.binomial(1, .6, len(x))})
    fit = feglm("y ~ x + x2", data, family="binomial")
    assert fit.converged
    assert fit.coef_table.loc["x2"].isna().all()
    assert fit.vcov.loc["x2"].isna().all()
    with pytest.warns(RuntimeWarning, match="did not converge"):
        incomplete = feglm("y ~ x", data, family="probit", iter_max=1)
    assert not incomplete.converged
    assert incomplete.coef_table["std_error"].isna().all()


@pytest.mark.parametrize("vcov", ["iid", "cluster", "m-estimator", "dyadic"])
def test_probit_covariance_with_weights_and_clusters(vcov):
    rng = np.random.default_rng(42)
    n = 160
    x = rng.normal(size=n)
    a = rng.integers(0, 8, size=n)
    b = (a + rng.integers(1, 8, size=n)) % 8
    weights = rng.uniform(.5, 2, n)
    y = rng.binomial(1, stats.norm.cdf(.2 + .3*x))
    data = pd.DataFrame(dict(x=x, y=y, a=a, b=b, w=weights))
    formula = ("y ~ x | 0 | a + b" if vcov == "dyadic" else
               "y ~ x | 0 | a" if vcov != "iid" else "y ~ x")
    fit = feglm(formula, data, family="probit", weights="w",
                vcov=vcov, dev_tol=1e-10)
    design = np.column_stack((np.ones(n), x))
    mu = fit.fitted_values.to_numpy()
    derivative = stats.norm.pdf(fit.eta)
    variance = mu * (1 - mu)
    bread = np.linalg.inv(design.T @ ((weights * derivative**2 / variance)[:, None] * design))
    scores = design * (weights * (y - mu) * derivative / variance)[:, None]
    if vcov == "iid":
        expected = bread
    elif vcov == "dyadic":
        shared = ((a[:, None] == a) | (a[:, None] == b) |
                  (b[:, None] == a) | (b[:, None] == b))
        expected = bread @ (scores.T @ shared @ scores) @ bread * 8 / 7
    else:
        sums = np.array([scores[a == group].sum(axis=0) for group in range(8)])
        expected = bread @ (sums.T @ sums) @ bread * 8 / 7
    np.testing.assert_allclose(fit.vcov, expected, rtol=1e-6, atol=1e-10)


@pytest.mark.parametrize("family", ["Gamma", "inverse.gaussian"])
def test_positive_family_validation(family):
    data = pd.DataFrame({"x": [0., 1., 2.], "y": [1., 0., 3.]})
    with pytest.raises(ValueError, match="positive"):
        feglm("y ~ x", data, family=family)


def test_tobit_matches_gaussian_identity():
    x = np.arange(20, dtype=float)
    data = pd.DataFrame({"x": x, "y": 2 + 3*x})
    np.testing.assert_allclose(feglm("y ~ x", data, family="tobit").coefficients,
                               feglm("y ~ x", data).coefficients)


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
    np.testing.assert_array_equal(fit.separation_support > 0, np.arange(60) < 30)
    np.testing.assert_allclose(fit.coefficients["x"], .2, atol=1e-4)


def test_poisson_separation_support_aligns_with_input_rows():
    data = pd.DataFrame({"y": [1, 2, 3, 0, 0, 1],
                         "x": [0, 0, 0, 1, 2, np.nan]},
                        index=["a", "a", "b", "c", "d", "e"])
    fit = fepoisson("y ~ x", data)
    support = fit.separation_support
    assert support.index.equals(data.index)
    np.testing.assert_allclose(support.iloc[:3], 0)
    assert support.iloc[4] > support.iloc[3] > 0
    np.testing.assert_allclose(support.iloc[4] / support.iloc[3], 2, rtol=1e-6)
    assert np.isnan(support.iloc[5])
    assert fit.separated.tolist() == ["c", "d"]


def test_poisson_without_separation_has_no_support():
    data = pd.DataFrame({"y": [1, 2, 3, 4], "x": [0, 1, 2, 3]})
    assert fepoisson("y ~ x", data).separation_support is None


@pytest.mark.parametrize("kwargs", [
    {"weights": [1, 2]}, {"weights": [-1] * 5}, {"iter_max": 0},
    {"family": "unknown"}, {"center_tol": float("nan")},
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


@pytest.mark.parametrize("weights_type", ["rademacher", "mammen", "normal"])
def test_wild_bootstrap_against_weighted_dummy_projection(weights_type):
    rng = np.random.default_rng(42)
    n = 120
    data = pd.DataFrame({
        "x": rng.normal(size=n), "z": rng.normal(size=n),
        "fe": np.arange(n) % 6, "cluster": np.arange(n) % 10,
        "w": rng.uniform(.5, 2, n), "off": rng.uniform(-.2, .2, n),
    }, index=np.arange(n) % 60)
    data["y"] = rng.poisson(np.exp(.5 + .2 * data.x - .1 * data.z + data.off))
    data.iloc[2, data.columns.get_loc("x")] = np.nan
    data.iloc[2, data.columns.get_loc("cluster")] = np.nan
    B = 39
    result = fepoisson_wild_bootstrap(
        "y ~ x + z | fe", data, cluster="cluster", weights="w", offset="off",
        B=B, level=.8, weights_type=weights_type, seed=123, dev_tol=1e-12)
    usable = data.dropna(subset=["x"]).reset_index(drop=True)
    mu = result.fit.fitted_values.to_numpy()
    x = usable[["x", "z"]].to_numpy()
    dummies = pd.get_dummies(usable.fe, dtype=float).to_numpy()
    irls_w = mu * usable.w.to_numpy()
    fe_coef = np.linalg.solve(dummies.T @ (irls_w[:, None] * dummies),
                              dummies.T @ (irls_w[:, None] * x))
    mx = x - dummies @ fe_coef
    hessian = mx.T @ (irls_w[:, None] * mx)
    groups, levels = pd.factorize(usable.cluster, sort=False)
    scores = np.zeros((len(levels), 2))
    np.add.at(scores, groups, mx * ((usable.y.to_numpy() - mu) * usable.w.to_numpy())[:, None])
    influence = np.linalg.solve(hessian, scores.T).T
    rng = np.random.default_rng(123)
    if weights_type == "rademacher":
        wild = 2 * rng.integers(0, 2, size=(B, len(levels))) - 1
    elif weights_type == "mammen":
        root5 = np.sqrt(5)
        wild = np.where(rng.random((B, len(levels))) < (root5 + 1) / (2 * root5),
                        -(root5 - 1) / 2, (root5 + 1) / 2)
    else:
        wild = rng.standard_normal((B, len(levels)))
    delta = wild @ influence
    expected = delta + result.coefficients.to_numpy()
    np.testing.assert_allclose(result.draws, expected, rtol=2e-6, atol=1e-8)
    np.testing.assert_allclose(result.vcov, np.cov(expected, rowvar=False), rtol=2e-6)
    np.testing.assert_allclose(result.se, np.std(expected, axis=0, ddof=1), rtol=2e-6)
    q = np.quantile(delta, [.1, .9], axis=0)
    np.testing.assert_allclose(result.ci["lower"], result.coefficients - q[1], rtol=2e-6)
    np.testing.assert_allclose(result.ci["upper"], result.coefficients - q[0], rtol=2e-6)
    np.testing.assert_allclose(result.p_value,
                               (np.sum(abs(delta) >= abs(result.coefficients.to_numpy()),
                                       axis=0) + 1) / (B + 1))
    pd.testing.assert_frame_equal(result.confint(), result.ci)
    assert not np.allclose(result.confint(.5), result.ci)
    assert result.summary().columns.tolist() == [
        "estimate", "std_error", "lower", "upper", "p_value"]
    assert result.n_clusters == 10
    assert result.draws.columns.tolist() == ["x", "z"]


def test_wild_bootstrap_separation_and_validation():
    rng = np.random.default_rng(4)
    x = rng.normal(size=80)
    group = np.repeat(["zero", "a", "b", "c"], 20)
    y = rng.poisson(np.exp(1 + .2 * x))
    y[:20] = 0
    data = pd.DataFrame({"x": x, "y": y, "g": group}, index=np.arange(80) % 40)
    result = fepoisson_wild_bootstrap("y ~ x | g", data, B=2, seed=42)
    assert result.fit.nobs == result.n_clusters == 60
    assert result.draws.shape == (2, 1)
    clusters = group.astype(object)
    clusters[:20] = None
    clustered = fepoisson_wild_bootstrap(
        "y ~ x | g", data, cluster=clusters, B=2, seed=42)
    assert clustered.n_clusters == 3
    pd.testing.assert_frame_equal(
        result.draws, fepoisson_wild_bootstrap("y ~ x | g", data, B=2, seed=42).draws)
    assert fepoisson_wild_bootstrap("y ~ x", data, B=2).draws.shape == (2, 2)
    for kwargs in ({"B": 1}, {"B": 2.5}, {"level": np.nan},
                   {"weights_type": "invalid"}, {"cluster": [1] * 80}):
        with pytest.raises(ValueError):
            fepoisson_wild_bootstrap("y ~ x", data, **kwargs)
    data["cluster"] = 1.
    data.loc[data.index == 2, "cluster"] = np.nan
    with pytest.raises(ValueError, match="missing"):
        fepoisson_wild_bootstrap("y ~ x", data, cluster="cluster")
    data["x2"] = 2 * data.x
    with pytest.raises(ValueError, match="collinear"):
        fepoisson_wild_bootstrap("y ~ x + x2 | g", data)
