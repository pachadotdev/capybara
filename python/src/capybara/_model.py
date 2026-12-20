import re
import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import patsy
from scipy import stats

from . import _core


@dataclass
class ModelResult:
    formula: str
    family: str
    coefficients: pd.Series
    coef_table: pd.DataFrame
    vcov: pd.DataFrame
    fitted_values: pd.Series
    converged: bool
    nobs: int
    separated: pd.Index
    residuals: pd.Series | None = None
    eta: pd.Series | None = None
    iterations: int | None = None
    deviance: float | None = None
    null_deviance: float | None = None
    theta: float | None = None
    outer_iterations: int | None = None
    outer_converged: bool | None = None
    df_residual: float | None = None
    r_squared: float | None = None
    adj_r_squared: float | None = None
    fixed_effects: dict = field(default_factory=dict)
    vcov_type: str = "iid"
    _design_info: object = field(default=None, repr=False)
    _offset_spec: object = field(default=None, repr=False)
    _fe_names: tuple = field(default_factory=tuple, repr=False)
    _row_positions: np.ndarray | None = field(default=None, repr=False)
    _bootstrap_data: tuple | None = field(default=None, repr=False)
    expectile: float | None = None
    appml_weights: pd.Series | None = None
    outer_converged: bool | None = None
    outer_iterations: int | None = None
    objective_function: float | None = None
    negative_residuals_share: float | None = None
    separation_support: pd.Series | None = None

    def summary(self):
        """Return the labelled coefficient table."""
        return self.coef_table.copy()

    def confint(self, level=0.95):
        """Return Wald confidence intervals, as in R's confint method."""
        if not 0 < level < 1:
            raise ValueError("level must be between 0 and 1")
        critical = stats.norm.ppf((1 + level) / 2)
        delta = critical * self.coef_table["std_error"]
        return pd.DataFrame({"lower": self.coefficients - delta,
                             "upper": self.coefficients + delta})

    def predict(self, newdata=None, type="response", *, offset=None):
        """Predict on the response or link scale, including fixed effects."""
        if type not in ("response", "link"):
            raise ValueError("type must be 'response' or 'link'")
        if newdata is None:
            if offset is not None:
                raise ValueError("offset requires newdata")
            return (self.eta if type == "link" and self.eta is not None
                    else self.fitted_values).copy()
        if not isinstance(newdata, pd.DataFrame):
            raise TypeError("newdata must be a pandas DataFrame")
        if set(self.fixed_effects) != set(self._fe_names):
            raise ValueError("fixed effects are unavailable; model may not have converged")
        frame = newdata.reset_index(drop=True)
        matrix = patsy.build_design_matrices(
            [self._design_info], frame, return_type="dataframe")[0]
        rows = matrix.index.to_numpy(dtype=int)
        for name in self.fixed_effects:
            rows = rows[frame.loc[rows, name].notna().to_numpy()]
        matrix = matrix.loc[rows, self.coefficients.index]
        values = matrix.to_numpy() @ self.coefficients.fillna(0).to_numpy()
        for name, effects in self.fixed_effects.items():
            values += frame.loc[rows, name].map(effects).fillna(0).to_numpy()
        offset_spec = self._offset_spec if offset is None else offset
        if offset_spec is not None:
            if offset is None and not isinstance(offset_spec, str):
                raise ValueError("supply offset for newdata when the fit used an array offset")
            values += _vector(offset_spec, newdata, "offset", 0.0)[rows]
        if type == "response":
            values = _core.inverse_link(np.ascontiguousarray(values), self.family)
        result = np.full(len(newdata), np.nan)
        result[rows] = values
        return pd.Series(result, index=newdata.index, name="prediction")


@dataclass
class WildBootstrapResult:
    fit: ModelResult
    coefficients: pd.Series
    draws: pd.DataFrame
    vcov: pd.DataFrame
    se: pd.Series
    p_value: pd.Series
    ci: pd.DataFrame
    level: float
    n_clusters: int

    def summary(self):
        """Return the labelled bootstrap inference table."""
        return pd.concat([self.coefficients.rename("estimate"),
                          self.se.rename("std_error"), self.ci,
                          self.p_value.rename("p_value")], axis=1)

    def confint(self, level=None):
        """Return basic bootstrap confidence intervals."""
        level = self.level if level is None else level
        if not isinstance(level, (int, float, np.number)) or not np.isrealobj(level) \
                or not np.isfinite(level) or not 0 < level < 1:
            raise ValueError("level must be between 0 and 1")
        quantiles = np.quantile(self.draws.to_numpy(),
                                [(1 - level) / 2, (1 + level) / 2], axis=0)
        beta = self.coefficients.to_numpy()
        return pd.DataFrame({"lower": 2 * beta - quantiles[1],
                             "upper": 2 * beta - quantiles[0]},
                            index=self.coefficients.index)


def _vector(value, data, name, default):
    if value is None:
        return np.full(len(data), default, dtype=float)
    if isinstance(value, str):
        value = data[value]
    result = np.asarray(value, dtype=float)
    if result.ndim != 1 or len(result) != len(data):
        raise ValueError(f"{name} must have one value per data row")
    return result


def _fit(formula, data, family, weights, offset, vcov, dev_tol, center_tol,
         iter_max, check_separation, keep_tx=False, init_theta=0.0, *,
         _sep_use_simplex=True, _sep_use_mu=True, _sep_zero_tol=1e-8,
         _sep_max_iter=200):
    if not isinstance(data, pd.DataFrame) or data.empty:
        raise ValueError("data must be a non-empty pandas DataFrame")
    if not data.columns.is_unique:
        raise ValueError("data column names must be unique")
    if not isinstance(formula, str):
        raise TypeError("formula must be a string")
    parts = formula.split("|")
    if len(parts) > 3:
        raise ValueError("formula may have at most three parts")
    fe_names = []
    if len(parts) >= 2 and parts[1].strip() not in ("", "0"):
        fe_names = [name.strip() for name in parts[1].split("+")]
        if any(not re.fullmatch(r"[A-Za-z_]\w*", name) for name in fe_names):
            raise ValueError("fixed effects must be column names joined by '+'")
        if len(set(fe_names)) != len(fe_names):
            raise ValueError("fixed effects must be unique")
    cluster_names = []
    if len(parts) == 3 and parts[2].strip() not in ("", "0"):
        cluster_names = [name.strip() for name in parts[2].split("+")]
        if any(not re.fullmatch(r"[A-Za-z_]\w*", name) for name in cluster_names):
            raise ValueError("clusters must be column names joined by '+'")
    if vcov not in (None, "iid", "hetero", "cluster", "m-estimator", "dyadic"):
        raise ValueError("unsupported vcov type")
    vcov = vcov or ("cluster" if cluster_names else "iid")
    if vcov in ("cluster", "m-estimator") and len(cluster_names) != 1:
        raise ValueError(f"{vcov} covariance requires one cluster variable")
    if vcov == "dyadic" and len(cluster_names) != 2:
        raise ValueError("dyadic covariance requires two cluster variables")
    if len(cluster_names) > 1 and vcov != "dyadic":
        raise ValueError("two cluster variables require dyadic covariance")
    if vcov == "iid" and cluster_names:
        warnings.warn("R currently uses clustered covariance when a cluster is "
                      "in the formula, even with vcov='iid'; remove the cluster "
                      "part to obtain IID covariance", RuntimeWarning, stacklevel=3)
    if not np.isfinite(dev_tol) or not np.isfinite(center_tol) or dev_tol <= 0 or center_tol <= 0:
        raise ValueError("tolerances must be finite and positive")
    if isinstance(iter_max, bool) or not isinstance(iter_max, int) or iter_max < 1:
        raise ValueError("iter_max must be a positive integer")

    w = _vector(weights, data, "weights", 1.0)
    off = _vector(offset, data, "offset", 0.0)
    frame = data.reset_index(drop=True)
    y, x = patsy.dmatrices(parts[0], frame, return_type="dataframe")
    design_info = x.design_info
    if y.shape[1] != 1:
        raise ValueError("formula must have one numeric response")
    valid = np.ones(len(data), dtype=bool)
    valid &= frame[fe_names + cluster_names].notna().all(axis=1).to_numpy()
    valid &= ~np.isnan(w) & ~np.isnan(off)
    rows = y.index.to_numpy(dtype=int)
    rows = rows[valid[rows]]
    if not len(rows):
        raise ValueError("no complete observations")
    y = y.loc[rows]
    x = x.loc[rows]
    if fe_names and "Intercept" in x:
        x = x.drop(columns="Intercept")
    if x.shape[1] == 0:
        raise ValueError("at least one structural regressor is required")
    y_values = np.asarray(y.iloc[:, 0], dtype=float)
    x_values = np.asfortranarray(x, dtype=float)
    w = np.ascontiguousarray(w[rows])
    off = np.ascontiguousarray(off[rows])
    if not (np.isfinite(y_values).all() and np.isfinite(x_values).all()
            and np.isfinite(w).all() and np.isfinite(off).all()):
        raise ValueError("model inputs must be finite")
    if (w < 0).any() or not (w > 0).any():
        raise ValueError("weights must be non-negative with at least one positive value")
    if family == "poisson" and (y_values < 0).any():
        raise ValueError("Poisson responses must be non-negative")
    if family == "negative_binomial" and (y_values < 0).any():
        raise ValueError("negative binomial responses must be non-negative")
    if family in ("binomial", "probit") and ((y_values < 0) | (y_values > 1)).any():
        raise ValueError("binomial and probit responses must be between 0 and 1")
    if family in ("gamma", "inverse_gaussian") and (y_values <= 0).any():
        raise ValueError("gamma and inverse Gaussian responses must be positive")
    fe_levels = {}
    codes = []
    for name in fe_names:
        series = frame.loc[rows, name]
        code, levels = pd.factorize(series, sort=isinstance(series.dtype, pd.CategoricalDtype))
        codes.append(np.ascontiguousarray(code, dtype=np.int64))
        fe_levels[name] = levels
    cluster_codes = []
    if cluster_names:
        if vcov == "dyadic":
            combined = pd.concat([frame.loc[rows, name] for name in cluster_names],
                                 ignore_index=True)
            code, _ = pd.factorize(combined, sort=False)
            cluster_codes = [np.ascontiguousarray(part, dtype=np.int64)
                             for part in np.split(code, 2)]
        else:
            code, _ = pd.factorize(frame.loc[rows, cluster_names[0]], sort=False)
            cluster_codes = [np.ascontiguousarray(code, dtype=np.int64)]
    intercept = "Intercept" in x.columns
    try:
        result = _core.fit(x_values, np.ascontiguousarray(y_values), w, off, codes,
                           cluster_codes, vcov, family, intercept, dev_tol,
                           center_tol, iter_max, check_separation, keep_tx, init_theta,
                           _sep_use_simplex, _sep_use_mu, _sep_zero_tol, _sep_max_iter)
    except RuntimeError as exc:
        if "All observations are separated" in str(exc):
            raise ValueError("all observations are separated") from exc
        raise
    names = x.columns
    labels = ["estimate", "std_error", "statistic", "p_value"]
    table = pd.DataFrame(result["coef_table"], index=names, columns=labels)
    if family == "linear":
        table["p_value"] = 2 * stats.t.sf(np.abs(table["statistic"]),
                                          result["df_residual"])
    covariance = pd.DataFrame(result["vcov"], index=names, columns=names)
    index = data.index.take(rows)
    separated_positions = np.asarray(result.get("separated", []), dtype=int)
    separation_support = None
    if "separation_support" in result:
        support = np.full(len(data), np.nan)
        support[rows] = result["separation_support"]
        separation_support = pd.Series(
            support, index=data.index, name="separation_support")
    bootstrap_data = None
    if "tx" in result:
        working = np.ones(len(rows), dtype=bool)
        working[separated_positions] = False
        bootstrap_data = (
            rows[working], result["tx"], result["hessian"],
            y_values[working] - result["fitted_values"][working], w[working],
        )
    if not result["converged"]:
        warnings.warn("model did not converge", RuntimeWarning, stacklevel=3)
    if result.get("outer_converged") is False:
        warnings.warn("negative binomial algorithm did not converge",
                      RuntimeWarning, stacklevel=3)
    effects = {name: pd.Series(values, index=fe_levels[name], name=name)
               for name, values in zip(fe_names, result["fixed_effects"])}
    return ModelResult(
        formula=formula, family=family, coefficients=table["estimate"],
        coef_table=table, vcov=covariance,
        fitted_values=pd.Series(result["fitted_values"], index=index, name="fitted_values"),
        converged=result["converged"], nobs=len(rows) - len(separated_positions),
        separated=index.take(separated_positions),
        separation_support=separation_support,
        residuals=pd.Series(result["residuals"], index=index, name="residuals")
        if "residuals" in result else None,
        eta=pd.Series(result["eta"], index=index, name="eta") if "eta" in result else None,
        iterations=result.get("iterations"), deviance=result.get("deviance"),
        null_deviance=result.get("null_deviance"),
        theta=result.get("theta"), outer_iterations=result.get("outer_iterations"),
        outer_converged=result.get("outer_converged"),
        df_residual=result.get("df_residual"), r_squared=result.get("r_squared"),
        adj_r_squared=result.get("adj_r_squared"), fixed_effects=effects,
        vcov_type=vcov, _design_info=design_info, _offset_spec=offset,
        _fe_names=tuple(fe_names), _row_positions=rows.copy(),
        _bootstrap_data=bootstrap_data,
    )


def felm(formula, data, weights=None, vcov=None, *, center_tol=1e-6):
    """Fit a weighted linear model; use ``y ~ x | group + time`` for fixed effects."""
    return _fit(formula, data, "linear", weights, None, vcov, 1e-6, center_tol, 50, True)


def feglm(formula, data, family="gaussian", weights=None, offset=None, vcov=None, *,
          dev_tol=1e-6, center_tol=1e-6, iter_max=50, check_separation=True):
    """Fit a GLM with optional fixed effects and a family-specific default link."""
    families = ("gaussian", "poisson", "binomial", "probit", "tobit",
                "gamma", "inverse_gaussian")
    if not isinstance(family, str):
        raise ValueError(f"family must be one of {families}")
    family = family.lower().replace(".", "_")
    if family not in families:
        raise ValueError(f"family must be one of {families}")
    return _fit(formula, data, family, weights, offset, vcov, dev_tol, center_tol,
                iter_max, check_separation)


def fepoisson(formula, data, weights=None, offset=None, **kwargs):
    """Fit a Poisson GLM with optional fixed effects."""
    return feglm(formula, data, "poisson", weights, offset, **kwargs)


def fenegbin(formula, data, weights=None, offset=None, vcov=None, *,
             init_theta=None, link="log", dev_tol=1e-6, center_tol=1e-6,
             iter_max=50, check_separation=True):
    """Fit a negative binomial GLM with optional high-dimensional fixed effects.

    The Python backend currently implements the log link and does not apply
    offsets. ``init_theta=None`` estimates dispersion from the initial Poisson fit.
    """
    if link not in ("log", "identity", "sqrt"):
        raise ValueError("link must be 'log', 'identity', or 'sqrt'")
    if link != "log":
        raise ValueError("the Python negative binomial backend supports only the 'log' link")
    if offset is not None:
        raise ValueError("the Python negative binomial backend does not support offsets")
    if init_theta is None:
        theta = 0.0
    elif (isinstance(init_theta, (bool, np.bool_))
          or not isinstance(init_theta, (int, float, np.number))
          or not np.isrealobj(init_theta) or not np.isfinite(init_theta)
          or init_theta <= 0):
        raise ValueError("init_theta must be a positive scalar")
    else:
        theta = float(init_theta)
    fit = _fit(formula, data, "negative_binomial", weights, offset, vcov,
               dev_tol, center_tol, iter_max, check_separation,
               init_theta=theta)
    return fit


def fepoisson_wild_bootstrap(formula, data, cluster=None, B=999, level=0.95,
                             weights_type="rademacher", weights=None, offset=None,
                             seed=None, *, vcov=None, dev_tol=1e-6,
                             center_tol=1e-6, iter_max=50, check_separation=True):
    """Fit Poisson once and bootstrap fixed-effect-residualized scores.

    Cluster labels may be a column name or a row-aligned vector. The seed uses
    NumPy's random generator; its draws are not identical to R's random stream.
    """
    if (isinstance(B, (bool, np.bool_)) or not isinstance(B, (int, float, np.number))
            or not np.isrealobj(B) or not np.isfinite(B) or B < 2
            or B != int(B) or B > np.iinfo(np.int32).max):
        raise ValueError("B must be an integer of at least 2")
    if (not isinstance(level, (int, float, np.number)) or not np.isrealobj(level)
            or not np.isfinite(level) or not 0 < level < 1):
        raise ValueError("level must be between 0 and 1")
    if weights_type not in ("rademacher", "mammen", "normal"):
        raise ValueError("weights_type must be 'rademacher', 'mammen', or 'normal'")
    if not isinstance(data, pd.DataFrame) or data.empty:
        raise ValueError("data must be a non-empty pandas DataFrame")
    if isinstance(cluster, str):
        cluster = data[cluster]
    if cluster is not None:
        cluster = np.asarray(cluster)
        if cluster.ndim != 1 or len(cluster) != len(data):
            raise ValueError("cluster must have one value per data row")

    fit = _fit(formula, data, "poisson", weights, offset, vcov, dev_tol,
               center_tol, iter_max, check_separation, keep_tx=True)
    if not fit.converged:
        raise ValueError("the full-sample Poisson model did not converge")
    beta = fit.coefficients
    if not np.isfinite(beta.to_numpy()).all():
        raise ValueError("remove collinear regressors before bootstrapping")
    if fit._bootstrap_data is None:
        raise ValueError("the fit does not contain aligned bootstrap scores")
    rows, tx, hessian, residuals, fit_weights = fit._bootstrap_data
    n, p = tx.shape
    if (n != len(rows) or p != len(beta) or hessian.shape != (p, p)
            or len(residuals) != n or len(fit_weights) != n):
        raise ValueError("the fit does not contain aligned bootstrap scores")
    if cluster is None:
        groups = np.arange(n)
        n_clusters = n
    else:
        groups, levels = pd.factorize(cluster[rows], sort=False)
        if (groups < 0).any():
            raise ValueError("cluster must not contain missing values in the estimation sample")
        n_clusters = len(levels)
    if n_clusters < 2:
        raise ValueError("at least two clusters are required for bootstrap inference")

    scores = np.zeros((n_clusters, p))
    np.add.at(scores, groups, tx * (residuals * fit_weights)[:, None])
    if not np.isfinite(scores).all() or not np.isfinite(hessian).all():
        raise ValueError("non-finite bootstrap scores or Hessian")
    try:
        influence = np.linalg.solve(hessian, scores.T).T
    except np.linalg.LinAlgError as exc:
        raise ValueError("cannot solve the bootstrap Hessian system") from exc
    if not np.isfinite(influence).all():
        raise ValueError("cannot solve the bootstrap Hessian system")

    rng = np.random.default_rng(seed)
    draws = np.empty((int(B), p))
    root5 = np.sqrt(5.0)
    for start in range(0, int(B), 256):
        size = (min(256, int(B) - start), n_clusters)
        if weights_type == "rademacher":
            wild = 2 * rng.integers(0, 2, size=size) - 1
        elif weights_type == "mammen":
            wild = np.where(rng.random(size) < (root5 + 1) / (2 * root5),
                            -(root5 - 1) / 2, (root5 + 1) / 2)
        else:
            wild = rng.standard_normal(size)
        draws[start:start + size[0]] = wild @ influence
    p_value = (np.sum(np.abs(draws) >= np.abs(beta.to_numpy()), axis=0) + 1) / (int(B) + 1)
    draws += beta.to_numpy()
    covariance = np.atleast_2d(np.cov(draws, rowvar=False, ddof=1))
    names = beta.index
    draw_frame = pd.DataFrame(draws, columns=names)
    quantiles = np.quantile(draws, [(1 - level) / 2, (1 + level) / 2], axis=0)
    ci = pd.DataFrame({"lower": 2 * beta.to_numpy() - quantiles[1],
                       "upper": 2 * beta.to_numpy() - quantiles[0]}, index=names)
    return WildBootstrapResult(
        fit=fit, coefficients=beta.copy(), draws=draw_frame,
        vcov=pd.DataFrame(covariance, index=names, columns=names),
        se=pd.Series(np.sqrt(np.diag(covariance)), index=names, name="std_error"),
        p_value=pd.Series(p_value, index=names, name="p_value"),
        ci=ci, level=float(level), n_clusters=n_clusters,
    )


def fepoisson_asymmetric(formula, data, weights=None, offset=None, *,
                         expectile=None, expectile_tol=1e-12,
                         expectile_iter_max=50, expectile_trace=False,
                         **kwargs):
    """Fit an asymmetric Poisson model using expectile reweighting."""
    if (isinstance(expectile, (bool, np.bool_))
            or not isinstance(expectile, (int, float, np.number))
            or not np.isrealobj(expectile) or not np.isfinite(expectile)
            or not 0 < expectile < 1):
        raise ValueError("expectile must be specified and between 0 and 1")
    if (not isinstance(expectile_tol, (int, float, np.number))
            or not np.isrealobj(expectile_tol) or not np.isfinite(expectile_tol)
            or expectile_tol <= 0):
        raise ValueError("expectile_tol must be finite and positive")
    if (isinstance(expectile_iter_max, bool)
            or not isinstance(expectile_iter_max, int)
            or expectile_iter_max < 1):
        raise ValueError("expectile_iter_max must be a positive integer")
    if not isinstance(expectile_trace, (bool, np.bool_)):
        raise ValueError("expectile_trace must be a boolean")

    fit = fepoisson(formula, data, weights=weights, offset=offset, **kwargs)
    base_weights = _vector(weights, data, "weights", 1.0)
    if (np.isinf(base_weights).any() or (base_weights < 0).any()
            or not (base_weights > 0).any()):
        raise ValueError("weights must be non-negative with at least one positive value")

    frame = data.reset_index(drop=True)
    response, _ = patsy.dmatrices(
        formula.split("|", 1)[0], frame, return_type="dataframe")
    response_values = np.full(len(data), np.nan)
    response_values[response.index.to_numpy(dtype=int)] = response.iloc[:, 0].to_numpy()

    positions = fit._row_positions
    if positions is None:
        raise RuntimeError("Poisson fit did not retain observation positions")

    def asymmetric_weights(model):
        rows = model._row_positions
        if rows is None:
            raise RuntimeError("Poisson fit did not retain observation positions")
        fitted = model.fitted_values.to_numpy()
        residuals = response_values[rows] - fitted
        result = np.zeros(len(data), dtype=float)
        usable = np.isfinite(fitted) & np.isfinite(residuals)
        result[rows[usable]] = np.where(residuals[usable] < 0, 1 - expectile, expectile)
        return result

    appml = asymmetric_weights(fit)
    if expectile == 0.5 or not fit.converged:
        fit.expectile = float(expectile)
        fit.appml_weights = pd.Series(
            appml[positions], index=fit.fitted_values.index, name="appml_weights")
        fit.outer_converged = fit.converged
        fit.outer_iterations = 1 if expectile == 0.5 else 0
        fit.objective_function = 0.0 if expectile == 0.5 else float("inf")
        residuals = response_values[positions] - fit.fitted_values.to_numpy()
        usable = np.isfinite(residuals)
        fit.negative_residuals_share = (
            float(np.mean(residuals[usable] < 0)) if usable.any() else 0.0)
        return fit

    previous = np.nan_to_num(fit.coefficients.to_numpy(), nan=0.0)
    objective = float("inf")
    outer_converged = False

    for iteration in range(1, expectile_iter_max + 1):
        fit = fepoisson(
            formula, data, weights=base_weights * appml, offset=offset, **kwargs)
        if not fit.converged:
            break
        current = np.nan_to_num(fit.coefficients.to_numpy(), nan=0.0)
        objective = float(np.dot(current - previous, current - previous))
        scale = max(float(np.linalg.norm(current)), 1.0)
        threshold = max(1e-28, (expectile_tol * scale) ** 2)
        if expectile_trace:
            print(f"APPML iteration {iteration}: objective function = {objective:.6e}")
        if objective <= threshold:
            outer_converged = True
            break
        previous = current
        appml = asymmetric_weights(fit)

    if not outer_converged and fit.converged and iteration == expectile_iter_max:
        fit = fepoisson(
            formula, data, weights=base_weights * appml, offset=offset, **kwargs)

    fit.expectile = float(expectile)
    fit.appml_weights = pd.Series(
        appml[fit._row_positions], index=fit.fitted_values.index,
        name="appml_weights")
    fit.outer_converged = outer_converged
    fit.outer_iterations = iteration
    fit.objective_function = objective
    residuals = response_values[fit._row_positions] - fit.fitted_values.to_numpy()
    usable = np.isfinite(residuals)
    fit.negative_residuals_share = (
        float(np.mean(residuals[usable] < 0)) if usable.any() else 0.0)
    if not outer_converged:
        warnings.warn("asymmetric Poisson algorithm did not converge",
                      RuntimeWarning, stacklevel=2)
    return fit
