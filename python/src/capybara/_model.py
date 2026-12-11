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
    df_residual: float | None = None
    r_squared: float | None = None
    adj_r_squared: float | None = None
    fixed_effects: dict = field(default_factory=dict)
    vcov_type: str = "iid"
    _design_info: object = field(default=None, repr=False)
    _offset_spec: object = field(default=None, repr=False)
    _fe_names: tuple = field(default_factory=tuple, repr=False)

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
        if type == "response" and self.family == "poisson":
            values = np.exp(values)
        result = np.full(len(newdata), np.nan)
        result[rows] = values
        return pd.Series(result, index=newdata.index, name="prediction")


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
         iter_max, check_separation):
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
    result = _core.fit(x_values, np.ascontiguousarray(y_values), w, off, codes,
                       cluster_codes, vcov, family, intercept, dev_tol, center_tol, iter_max,
                       check_separation)
    names = x.columns
    labels = ["estimate", "std_error", "statistic", "p_value"]
    table = pd.DataFrame(result["coef_table"], index=names, columns=labels)
    if family == "linear":
        table["p_value"] = 2 * stats.t.sf(np.abs(table["statistic"]),
                                          result["df_residual"])
    covariance = pd.DataFrame(result["vcov"], index=names, columns=names)
    index = data.index.take(rows)
    separated_positions = np.asarray(result.get("separated", []), dtype=int)
    if not result["converged"]:
        warnings.warn("model did not converge", RuntimeWarning, stacklevel=3)
    effects = {name: pd.Series(values, index=fe_levels[name], name=name)
               for name, values in zip(fe_names, result["fixed_effects"])}
    return ModelResult(
        formula=formula, family=family, coefficients=table["estimate"],
        coef_table=table, vcov=covariance,
        fitted_values=pd.Series(result["fitted_values"], index=index, name="fitted_values"),
        converged=result["converged"], nobs=len(rows) - len(separated_positions),
        separated=index.take(separated_positions),
        residuals=pd.Series(result["residuals"], index=index, name="residuals")
        if "residuals" in result else None,
        eta=pd.Series(result["eta"], index=index, name="eta") if "eta" in result else None,
        iterations=result.get("iterations"), deviance=result.get("deviance"),
        null_deviance=result.get("null_deviance"),
        df_residual=result.get("df_residual"), r_squared=result.get("r_squared"),
        adj_r_squared=result.get("adj_r_squared"), fixed_effects=effects,
        vcov_type=vcov, _design_info=design_info, _offset_spec=offset,
        _fe_names=tuple(fe_names),
    )


def felm(formula, data, weights=None, vcov=None, *, center_tol=1e-6):
    """Fit a weighted linear model; use ``y ~ x | group + time`` for fixed effects."""
    return _fit(formula, data, "linear", weights, None, vcov, 1e-6, center_tol, 50, True)


def feglm(formula, data, family="gaussian", weights=None, offset=None, vcov=None, *,
          dev_tol=1e-6, center_tol=1e-6, iter_max=50, check_separation=True):
    """Fit a Gaussian or Poisson GLM with optional fixed effects."""
    if family not in ("gaussian", "poisson"):
        raise ValueError("family must be 'gaussian' or 'poisson'")
    return _fit(formula, data, family, weights, offset, vcov, dev_tol, center_tol,
                iter_max, check_separation)


def fepoisson(formula, data, weights=None, offset=None, **kwargs):
    """Fit a Poisson GLM with optional fixed effects."""
    return feglm(formula, data, "poisson", weights, offset, **kwargs)
