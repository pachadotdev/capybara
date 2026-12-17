import csv
import sys
from contextlib import nullcontext
from unittest.mock import patch

import numpy as np
import pandas as pd

import capybara as cb


cases = {
    "linear": (cb.felm, "ltrade ~ ldist + border", {}),
    "linear_fe1": (cb.felm, "ltrade ~ ldist | ctry1", {}),
    "linear_fe2": (cb.felm, "ltrade ~ ldist + border | ctry1 + ctry2", {}),
    "linear_fe3": (cb.felm, "ltrade ~ ldist + border | ctry1 + ctry2 + year", {}),
    "linear_cluster": (cb.felm, "ltrade ~ ldist | ctry1 | year", {}),
    "linear_iid_cluster": (cb.felm, "ltrade ~ ldist | ctry1", {"vcov": "iid"}),
    "linear_hetero": (cb.felm, "ltrade ~ ldist | ctry1", {"vcov": "hetero"}),
    "linear_m": (cb.felm, "ltrade ~ ldist | ctry1 | year", {"vcov": "m-estimator"}),
    "linear_dyadic": (cb.felm, "ltrade ~ ldist | year | ctry1 + ctry2", {"vcov": "dyadic"}),
    "linear_weight": (cb.felm, "ltrade ~ ldist | ctry1", {"weights": "weight"}),
    "linear_collinear": (cb.felm, "ltrade ~ ldist + ldist2 | ctry1", {}),
    "linear_missing": (cb.felm, "ltrade ~ ldist_missing | ctry1", {}),
    "gaussian": (cb.feglm, "ltrade ~ ldist | ctry1 + ctry2", {}),
    "gaussian_weight": (cb.feglm, "ltrade ~ ldist | ctry1", {"weights": "weight"}),
    "gaussian_collinear": (cb.feglm, "ltrade ~ ldist + ldist2 | ctry1", {}),
    "poisson": (cb.fepoisson, "trade ~ ldist | ctry1 + ctry2 + year", {}),
    "negative_binomial": (cb.fenegbin, "trade ~ ldist | ctry1 + year", {}),
    "poisson_subset": (cb.fepoisson, "trade ~ ldist | ctry1", {}),
    "poisson_weight_offset": (cb.fepoisson, "trade ~ ldist | ctry1",
                              {"weights": "weight", "offset": "off"}),
    "poisson_cluster": (cb.fepoisson, "trade ~ ldist | ctry1 | year", {}),
    "poisson_hetero": (cb.fepoisson, "trade ~ ldist | ctry1", {"vcov": "hetero"}),
    "poisson_dyadic": (cb.fepoisson, "trade ~ ldist | year | ctry1 + ctry2", {"vcov": "dyadic"}),
    "asymmetric_lower": (cb.fepoisson_asymmetric, "ltrade ~ ldist | ctry1",
                         {"expectile": .25}),
    "asymmetric_baseline": (cb.fepoisson, "ltrade ~ ldist | ctry1", {}),
}


def main(data_path, output_path, reference_path=None, weights_path=None):
    if reference_path is not None and weights_path is None:
        raise ValueError("R-generated bootstrap weights are required for parity comparison")
    r_weights = pd.read_csv(weights_path) if weights_path is not None else None
    data = pd.read_csv(data_path, index_col=0)
    asym_data = data.loc[data.year == 1999].copy()
    data = data.loc[data.year.isin([1994, 1999])].copy()
    data = data.loc[data.ltrade > data.ltrade.quantile(.75)].copy()
    data["trade"] = np.exp(data.ltrade)
    data["ldist2"] = 2 * data.ldist
    data["ldist_missing"] = data.ldist
    data.iloc[[1, 19], data.columns.get_loc("ldist_missing")] = np.nan
    sequence = np.arange(1, len(data) + 1)
    data["weight"] = 1 + (sequence % 5) / 10
    data["off"] = (sequence % 7) / 100
    records = []
    asym_fits = {}

    def add(case, field, values):
        for i, value in enumerate(np.asarray(values).ravel(order="F"), 1):
            records.append((case, field, i, value))

    for case, (estimator, formula, kwargs) in cases.items():
        training = data
        if case == "poisson_subset":
            lower, upper = data.ltrade.quantile([.25, .75])
            training = data.loc[data.ltrade.between(lower, upper)]
        if case.startswith("asymmetric_"):
            training = asym_data
        fit = estimator(formula, training, **kwargs)
        if case.startswith("asymmetric_"):
            asym_fits[case] = fit
            add(case, "coefficients", fit.coefficients)
            continue
        add(case, "coef_table", fit.coef_table)
        add(case, "vcov", fit.vcov)
        add(case, "confint", fit.confint())
        add(case, "fitted", fit.fitted_values)
        add(case, "predict", fit.predict(data.iloc[:12]))
        if estimator is cb.felm:
            for name in ("r_squared", "adj_r_squared", "df_residual"):
                add(case, name, [getattr(fit, name)])
        else:
            add(case, "eta", fit.eta)
            add(case, "predict_link", fit.predict(data.iloc[:12], type="link"))
            for name in ("deviance", "null_deviance", "iterations"):
                add(case, name, [getattr(fit, name)])
            if fit.family == "negative_binomial":
                for name in ("theta", "outer_iterations", "outer_converged"):
                    value = getattr(fit, name)
                    add(case, name, [int(value) if isinstance(value, (bool, np.bool_))
                                    else value])
        for name, effect in fit.fixed_effects.items():
            add(case, f"fe_{name}", effect.sort_index(key=lambda x: x.map(str)))

    lower = asym_fits["asymmetric_lower"]
    baseline = asym_fits["asymmetric_baseline"]
    assert lower.outer_converged
    assert lower.coefficients.iloc[0] < baseline.coefficients.iloc[0]

    bootstrap_data = data.loc[data.year == 1999]
    # Replay R's multipliers through the production RNG-to-weight transformations.
    class FixedRNG:
        def __init__(self, weights):
            self.weights = weights
            self.calls = 0

        def _take(self, size):
            if self.calls or size != self.weights.shape:
                raise AssertionError("unexpected bootstrap weight request")
            self.calls += 1
            return self.weights

        def integers(self, low, high, size):
            weights = self._take(size)
            if (low, high) != (0, 2) or not np.isin(weights, [-1, 1]).all():
                raise AssertionError("invalid Rademacher weights")
            return ((weights + 1) / 2).astype(int)

        def random(self, size):
            weights = self._take(size)
            root5 = np.sqrt(5)
            if not np.all(np.isclose(weights, -(root5 - 1) / 2)
                          | np.isclose(weights, (root5 + 1) / 2)):
                raise AssertionError("invalid Mammen weights")
            return np.where(weights < 0, 0.0, 1.0)

        def standard_normal(self, size):
            return self._take(size)

    for type in ("rademacher", "mammen", "normal"):
        case = f"wild_bootstrap_{type}"
        fixed_rng = None
        if r_weights is not None:
            selected = r_weights.loc[r_weights["type"] == type]
            matrix = selected.pivot(index="draw", columns="group", values="value")
            if (not np.array_equal(matrix.index, np.arange(1, 40))
                    or not np.array_equal(matrix.columns, np.arange(1, len(matrix.columns) + 1))
                    or not np.isfinite(matrix.to_numpy()).all()):
                raise AssertionError(f"invalid R-generated weights for {type}")
            fixed_rng = FixedRNG(matrix.to_numpy())
        with (patch("capybara._model.np.random.default_rng", return_value=fixed_rng)
              if fixed_rng is not None else nullcontext()):
            bootstrap = cb.fepoisson_wild_bootstrap(
                "ltrade ~ ldist | ctry1", bootstrap_data, cluster="ctry1",
                weights="weight", offset="off", B=39, weights_type=type, seed=123)
        if fixed_rng is not None and fixed_rng.calls != 1:
            raise AssertionError("R-generated bootstrap weights were not used")
        rows, tx, hessian, residuals, weights = bootstrap.fit._bootstrap_data
        groups, levels = pd.factorize(bootstrap_data.iloc[rows].ctry1, sort=False)
        scores = np.zeros((len(levels), tx.shape[1]))
        np.add.at(scores, groups, tx * (residuals * weights)[:, None])
        add(case, "coefficients", bootstrap.coefficients)
        add(case, "hessian", hessian)
        add(case, "score_crossprod", scores.T @ scores)
        add(case, "n_clusters", [bootstrap.n_clusters])
        for field in ("draws", "vcov", "se", "p_value", "ci"):
            add(case, field, getattr(bootstrap, field))

    with open(output_path, "w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["case", "field", "i", "value"])
        writer.writerows(records)

    if reference_path is None:
        print(f"Python: {len(cases) + 3} models, {len(records)} numeric values written.")
        return

    reference = pd.read_csv(reference_path).set_index(["case", "field", "i"])
    actual = pd.read_csv(output_path).set_index(["case", "field", "i"])
    if set(reference.index) != set(actual.index):
        raise AssertionError(
            f"Different result fields or lengths: "
            f"R-only {list(reference.index.difference(actual.index))[:5]}, "
            f"Python-only {list(actual.index.difference(reference.index))[:5]}")
    actual = actual.reindex(reference.index)
    failures = []
    for (case, field), expected in reference.groupby(level=["case", "field"], sort=False):
        found = actual.loc[expected.index, "value"].to_numpy()
        expected = expected["value"].to_numpy()
        atol = 1e-12 if field in ("coef_table", "vcov", "confint", "coefficients") else 2e-6
        # R warm-starts the APPML inner fits; Python restarts them at each iteration.
        rtol = 2e-4 if case == "asymmetric_lower" else 2e-5
        if not np.allclose(found, expected, rtol=rtol, atol=atol, equal_nan=True):
            error = np.nanmax(np.abs(found - expected))
            failures.append(f"{case}/{field}: max absolute difference {error:.6g}")
    if failures:
        raise AssertionError("\n".join(failures))
    print(f"R and Python match: {len(cases) + 3} models, {len(records)} numeric values.")


if __name__ == "__main__":
    main(*sys.argv[1:])
