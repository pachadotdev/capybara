import csv
import sys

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


def main(data_path, output_path, reference_path=None):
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
        for name, effect in fit.fixed_effects.items():
            add(case, f"fe_{name}", effect.sort_index(key=lambda x: x.map(str)))

    lower = asym_fits["asymmetric_lower"]
    baseline = asym_fits["asymmetric_baseline"]
    assert lower.outer_converged
    assert lower.coefficients.iloc[0] < baseline.coefficients.iloc[0]

    with open(output_path, "w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["case", "field", "i", "value"])
        writer.writerows(records)

    if reference_path is None:
        print(f"Python: {len(cases)} models, {len(records)} numeric values written.")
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
    print(f"R and Python match: {len(cases)} models, {len(records)} numeric values.")


if __name__ == "__main__":
    main(*sys.argv[1:])
