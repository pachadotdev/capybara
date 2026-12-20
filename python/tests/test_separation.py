import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from capybara import fepoisson
from capybara._model import _fit


@pytest.fixture(scope="module")
def benchmarks():
    # Exported from data/correia2019.rda; the column union contains empty
    # columns for variables absent from individual benchmarks.
    path = Path(__file__).parent / "data" / "separation_benchmarks.csv"
    return pd.read_csv(path)


def benchmark_data(benchmarks, number):
    data = benchmarks[benchmarks["benchmark"] == f"bench{number}"]
    return data.drop(columns="benchmark").dropna(axis=1, how="all").reset_index(drop=True)


def benchmark_formula(data):
    xs = [name for name in data if name.startswith("x")]
    ids = [name for name in data if name.startswith("id")]
    if not xs:
        data["benchmark_constant"] = 1
        xs = ["benchmark_constant"]
    formula = "y ~ " + " + ".join(xs)
    if ids:
        formula += " | " + " + ".join(ids)
    return formula, xs, ids


@pytest.mark.parametrize("number", [2, 9])
def test_separation_benchmark(benchmarks, number):
    data = benchmark_data(benchmarks, number)
    formula, _, _ = benchmark_formula(data)
    fit = fepoisson(formula, data)
    expected = data["separated"].to_numpy(dtype=bool)
    np.testing.assert_array_equal(data.index.isin(fit.separated), expected)
    if expected.any():
        np.testing.assert_array_equal(fit.separation_support > 0, expected)
    else:
        assert fit.separation_support is None


@pytest.mark.skipif(os.getenv("CAPYBARA_FULL_TESTING") != "yes",
                    reason="set CAPYBARA_FULL_TESTING=yes for all separation benchmarks")
@pytest.mark.parametrize("number", range(1, 18))
@pytest.mark.parametrize("method", ["combined", "relu"])
def test_full_separation_benchmarks(benchmarks, number, method):
    data = benchmark_data(benchmarks, number)
    formula, xs, ids = benchmark_formula(data)
    fit = _fit(formula, data, "poisson", None, None, None, 1e-6, 1e-6, 50, True,
               _sep_use_simplex=method == "combined", _sep_use_mu=method == "combined",
               _sep_zero_tol=1e-10 if number == 7 else 1e-8,
               _sep_max_iter=1000 if number == 7 else 200)
    expected = data["separated"].to_numpy(dtype=bool)
    np.testing.assert_array_equal(data.index.isin(fit.separated), expected)
    if expected.any():
        support = fit.separation_support
        assert support is not None
        np.testing.assert_array_equal(support > 0, expected)
        design = [np.ones(len(data)), *(data[x].to_numpy() for x in xs)]
        for name in ids:
            design.extend(pd.get_dummies(data[name], dtype=float).to_numpy().T)
        design = np.column_stack(design)
        residual = support.to_numpy() - design @ np.linalg.lstsq(
            design, support.to_numpy(), rcond=None)[0]
        total = support.to_numpy() - support.mean()
        assert residual @ residual <= 1e-3 * (total @ total)
