# Python prototype

From the repository root, create a virtual environment and install the package:

```sh
cd python
python -m venv .venv
source .venv/bin/activate
python -m pip install .
```

Run Python from the activated environment to use the package. Run `deactivate`
when finished; later, reactivate it with `source .venv/bin/activate`.
This avoids modifying an externally managed system Python.

Building requires a C++20 compiler, CMake, BLAS and LAPACK development libraries. The
Python uses nanobind to call the C++ functions.
The checkout uses symlinks for GLM headers shared with R, so Git must support
symlinks when building directly from the repository. Python source distributions
contain regular copies of those headers.

Model formulas must be like:
```
response ~ slopes | fixed effects | clusters
```
Without fixed effects, intercept is retained; with fixed
effects it is absorbed. Complete cases are used, including for weights and
offsets.

```python
import pandas
import numpy
import capybara

rose2004 = pandas.read_csv("datasets/rose2004.csv")
rose2004["trade"] = numpy.exp(rose2004["ltrade"])

fit1 = capybara.felm("ltrade ~ ldist + border | ctry1 + ctry2", rose2004)

fit2 = capybara.fepoisson("trade ~ ldist + border | ctry1 + ctry2", rose2004)

fit3 = capybara.fepoisson_asymmetric(
    "trade ~ ldist + border | ctry1 + ctry2", rose2004, expectile=0.1
)

fit4 = capybara.fenegbin("trade ~ ldist + border | ctry1 + ctry2", rose2004)

print(fit1.coefficients)
print(fit2.coefficients)
print(fit4.theta)

print(fit1.summary())
print(fit1.confint())

print(fit2.predict(rose2004, type="response"))
```

`feglm` supports `"gaussian"` (identity), `"poisson"` (log), `"binomial"`
(logit), `"probit"`, `"gamma"` (inverse), and `"inverse_gaussian"`
(inverse squared). `"Gamma"` and `"inverse.gaussian"` are also accepted.
`"tobit"` uses the Gaussian identity family, as in the R family mapping; it
does not fit a censored Tobit likelihood. The families use the same C++ GLM
solver as the R package. Binary
fixed-effect groups with only zeros or only ones are removed when separation
checking is enabled; other forms of binary separation are not detected.
`fenegbin` fits
negative-binomial models with the log link and estimates `theta` unless
`init_theta` is provided. The current negative-binomial C++ backend does not
apply offsets, so the Python wrapper rejects them.

For wild score bootstrap inference, fit the Poisson model once and specify
bootstrap clusters as a column name or a row-aligned vector:

```python
boot = capybara.fepoisson_wild_bootstrap(
    "trade ~ ldist | ctry1", rose2004, cluster="ctry1",
    B=999, weights_type="rademacher", seed=1
)
print(boot.summary())
print(boot.confint(level=0.9))
```

`weights_type` can be `"rademacher"`, `"mammen"`, or `"normal"`. With no
cluster, each observation receives its own wild weight. The result contains
the original `fit`, `coefficients`, `draws`, bootstrap `vcov`, `se`, `p_value`,
basic confidence intervals `ci`, `level`, and `n_clusters`. P-values are
unstudentized, unrestricted-score tests with a plus-one Monte Carlo correction;
no finite-cluster correction is applied. Collinear regressors are not supported.
NumPy's seeded random stream is reproducible but differs from R's.
Like the Python `fepoisson` API, this wrapper does not expose starting values
or R's `control` object; common fitting controls are keyword arguments.

`fepoisson_asymmetric` uses asymmetric residual weights for Poisson
expectile estimation. Set `expectile` between 0 and 1 (exclusive); `0.5`
returns the standard Poisson fit. `expectile_tol`, `expectile_iter_max`, and
`expectile_trace` control the outer reweighting loop. Its `ModelResult` also
provides `appml_weights`, `outer_converged`, `outer_iterations`,
`objective_function`, and `negative_residuals_share`.

Weights and offsets can be column names or row-aligned arrays.

Fitted values retain the original pandas index; separated observations have
missing fitted values and are listed in `result.separated`.
When a verified Poisson separation direction is available,
`result.separation_support` is a Series aligned to all input rows: positive
values indicate separation, other estimation-sample values are zero up to
numerical tolerance, and omitted rows are missing. It is `None` when no
verified direction is available.

The `vcov` argument accepts `"iid"`, `"hetero"`,
`"cluster"`, `"m-estimator"`, and `"dyadic"` (two entity columns).
To match current R behavior, a cluster in the formula is still used with
`vcov="iid"`; remove the cluster part for IID inference.
Linear-model p-values use the residual degrees of freedom and a t distribution;
confidence intervals use normal Wald critical values, as in R.
Fixed effects are available in `result.fixed_effects`. For new data, unseen
fixed-effect levels contribute zero, matching R. When an array offset was used
to fit, pass an `offset` array explicitly to `predict(newdata, offset=...)`.

This is not yet full R feature-parity: many control options are not exposed,
and models must include at least one structural regressor.

## R and Python comparison

Install the R version of capybara from this checkout, then, with the Python
environment activated, run:

```sh
./compare-r-python.sh
```

The R and Python runners independently read `datasets/rose2004.csv` and prepare
the same model cases. The script compares their outputs (including inference and
predictions), and checks R results against base R models. The asymmetric
Poisson cases use the full 1999 data to compare the 25% expectile against
standard Poisson, as in the R test. Their coefficient comparison uses a
relative tolerance of `2e-4`: R warm-starts the inner fits, while Python
restarts them. For the bootstrap comparison, R exports its wild weights so
both implementations can compare draws and inference despite using different
random streams. The script requires `Rscript` and the installed R package.

To run either side separately from `python/`:

```sh
Rscript tests/parity.R datasets/rose2004.csv r-results.csv r-weights.csv
python tests/parity.py datasets/rose2004.csv python-results.csv
```

Pass `r-results.csv r-weights.csv` as additional arguments to the Python
command to compare the results as well.
