#ifndef CAPYBARA_FEPOISSON_WILD_BOOTSTRAP_H
#define CAPYBARA_FEPOISSON_WILD_BOOTSTRAP_H

namespace capybara {

struct WildBootstrapResult {
  mat draws;
  mat vcov;
  vec p_value;
  mat ci;
};

inline double wild_quantile(const vec &sorted, double prob) {
  const double index = (sorted.n_elem - 1) * prob;
  const uword lo = static_cast<uword>(std::floor(index));
  const uword hi = static_cast<uword>(std::ceil(index));
  const double h = index - lo;
  return (1.0 - h) * sorted(lo) + h * sorted(hi);
}

inline WildBootstrapResult
wild_score_bootstrap(const mat &mx, const vec &resid, const vec &weights,
                     const mat &hessian, const int *groups, int G,
                     const vec &beta, int B, double level,
                     const std::string &weights_type) {
  const uword n = mx.n_rows;
  const uword p = mx.n_cols;
  mat scores(G, p, fill::zeros);
  for (uword i = 0; i < n; ++i) {
    const double r = resid(i) * (weights.n_elem ? weights(i) : 1.0);
    if (!std::isfinite(r) || groups[i] < 1 || groups[i] > G) {
      python::raise_error("Non-finite or invalid bootstrap scores");
    }
    for (uword j = 0; j < p; ++j) {
      const double x = mx(i, j);
      if (!std::isfinite(x))
        python::raise_error("Non-finite bootstrap design matrix");
      scores(groups[i] - 1, j) += x * r;
    }
  }

  mat influence;
  if (!hessian.is_finite() ||
      !solve(influence, hessian, scores.t(), solve_opts::no_approx) ||
      !influence.is_finite()) {
    python::raise_error("Cannot solve the bootstrap Hessian system");
  }

  WildBootstrapResult result;
  result.draws.set_size(B, p);
  result.p_value.zeros(p);
  result.ci.set_size(p, 2);
  vec wild(G);
  const double s5 = std::sqrt(5.0);
  for (int b = 0; b < B; ++b) {
    GetRNGstate();
    for (int g = 0; g < G; ++g) {
      if (weights_type == "rademacher") {
        wild(g) = R_unif_index(2.0) == 0 ? -1.0 : 1.0;
      } else if (weights_type == "mammen") {
        wild(g) = unif_rand() < (s5 + 1.0) / (2.0 * s5) ? -(s5 - 1.0) / 2.0
                                                        : (s5 + 1.0) / 2.0;
      } else {
        wild(g) = norm_rand();
      }
    }
    PutRNGstate();
    result.draws.row(b) = (influence * wild).t();
    if (b % 128 == 0)
      R_CheckUserInterrupt();
  }

  for (uword j = 0; j < p; ++j) {
    vec sorted = sort(result.draws.col(j));
    result.ci(j, 0) = beta(j) - wild_quantile(sorted, (1.0 + level) / 2.0);
    result.ci(j, 1) = beta(j) - wild_quantile(sorted, (1.0 - level) / 2.0);
    for (int b = 0; b < B; ++b) {
      const double delta = result.draws(b, j);
      result.p_value(j) += std::abs(delta) >= std::abs(beta(j));
      result.draws(b, j) = delta + beta(j);
    }
    result.p_value(j) = (result.p_value(j) + 1.0) / (B + 1.0);
  }
  result.vcov = cov(result.draws);
  return result;
}

} // namespace capybara

#endif // CAPYBARA_FEPOISSON_WILD_BOOTSTRAP_H
