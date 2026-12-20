#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include <armadillo.hpp>
#include <cmath>
#include <optional>
#include <set>
#include <string>
#include <unordered_map>
#include <unordered_set>

namespace nb = nanobind;
using namespace arma;

namespace python {
template <typename... Args>
[[noreturn]] void raise_error(const char *format, Args... args) {
  PyErr_Format(PyExc_RuntimeError, format, args...);
  throw nb::python_error();
}

template <typename... Args>
inline void message(const char *format, Args... args) {
  PySys_WriteStderr(format, args...);
}

inline void message(const std::string &text) {
  PySys_WriteStderr("%s", text.c_str());
}
}

namespace cpp4r {
template <typename... Args>
[[noreturn]] void stop(const char *format, Args... args) {
  python::raise_error(format, args...);
}
using python::message;
}
using cpp4r::stop;

inline void check_user_interrupt() {
  if (PyErr_CheckSignals() != 0)
    throw nb::python_error();
}

#include "modules/00_py_arma_bridge.h"
#include "modules/01_01_center_helpers.h"
#include "modules/01_02_center_acceleration.h"
#include "modules/01_03_center_stammann.h"
#include "modules/01_04_center_berge.h"
#include "modules/01_05_center.h"
#include "modules/02_chol.h"
#include "modules/03_beta.h"
#include "modules/04_alpha.h"
#include "modules/05_01_separation_helpers.h"
#include "modules/05_02_separation_relu.h"
#include "modules/05_03_separation_simplex.h"
#include "modules/05_04_separation.h"
#include "modules/06_01_fit_helpers.h"
#include "modules/06_02_fit_deviance.h"
#include "modules/06_03_fit_links.h"
#include "modules/06_04_fit_drop.h"
#include "modules/06_05_fit_vcov.h"
#include "modules/06_06_fit_sums.h"
#include "modules/07_lm.h"
#include "modules/08_glm.h"
#include "modules/09_negbin.h"

using Vector = nb::ndarray<nb::numpy, const double, nb::ndim<1>, nb::c_contig>;
using Matrix = nb::ndarray<nb::numpy, const double, nb::ndim<2>, nb::f_contig>;
using Codes = nb::ndarray<nb::numpy, const int64_t, nb::ndim<1>, nb::c_contig>;

static nb::object array(const mat &value) {
  double *data = new double[value.n_elem];
  std::copy(value.begin(), value.end(), data);
  nb::capsule owner(data, [](void *p) noexcept { delete[] static_cast<double *>(p); });
  return nb::ndarray<nb::numpy, double, nb::ndim<2>, nb::f_contig>(
      data, {value.n_rows, value.n_cols}, owner).cast();
}

static nb::object array(const vec &value) {
  double *data = new double[value.n_elem];
  std::copy(value.begin(), value.end(), data);
  nb::capsule owner(data, [](void *p) noexcept { delete[] static_cast<double *>(p); });
  return nb::ndarray<nb::numpy, double, nb::ndim<1>>(
      data, {value.n_elem}, owner).cast();
}

static CapybaraParameters parameters(double dev_tol, double center_tol,
                                     size_t iter_max, bool check_separation) {
  CapybaraParameters p{};
  p.dev_tol = dev_tol;
  p.center_tol = center_tol;
  p.collin_tol = 1e-8;
  p.step_halving_factor = 0.5;
  p.alpha_tol = 1e-5;
  p.sep_tol = 1e-8;
  p.sep_zero_tol = 1e-8;
  p.sep_mu_tol = 1e-6;
  p.sep_max_iter = 200;
  p.sep_simplex_max_iter = 2000;
  p.check_separation = check_separation;
  p.sep_use_relu = p.sep_use_simplex = p.sep_use_mu = true;
  p.iter_max = iter_max;
  p.iter_center_max = 10000;
  p.iter_inner_max = 50;
  p.iter_alpha_max = 10000;
  p.return_fe = true;
  p.keep_tx = false;
  p.return_hessian = true;
  p.step_halving_memory = 0.9;
  p.max_step_halving = 2;
  p.start_inner_tol = 1e-5;
  p.grand_acc_period = 4;
  p.centering = "berge";
  p.expectile_tol = 1e-12;
  p.expectile_iter_max = 50;
  return p;
}

static field<uvec> groups(const Codes &codes, uword count) {
  std::vector<std::vector<uword>> indices(count);
  for (size_t i = 0; i < codes.shape(0); ++i)
    indices.at(static_cast<size_t>(codes.data()[i])).push_back(i);
  field<uvec> out(count);
  for (uword i = 0; i < count; ++i)
    out(i) = uvec(indices[i]);
  return out;
}

static nb::list fixed_effects(const field<vec> &values) {
  nb::list out;
  for (uword i = 0; i < values.n_elem; ++i)
    out.append(array(values(i)));
  return out;
}

static nb::dict fit(Matrix x_in, Vector y_in, Vector w_in, Vector offset_in,
                    const std::vector<Codes> &codes,
                    const std::vector<Codes> &cluster_codes,
                    const std::string &vcov_type, const std::string &family,
                    bool intercept, double dev_tol, double center_tol,
                    size_t iter_max, bool check_separation, bool keep_tx,
                    double init_theta, bool sep_use_simplex, bool sep_use_mu,
                    double sep_zero_tol, size_t sep_max_iter) {
  const size_t n = y_in.shape(0);
  mat X(x_in.data(), n, x_in.shape(1));
  vec y(y_in.data(), n);
  vec w(w_in.data(), n);
  vec offset(offset_in.data(), n);
  capybara::FlatFEMap fe;
  fe.K = codes.size();
  fe.n_obs = n;
  fe.fe_map.resize(fe.K);
  fe.n_groups.resize(fe.K);
  for (size_t k = 0; k < fe.K; ++k) {
    fe.fe_map[k].resize(n);
    uword max_code = 0;
    for (size_t i = 0; i < n; ++i) {
      auto code = static_cast<uword>(codes[k].data()[i]);
      fe.fe_map[k][i] = code;
      max_code = std::max(max_code, code);
    }
    fe.n_groups[k] = max_code + 1;
  }
  fe.structure_built = fe.K > 0;
  fe.update_weights(w);
  auto p = parameters(dev_tol, center_tol, iter_max, check_separation);
  p.keep_tx = keep_tx;
  p.sep_use_simplex = sep_use_simplex;
  p.sep_use_mu = sep_use_mu;
  p.sep_zero_tol = sep_zero_tol;
  p.sep_max_iter = sep_max_iter;
  p.vcov_type = vcov_type == "dyadic" ? "m-estimator-dyadic" : vcov_type;
  field<uvec> cluster, entity1, entity2;
  const field<uvec> *cluster_ptr = nullptr, *entity1_ptr = nullptr,
                    *entity2_ptr = nullptr;
  if (!cluster_codes.empty() && vcov_type != "hetero") {
    uword n_groups = 0;
    for (const auto &column : cluster_codes)
      for (size_t i = 0; i < n; ++i)
        n_groups = std::max(n_groups, static_cast<uword>(column.data()[i]) + 1);
    if (vcov_type == "dyadic") {
      entity1 = groups(cluster_codes[0], n_groups);
      entity2 = groups(cluster_codes[1], n_groups);
      entity1_ptr = &entity1;
      entity2_ptr = &entity2;
    } else {
      cluster = groups(cluster_codes[0], n_groups);
      cluster_ptr = &cluster;
    }
  }
  nb::dict out;
  if (family == "linear") {
    auto result = capybara::felm_fit(X, y, w, fe, p, nullptr, cluster_ptr, false,
                                     0.0, entity1_ptr, entity2_ptr, intercept, !intercept);
    out["coef_table"] = array(result.coef_table);
    out["vcov"] = array(result.vcov);
    out["fitted_values"] = array(result.fitted_values);
    out["residuals"] = array(result.residuals);
    out["converged"] = result.success;
    out["df_residual"] = result.df_residual;
    out["r_squared"] = result.r_squared;
    out["adj_r_squared"] = result.adj_r_squared;
    out["fixed_effects"] = fixed_effects(result.fixed_effects);
  } else if (family == "negative_binomial") {
    auto result = capybara::fenegbin_fit(
        X, y, w, fe, p, offset, init_theta, nullptr, !intercept, intercept);
    if (!result.conv) {
      result.coef_table.cols(1, 3).fill(datum::nan);
      result.vcov.fill(datum::nan);
    }
    if (result.coef_status.n_elem == result.coef_table.n_rows) {
      for (uword i = 0; i < result.coef_status.n_elem; ++i) {
        if (result.coef_status(i) == 0)
          result.coef_table.row(i).fill(datum::nan);
      }
      if (result.vcov.n_rows != result.coef_table.n_rows) {
        uvec keep = find(result.coef_status != 0);
        mat expanded(result.coef_table.n_rows, result.coef_table.n_rows,
                     fill::value(datum::nan));
        if (keep.n_elem == result.vcov.n_rows && keep.n_elem > 0)
          expanded.submat(keep, keep) = result.vcov;
        result.vcov = std::move(expanded);
      }
    }
    out["coef_table"] = array(result.coef_table);
    out["vcov"] = array(result.vcov);
    out["fitted_values"] = array(result.fitted_values);
    out["eta"] = array(result.eta);
    out["converged"] = result.conv;
    out["iterations"] = result.iter + 1;
    out["deviance"] = result.deviance;
    out["null_deviance"] = result.null_deviance;
    out["fixed_effects"] = fixed_effects(result.fixed_effects);
    out["theta"] = result.theta;
    out["outer_iterations"] = result.iter_outer;
    out["outer_converged"] = result.conv_outer;
    std::vector<size_t> separated(result.separated_obs.begin(),
                                  result.separated_obs.end());
    out["separated"] = nb::cast(separated);
  } else {
    vec beta(X.n_cols, fill::zeros), eta;
    const auto family_type = capybara::get_family_type(family);
    if (family_type == capybara::UNKNOWN || family_type == capybara::NEG_BIN)
      python::raise_error("Unknown GLM family: %s", family.c_str());
    auto result = capybara::feglm_fit(
        beta, eta, y, X, w, 0.0, family_type,
        fe, p, nullptr, cluster_ptr, &offset, false, entity1_ptr, entity2_ptr, false,
        !intercept, intercept);
    if (!result.conv) {
      result.coef_table.cols(1, 3).fill(datum::nan);
      result.vcov.fill(datum::nan);
    }
    if (result.coef_status.n_elem == result.coef_table.n_rows) {
      for (uword i = 0; i < result.coef_status.n_elem; ++i) {
        if (result.coef_status(i) == 0)
          result.coef_table.row(i).fill(datum::nan);
      }
      if (result.vcov.n_rows != result.coef_table.n_rows) {
        uvec keep = find(result.coef_status != 0);
        mat expanded(result.coef_table.n_rows, result.coef_table.n_rows,
                     fill::value(datum::nan));
        if (keep.n_elem == result.vcov.n_rows && keep.n_elem > 0)
          expanded.submat(keep, keep) = result.vcov;
        result.vcov = std::move(expanded);
      }
    }
    out["coef_table"] = array(result.coef_table);
    out["vcov"] = array(result.vcov);
    out["fitted_values"] = array(result.fitted_values);
    out["eta"] = array(result.eta);
    out["converged"] = result.conv;
    out["iterations"] = result.iter + 1;
    out["deviance"] = result.deviance;
    out["null_deviance"] = result.null_deviance;
    out["r_squared"] = result.r_squared;
    out["fixed_effects"] = fixed_effects(result.fixed_effects);
    if (keep_tx && result.conv && result.has_tx) {
      out["tx"] = array(result.TX);
      out["hessian"] = array(result.hessian);
    }
    std::vector<size_t> separated(result.separated_obs.begin(), result.separated_obs.end());
    out["separated"] = nb::cast(separated);
    if (result.separation_support.n_elem > 0)
      out["separation_support"] = array(result.separation_support);
  }
  return out;
}

static nb::object inverse_link(Vector eta_in, const std::string &family) {
  const auto family_type = family == "linear"
                               ? capybara::GAUSSIAN
                               : capybara::get_family_type(family);
  if (family_type == capybara::UNKNOWN)
    python::raise_error("Unknown GLM family: %s", family.c_str());
  const vec eta(eta_in.data(), eta_in.shape(0));
  return array(capybara::link_inv(eta, family_type));
}

NB_MODULE(_core, m) {
  m.def("fit", &fit);
  m.def("inverse_link", &inverse_link);
}
