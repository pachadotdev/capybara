#if defined(__FAST_MATH__) || defined(__FINITE_MATH_ONLY__) ||                 \
    defined(__ARM_FEATURE_FMA)
#ifndef ARMA_DONT_PRINT_FAST_MATH_WARNING
#define ARMA_DONT_PRINT_FAST_MATH_WARNING
#endif
#endif

#include <armadillo4r.hpp>

#include <optional>
#include <regex>
#include <set>
#include <string>
#include <unordered_map>
#include <unordered_set>

#ifdef CAPYBARA_DEBUG
#include <chrono>
#include <fstream>
#include <sstream>
#if defined(__unix__) || defined(__unix) || defined(__APPLE__)
#include <sys/resource.h>
#include <unistd.h>
#endif
#ifdef _WIN32
#include <psapi.h>
#include <windows.h>
#endif
#endif

using cpp4r::doubles;
using cpp4r::doubles_matrix;
using cpp4r::integers;
using cpp4r::list;
using cpp4r::strings;

// Configure OpenMP threads from configure-time macro
namespace capybara {
#ifdef _OPENMP
#include <omp.h>
#endif

#ifdef _OPENMP
#ifndef CAPYBARA_DEFAULT_OMP_THREADS
#define CAPYBARA_DEFAULT_OMP_THREADS -1
#endif
inline void set_omp_threads_from_config() {
  static bool done = false;
  if (!done) {
#if defined(_OPENMP) && (CAPYBARA_DEFAULT_OMP_THREADS > 0)
    omp_set_num_threads(CAPYBARA_DEFAULT_OMP_THREADS);
#endif
    done = true;
  }
}
#endif

#ifdef CAPYBARA_DEBUG
// Get current memory usage in MB
inline double get_memory_usage_mb() {
#if defined(__linux__)
  // Linux: read from /proc/self/status for RSS (Resident Set Size)
  std::ifstream status_file("/proc/self/status");
  std::string line;
  while (std::getline(status_file, line)) {
    if (line.substr(0, 6) == "VmRSS:") {
      std::istringstream iss(line);
      std::string label;
      long mem_kb;
      std::string unit;
      iss >> label >> mem_kb >> unit;
      return mem_kb / 1024.0; // Convert KB to MB
    }
  }
  return -1.0; // Could not read
#elif defined(__APPLE__)
  // macOS: use getrusage
  struct rusage usage;
  if (getrusage(RUSAGE_SELF, &usage) == 0) {
    // ru_maxrss is in bytes on macOS
    return usage.ru_maxrss / (1024.0 * 1024.0); // Convert bytes to MB
  }
  return -1.0;
#elif defined(_WIN32)
  // Windows: use GetProcessMemoryInfo
  PROCESS_MEMORY_COUNTERS_EX pmc;
  if (GetProcessMemoryInfo(GetCurrentProcess(), (PROCESS_MEMORY_COUNTERS *)&pmc,
                           sizeof(pmc))) {
    return pmc.WorkingSetSize / (1024.0 * 1024.0); // Convert bytes to MB
  }
  return -1.0;
#else
  // Unsupported platform
  return -1.0;
#endif
}
#endif

} // namespace capybara

#include "modules/00_r_arma_bridge.h"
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
#include "modules/10_fepoisson_asymmetric.h"

#include "modules/11_formula_parser.h"

using LMResult = capybara::InferenceLM;
using GLMResult = capybara::InferenceGLM;
using NegBinResult = capybara::InferenceNegBin;

[[cpp4r::register]] doubles_matrix<>
center_variables_(const doubles_matrix<> &V_r, const doubles &w_r,
                  const list &fe_codes, const double &tol,
                  const size_t &max_iter, const size_t &grand_acc_period) {
  mat V = as_mat(V_r);
  vec w = as_col(w_r);

  capybara::FlatFEMap map = R_codes_to_FlatFEMap(fe_codes);
  map.update_weights(w);
  capybara::center_variables(V, w, map, tol, max_iter, grand_acc_period);

  return as_doubles_matrix(V);
}

[[cpp4r::register]] list felm_fit_(const std::string &formula_str, SEXP df,
                                   const doubles &w_r, const list &control) {
  CapybaraParameters params(control);

  // Build matrices directly from formula + data.frame
  const double *weights_ptr = (w_r.size() > 0) ? REAL(w_r) : nullptr;
  size_t weights_len = w_r.size();

  capybara::FormulaMatrixResult fm = capybara::build_matrix_from_formula(
      formula_str, df, weights_ptr, weights_len);

  if (!fm.valid) {
    Rf_error("Formula error: %s", fm.error.c_str());
  }

  // Build weights vector
  vec w;
  if (weights_ptr != nullptr) {
    w.set_size(fm.keep_idx.n_elem);
    for (size_t i = 0; i < fm.keep_idx.n_elem; ++i) {
      w[i] = weights_ptr[fm.keep_idx[i]];
    }
  } else {
    w.ones(fm.keep_idx.n_elem);
  }

  // Update FE map weights
  if (fm.fe_map.structure_built) {
    fm.fe_map.update_weights(w);
  }

  // Build cluster groups from formula's cluster_vars
  const field<uvec> *cluster_ptr = nullptr;
  field<uvec> cluster_groups;
  field<uvec> entity1_groups, entity2_groups;
  const field<uvec> *entity1_ptr = nullptr;
  const field<uvec> *entity2_ptr = nullptr;

  size_t n_cluster_vars = fm.cluster_vars.size();
  if (n_cluster_vars >= 2 && (params.vcov_type == "m-estimator-dyadic" ||
                              params.vcov_type == "two-way")) {
    // Dyadic or two-way clustering: use first two cluster vars as entities
    SEXP names = Rf_getAttrib(df, R_NamesSymbol);
    std::unordered_map<std::string, int> col_idx;
    for (int i = 0; i < Rf_length(names); ++i) {
      col_idx[CHAR(STRING_ELT(names, i))] = i;
    }

    SEXP col1 = VECTOR_ELT(df, col_idx[fm.cluster_vars[0]]);
    SEXP col2 = VECTOR_ELT(df, col_idx[fm.cluster_vars[1]]);
    build_aligned_entity_groups(col1, col2, fm.keep_idx, entity1_groups,
                                entity2_groups);
    entity1_ptr = &entity1_groups;
    entity2_ptr = &entity2_groups;
  } else if (n_cluster_vars >= 1) {
    // Single cluster variable
    SEXP names = Rf_getAttrib(df, R_NamesSymbol);
    int cl_idx = -1;
    for (int i = 0; i < Rf_length(names); ++i) {
      if (CHAR(STRING_ELT(names, i)) == fm.cluster_vars[0]) {
        cl_idx = i;
        break;
      }
    }
    if (cl_idx >= 0) {
      cluster_groups =
          build_cluster_groups(VECTOR_ELT(df, cl_idx), fm.keep_idx);
      cluster_ptr = &cluster_groups;
    }
  }

  // Fit the model
  capybara::InferenceLM result = capybara::felm_fit(
      fm.X, fm.y, w, fm.fe_map, params, nullptr, cluster_ptr, false, 0.0,
      entity1_ptr, entity2_ptr, fm.has_intercept_column, fm.suppress_intercept);

  // Replace collinear coefficients with NA
  uvec collinear_mask = (result.coef_status == 0);
  if (any(collinear_mask)) {
    for (uword i = 0; i < result.coef_table.n_rows; ++i) {
      if (collinear_mask(i)) {
        for (uword j = 0; j < result.coef_table.n_cols; ++j) {
          result.coef_table(i, j) = NA_REAL;
        }
      }
    }
  }

  // Build return list
  auto ret = writable::list(
      {"fitted_values"_nm = as_doubles(result.fitted_values),
       "residuals"_nm = as_doubles(result.residuals),
       "weights"_nm = as_doubles(result.weights),
       "vcov"_nm = as_doubles_matrix(result.vcov),
       "coef_table"_nm = as_doubles_matrix(result.coef_table),
       "r_squared"_nm = result.r_squared,
       "adj_r_squared"_nm = result.adj_r_squared,
       "df_residual"_nm = result.df_residual,
       "coef_status"_nm = as_integers(result.coef_status),
       "success"_nm = result.success, "has_fe"_nm = result.has_fe});

  // Conditionally include hessian
  if (params.return_hessian) {
    ret.push_back({"hessian"_nm = as_doubles_matrix(result.hessian)});
  }

  // Add fixed effects if computed
  if (result.has_fe && result.fixed_effects.n_elem > 0) {
    size_t K = fm.fe_map.K;
    writable::list fe_list(K);
    writable::strings fe_list_names(K);

    for (size_t k = 0; k < K; ++k) {
      writable::doubles fe_values = as_doubles(result.fixed_effects(k));

      if (k < fm.fe_levels.n_elem && fm.fe_levels(k).n_elem > 0) {
        writable::strings level_names(fm.fe_levels(k).n_elem);
        for (size_t j = 0; j < fm.fe_levels(k).n_elem; ++j) {
          if (!fm.fe_levels(k)(j).empty()) {
            level_names[j] = fm.fe_levels(k)(j);
          } else {
            level_names[j] = std::to_string(j + 1);
          }
        }
        fe_values.attr("names") = level_names;
      }

      fe_list[k] = fe_values;

      if (k < fm.fe_names.n_elem && !fm.fe_names(k).empty()) {
        fe_list_names[k] = fm.fe_names(k);
      } else {
        fe_list_names[k] = std::to_string(k + 1);
      }
    }

    fe_list.names() = fe_list_names;
    ret.push_back({"fixed_effects"_nm = fe_list});
  }

  if (!result.iterations.is_empty()) {
    ret.push_back({"iterations"_nm = as_integers(result.iterations)});
  }

  if (params.keep_tx && result.has_tx) {
    ret.push_back({"tx"_nm = as_doubles_matrix(result.TX)});
    // Store working residuals for vcov recomputation without needing keep_data
    ret.push_back({"working_residuals"_nm = as_doubles(result.residuals)});
  }

  // Add term names
  size_t p = fm.term_names.size();
  writable::strings term_names_r(p);
  for (size_t i = 0; i < p; ++i) {
    term_names_r[i] = fm.term_names[i];
  }
  ret.push_back({"term_names"_nm = term_names_r});

  // Add observation indices (1-based for R) and metadata
  writable::integers obs_idx_r(fm.keep_idx.n_elem);
  for (size_t i = 0; i < fm.keep_idx.n_elem; ++i) {
    obs_idx_r[i] = static_cast<int>(fm.keep_idx[i] + 1);
  }
  ret.push_back({"obs_indices"_nm = obs_idx_r});
  ret.push_back({"nobs_used"_nm = writable::integers(
                     {static_cast<int>(fm.keep_idx.n_elem)})});

  // Add FE metadata
  size_t K = fm.fe_names.n_elem;
  writable::list nms_fe_list(K);
  writable::strings nms_fe_names(K);
  for (size_t k = 0; k < K; ++k) {
    writable::strings lvls(fm.fe_levels(k).n_elem);
    for (size_t j = 0; j < fm.fe_levels(k).n_elem; ++j) {
      lvls[j] = fm.fe_levels(k)(j);
    }
    nms_fe_list[k] = lvls;
    nms_fe_names[k] = fm.fe_names(k);
  }
  nms_fe_list.names() = nms_fe_names;
  ret.push_back({"nms_fe"_nm = nms_fe_list});

  writable::integers fe_lvl_counts(K);
  for (size_t k = 0; k < K; ++k) {
    fe_lvl_counts[k] = static_cast<int>(fm.fe_levels(k).n_elem);
  }
  fe_lvl_counts.attr("names") = nms_fe_names;
  ret.push_back({"fe_levels"_nm = fe_lvl_counts});

  return ret;
}

[[cpp4r::register]] list
feglm_fit_(const std::string &formula_str, SEXP df, const doubles &beta_r,
           const doubles &eta_r, const doubles &wt_r, const doubles &offset_r,
           const double &theta, const std::string &family,
           const list &control) {
  CapybaraParameters params(control);

  // Build matrices directly from formula + data.frame
  const double *weights_ptr = (wt_r.size() > 0) ? REAL(wt_r) : nullptr;
  size_t weights_len = wt_r.size();

  capybara::FormulaMatrixResult fm = capybara::build_matrix_from_formula(
      formula_str, df, weights_ptr, weights_len);

  if (!fm.valid) {
    Rf_error("Formula error: %s", fm.error.c_str());
  }

  size_t n_valid = fm.keep_idx.n_elem;
  size_t N_orig =
      static_cast<size_t>(Rf_xlength(VECTOR_ELT(df, 0))); // Original row count
  bool all_valid = (n_valid == N_orig);

  // Build weights vector
  vec w;
  if (weights_ptr != nullptr) {
    w.set_size(n_valid);
    for (size_t i = 0; i < n_valid; ++i) {
      w[i] = weights_ptr[fm.keep_idx[i]];
    }
  } else {
    w.ones(n_valid);
  }

  // Update FE map weights
  if (fm.fe_map.structure_built) {
    fm.fe_map.update_weights(w);
  }

  std::string fam = capybara::tidy_family(family);
  capybara::Family family_type = capybara::get_family_type(fam);

  // Handle beta/eta: if provided, subset to match clean data
  vec beta = as_col(beta_r);
  vec eta;
  if (eta_r.size() > 0) {
    if (all_valid) {
      eta = as_col(eta_r);
    } else {
      eta.set_size(n_valid);
      for (size_t i = 0; i < n_valid; ++i) {
        eta(i) =
            static_cast<double>(eta_r[static_cast<R_xlen_t>(fm.keep_idx[i])]);
      }
    }
  } else {
    eta.set_size(0);
  }

  // Handle offset
  vec offset;
  if (offset_r.size() == 0) {
    offset.zeros(n_valid);
  } else if (all_valid) {
    offset = as_col(offset_r);
    uvec bad_offset = find_nonfinite(offset);
    if (bad_offset.n_elem > 0) {
      offset.elem(bad_offset).zeros();
    }
  } else {
    offset.set_size(n_valid);
    for (size_t i = 0; i < n_valid; ++i) {
      offset(i) =
          static_cast<double>(offset_r[static_cast<R_xlen_t>(fm.keep_idx[i])]);
    }
    uvec bad_offset = find_nonfinite(offset);
    if (bad_offset.n_elem > 0) {
      offset.elem(bad_offset).zeros();
    }
  }

  // Add offset to eta
  if (eta.n_elem > 0) {
    eta += offset;
  }

  // Safety net for non-finite eta values
  if (eta.n_elem > 0) {
    uvec bad_eta = find_nonfinite(eta);
    if (bad_eta.n_elem > 0) {
      double y_mean = mean(fm.y);
      double safe_eta = std::log(y_mean + 0.1);
      if (!std::isfinite(safe_eta))
        safe_eta = 0.0;
      eta.elem(bad_eta).fill(safe_eta);
    }
  }

  const vec *offset_ptr = (any(offset != 0.0)) ? &offset : nullptr;

  // Build cluster groups from formula's cluster_vars
  const field<uvec> *cluster_ptr = nullptr;
  field<uvec> cluster_groups;
  field<uvec> entity1_groups, entity2_groups;
  const field<uvec> *entity1_ptr = nullptr;
  const field<uvec> *entity2_ptr = nullptr;

  size_t n_cluster_vars = fm.cluster_vars.size();
  if (n_cluster_vars >= 2 && (params.vcov_type == "m-estimator-dyadic" ||
                              params.vcov_type == "two-way")) {
    SEXP names = Rf_getAttrib(df, R_NamesSymbol);
    std::unordered_map<std::string, int> col_idx;
    for (int i = 0; i < Rf_length(names); ++i) {
      col_idx[CHAR(STRING_ELT(names, i))] = i;
    }

    SEXP col1 = VECTOR_ELT(df, col_idx[fm.cluster_vars[0]]);
    SEXP col2 = VECTOR_ELT(df, col_idx[fm.cluster_vars[1]]);
    build_aligned_entity_groups(col1, col2, fm.keep_idx, entity1_groups,
                                entity2_groups);
    entity1_ptr = &entity1_groups;
    entity2_ptr = &entity2_groups;
  } else if (n_cluster_vars >= 1) {
    SEXP names = Rf_getAttrib(df, R_NamesSymbol);
    int cl_idx = -1;
    for (int i = 0; i < Rf_length(names); ++i) {
      if (CHAR(STRING_ELT(names, i)) == fm.cluster_vars[0]) {
        cl_idx = i;
        break;
      }
    }
    if (cl_idx >= 0) {
      cluster_groups =
          build_cluster_groups(VECTOR_ELT(df, cl_idx), fm.keep_idx);
      cluster_ptr = &cluster_groups;
    }
  }

  capybara::InferenceGLM result = capybara::feglm_fit(
      beta, eta, fm.y, fm.X, w, theta, family_type, fm.fe_map, params, nullptr,
      cluster_ptr, offset_ptr, false, entity1_ptr, entity2_ptr, false,
      fm.suppress_intercept, fm.has_intercept_column);

  // Replace collinear coefficients with NA
  uvec collinear_mask = (result.coef_status == 0);
  if (any(collinear_mask)) {
    for (uword i = 0; i < result.coef_table.n_rows; ++i) {
      if (collinear_mask(i)) {
        for (uword j = 0; j < result.coef_table.n_cols; ++j) {
          result.coef_table(i, j) = NA_REAL;
        }
      }
    }
  }

  auto out = writable::list(
      {"eta"_nm = as_doubles(result.eta),
       "fitted_values"_nm = as_doubles(result.fitted_values),
       "weights"_nm = as_doubles(result.weights),
       "vcov"_nm = as_doubles_matrix(result.vcov),
       "coef_table"_nm = as_doubles_matrix(result.coef_table),
       "deviance"_nm = writable::doubles({result.deviance}),
       "null_deviance"_nm = writable::doubles({result.null_deviance}),
       "conv"_nm = writable::logicals({cpp4r::r_bool(result.conv)}),
       "iter"_nm = writable::integers({static_cast<int>(result.iter + 1)})});

  if (params.return_hessian) {
    out.push_back({"hessian"_nm = as_doubles_matrix(result.hessian)});
  }

  if (family_type == capybara::POISSON && result.r_squared > 0.0) {
    out.push_back({"r_squared"_nm = result.r_squared});
  }

  if (result.has_separation) {
    out.push_back(
        {"has_separation"_nm = writable::logicals({cpp4r::r_bool(true)})});
    vec separated_obs_r(result.separated_obs.n_elem);
    for (size_t i = 0; i < result.separated_obs.n_elem; ++i) {
      separated_obs_r(i) = static_cast<double>(result.separated_obs(i) + 1);
    }
    out.push_back({"separated_obs"_nm = as_doubles(separated_obs_r)});
    if (result.separation_support.n_elem > 0) {
      out.push_back(
          {"separation_support"_nm = as_doubles(result.separation_support)});
    }
  }

  if (result.has_fe && result.fixed_effects.n_elem > 0) {
    size_t K = fm.fe_map.K;
    writable::list fe_list(K);
    writable::strings fe_list_names(K);

    for (size_t k = 0; k < K; ++k) {
      writable::doubles fe_values = as_doubles(result.fixed_effects(k));

      if (k < fm.fe_levels.n_elem && fm.fe_levels(k).n_elem > 0) {
        writable::strings level_names(fm.fe_levels(k).n_elem);
        for (size_t j = 0; j < fm.fe_levels(k).n_elem; ++j) {
          if (!fm.fe_levels(k)(j).empty()) {
            level_names[j] = fm.fe_levels(k)(j);
          } else {
            level_names[j] = std::to_string(j + 1);
          }
        }
        fe_values.attr("names") = level_names;
      }

      fe_list[k] = fe_values;

      if (k < fm.fe_names.n_elem && !fm.fe_names(k).empty()) {
        fe_list_names[k] = fm.fe_names(k);
      } else {
        fe_list_names[k] = std::to_string(k + 1);
      }
    }

    fe_list.names() = fe_list_names;
    out.push_back({"fixed_effects"_nm = fe_list});
  }

  if (params.keep_tx && result.has_tx) {
    out.push_back({"tx"_nm = as_doubles_matrix(result.TX)});
    // Keep residuals aligned with tx after separation removes observations.
    uvec keep_flags(fm.y.n_elem, fill::ones);
    if (result.separated_obs.n_elem > 0) {
      keep_flags.elem(result.separated_obs).zeros();
    }
    uvec keep_idx = find(keep_flags);
    out.push_back({"working_residuals"_nm =
                       as_doubles(fm.y.elem(keep_idx) -
                                  result.fitted_values.elem(keep_idx))});
  }

  // Add term names
  size_t p = fm.term_names.size();
  writable::strings term_names_r(p);
  for (size_t i = 0; i < p; ++i) {
    term_names_r[i] = fm.term_names[i];
  }
  out.push_back({"term_names"_nm = term_names_r});

  // Add observation indices and metadata
  writable::integers obs_idx_r(n_valid);
  for (size_t i = 0; i < n_valid; ++i) {
    obs_idx_r[i] = static_cast<int>(fm.keep_idx[i] + 1);
  }
  out.push_back({"obs_indices"_nm = obs_idx_r});
  out.push_back(
      {"nobs_used"_nm = writable::integers({static_cast<int>(n_valid)})});

  // Add FE metadata
  size_t K = fm.fe_names.n_elem;
  writable::list nms_fe_list(K);
  writable::strings nms_fe_names(K);
  for (size_t k = 0; k < K; ++k) {
    writable::strings lvls(fm.fe_levels(k).n_elem);
    for (size_t j = 0; j < fm.fe_levels(k).n_elem; ++j) {
      lvls[j] = fm.fe_levels(k)(j);
    }
    nms_fe_list[k] = lvls;
    nms_fe_names[k] = fm.fe_names(k);
  }
  nms_fe_list.names() = nms_fe_names;
  out.push_back({"nms_fe"_nm = nms_fe_list});

  writable::integers fe_lvl_counts(K);
  for (size_t k = 0; k < K; ++k) {
    fe_lvl_counts[k] = static_cast<int>(fm.fe_levels(k).n_elem);
  }
  fe_lvl_counts.attr("names") = nms_fe_names;
  out.push_back({"fe_levels"_nm = fe_lvl_counts});

  return out;
}

// New function that accepts pre-built design matrix from R
// This handles all complex formula operations (poly, cut, as.factor, etc.)
// in R's model.matrix() and passes the result to C++
[[cpp4r::register]] list feglm_fit_matrix_(
    const doubles_matrix<> &X_r, const doubles &y_r, const doubles &beta_r,
    const doubles &eta_r, const doubles &wt_r, const doubles &offset_r,
    const double &theta, const std::string &family, const strings &term_names_r,
    const strings &fe_vars_r, const strings &cluster_vars_r, SEXP df,
    const bool &has_intercept, const list &control) {
  CapybaraParameters params(control);

  // Convert inputs to Armadillo types
  mat X = as_mat(X_r);
  vec y = as_col(y_r);
  size_t n = y.n_elem;
  size_t p = X.n_cols;

  // Find complete cases (no NA in y or X)
  std::vector<bool> valid(n, true);
  for (size_t i = 0; i < n; ++i) {
    if (!R_finite(y(i)))
      valid[i] = false;
    for (size_t j = 0; j < p && valid[i]; ++j) {
      if (!R_finite(X(i, j)))
        valid[i] = false;
    }
  }

  // Check weights for NA
  const double *weights_ptr = (wt_r.size() > 0) ? REAL(wt_r) : nullptr;
  if (weights_ptr != nullptr) {
    for (size_t i = 0; i < n && i < static_cast<size_t>(wt_r.size()); ++i) {
      if (!R_finite(weights_ptr[i]))
        valid[i] = false;
    }
  }

  // Build keep index
  size_t n_valid = 0;
  for (size_t i = 0; i < n; ++i) {
    if (valid[i])
      n_valid++;
  }

  if (n_valid == 0) {
    Rf_error("No complete cases");
  }

  uvec keep_idx(n_valid);
  size_t j = 0;
  for (size_t i = 0; i < n; ++i) {
    if (valid[i])
      keep_idx[j++] = i;
  }

  bool all_valid = (n_valid == n);

  // Subset y and X if needed
  vec y_clean;
  mat X_clean;
  if (all_valid) {
    y_clean = y;
    X_clean = X;
  } else {
    y_clean.set_size(n_valid);
    X_clean.set_size(n_valid, p);
    for (size_t i = 0; i < n_valid; ++i) {
      y_clean(i) = y(keep_idx(i));
      X_clean.row(i) = X.row(keep_idx(i));
    }
  }

  // Build weights vector
  vec w;
  if (weights_ptr != nullptr) {
    w.set_size(n_valid);
    for (size_t i = 0; i < n_valid; ++i) {
      w[i] = weights_ptr[keep_idx[i]];
    }
  } else {
    w.ones(n_valid);
  }

  // Copy term names
  std::vector<std::string> term_names;
  for (R_xlen_t i = 0; i < term_names_r.size(); ++i) {
    term_names.push_back(std::string(term_names_r[i]));
  }

  // Build FE map from fe_vars
  capybara::FlatFEMap fe_map;
  field<std::string> fe_names;
  field<field<std::string>> fe_levels;

  size_t K = fe_vars_r.size();
  if (K > 0) {
    fe_names.set_size(K);
    fe_levels.set_size(K);
    fe_map.K = K;
    fe_map.n_obs = n_valid;
    fe_map.n_groups.resize(K);
    fe_map.fe_map.resize(K);

    SEXP names = Rf_getAttrib(df, R_NamesSymbol);
    std::unordered_map<std::string, int> col_idx;
    for (int i = 0; i < Rf_length(names); ++i) {
      col_idx[CHAR(STRING_ELT(names, i))] = i;
    }

    for (size_t k = 0; k < K; ++k) {
      std::string fe_var(fe_vars_r[k]);
      fe_names(k) = fe_var;

      auto it = col_idx.find(fe_var);
      if (it == col_idx.end()) {
        Rf_error("FE variable not found: %s", fe_var.c_str());
      }
      SEXP col = VECTOR_ELT(df, it->second);

      // Code the column
      std::unordered_map<std::string, uword> level_map;
      std::vector<std::string> levels;

      auto val_to_string = [](SEXP col, R_xlen_t i) -> std::string {
        switch (TYPEOF(col)) {
        case INTSXP: {
          int v = INTEGER(col)[i];
          SEXP lvls = Rf_getAttrib(col, R_LevelsSymbol);
          if (lvls != R_NilValue) {
            return CHAR(STRING_ELT(lvls, v - 1));
          }
          return std::to_string(v);
        }
        case REALSXP: {
          char buf[64];
          snprintf(buf, sizeof(buf), "%.15g", REAL(col)[i]);
          return std::string(buf);
        }
        case STRSXP:
          return CHAR(STRING_ELT(col, i));
        default:
          return "";
        }
      };

      fe_map.fe_map[k].resize(n_valid);
      for (size_t i = 0; i < n_valid; ++i) {
        R_xlen_t orig_i = keep_idx[i];
        std::string val = val_to_string(col, orig_i);
        auto it2 = level_map.find(val);
        if (it2 == level_map.end()) {
          uword code = static_cast<uword>(levels.size());
          level_map[val] = code;
          levels.push_back(val);
          fe_map.fe_map[k][i] = code;
        } else {
          fe_map.fe_map[k][i] = it2->second;
        }
      }

      fe_map.n_groups[k] = levels.size();
      fe_levels(k).set_size(levels.size());
      for (size_t l = 0; l < levels.size(); ++l) {
        fe_levels(k)(l) = levels[l];
      }
    }
    fe_map.structure_built = true;
    fe_map.update_weights(w);
  }

  std::string fam = capybara::tidy_family(family);
  capybara::Family family_type = capybara::get_family_type(fam);

  // Handle beta/eta
  vec beta = as_col(beta_r);
  vec eta;
  if (eta_r.size() > 0) {
    if (all_valid) {
      eta = as_col(eta_r);
    } else {
      eta.set_size(n_valid);
      for (size_t i = 0; i < n_valid; ++i) {
        eta(i) = static_cast<double>(eta_r[static_cast<R_xlen_t>(keep_idx[i])]);
      }
    }
  } else {
    eta.set_size(0);
  }

  // Handle offset
  vec offset;
  if (offset_r.size() == 0) {
    offset.zeros(n_valid);
  } else if (all_valid) {
    offset = as_col(offset_r);
    uvec bad_offset = find_nonfinite(offset);
    if (bad_offset.n_elem > 0) {
      offset.elem(bad_offset).zeros();
    }
  } else {
    offset.set_size(n_valid);
    for (size_t i = 0; i < n_valid; ++i) {
      offset(i) =
          static_cast<double>(offset_r[static_cast<R_xlen_t>(keep_idx[i])]);
    }
    uvec bad_offset = find_nonfinite(offset);
    if (bad_offset.n_elem > 0) {
      offset.elem(bad_offset).zeros();
    }
  }

  if (eta.n_elem > 0) {
    eta += offset;
  }

  if (eta.n_elem > 0) {
    uvec bad_eta = find_nonfinite(eta);
    if (bad_eta.n_elem > 0) {
      double y_mean = mean(y_clean);
      double safe_eta = std::log(y_mean + 0.1);
      if (!std::isfinite(safe_eta))
        safe_eta = 0.0;
      eta.elem(bad_eta).fill(safe_eta);
    }
  }

  const vec *offset_ptr = (any(offset != 0.0)) ? &offset : nullptr;

  // Build cluster groups
  const field<uvec> *cluster_ptr = nullptr;
  field<uvec> cluster_groups;
  field<uvec> entity1_groups, entity2_groups;
  const field<uvec> *entity1_ptr = nullptr;
  const field<uvec> *entity2_ptr = nullptr;

  size_t n_cluster_vars = cluster_vars_r.size();
  if (n_cluster_vars >= 2 && (params.vcov_type == "m-estimator-dyadic" ||
                              params.vcov_type == "two-way")) {
    SEXP names = Rf_getAttrib(df, R_NamesSymbol);
    std::unordered_map<std::string, int> col_idx;
    for (int i = 0; i < Rf_length(names); ++i) {
      col_idx[CHAR(STRING_ELT(names, i))] = i;
    }

    SEXP col1 = VECTOR_ELT(df, col_idx[std::string(cluster_vars_r[0])]);
    SEXP col2 = VECTOR_ELT(df, col_idx[std::string(cluster_vars_r[1])]);
    build_aligned_entity_groups(col1, col2, keep_idx, entity1_groups,
                                entity2_groups);
    entity1_ptr = &entity1_groups;
    entity2_ptr = &entity2_groups;
  } else if (n_cluster_vars >= 1) {
    SEXP names = Rf_getAttrib(df, R_NamesSymbol);
    int cl_idx = -1;
    for (int i = 0; i < Rf_length(names); ++i) {
      if (CHAR(STRING_ELT(names, i)) == std::string(cluster_vars_r[0])) {
        cl_idx = i;
        break;
      }
    }
    if (cl_idx >= 0) {
      cluster_groups = build_cluster_groups(VECTOR_ELT(df, cl_idx), keep_idx);
      cluster_ptr = &cluster_groups;
    }
  }

  // Determine if intercept should be suppressed
  bool suppress_intercept = !has_intercept;

  capybara::InferenceGLM result = capybara::feglm_fit(
      beta, eta, y_clean, X_clean, w, theta, family_type, fe_map, params,
      nullptr, cluster_ptr, offset_ptr, false, entity1_ptr, entity2_ptr, false,
      suppress_intercept, has_intercept);

  // Replace collinear coefficients with NA
  uvec collinear_mask = (result.coef_status == 0);
  if (any(collinear_mask)) {
    for (uword i = 0; i < result.coef_table.n_rows; ++i) {
      if (collinear_mask(i)) {
        for (uword kk = 0; kk < result.coef_table.n_cols; ++kk) {
          result.coef_table(i, kk) = NA_REAL;
        }
      }
    }
  }

  auto out = writable::list(
      {"eta"_nm = as_doubles(result.eta),
       "fitted_values"_nm = as_doubles(result.fitted_values),
       "weights"_nm = as_doubles(result.weights),
       "vcov"_nm = as_doubles_matrix(result.vcov),
       "coef_table"_nm = as_doubles_matrix(result.coef_table),
       "deviance"_nm = writable::doubles({result.deviance}),
       "null_deviance"_nm = writable::doubles({result.null_deviance}),
       "conv"_nm = writable::logicals({cpp4r::r_bool(result.conv)}),
       "iter"_nm = writable::integers({static_cast<int>(result.iter + 1)})});

  if (params.return_hessian) {
    out.push_back({"hessian"_nm = as_doubles_matrix(result.hessian)});
  }

  if (family_type == capybara::POISSON && result.r_squared > 0.0) {
    out.push_back({"r_squared"_nm = result.r_squared});
  }

  if (result.has_separation) {
    out.push_back(
        {"has_separation"_nm = writable::logicals({cpp4r::r_bool(true)})});
    vec separated_obs_r2(result.separated_obs.n_elem);
    for (size_t i = 0; i < result.separated_obs.n_elem; ++i) {
      separated_obs_r2(i) = static_cast<double>(result.separated_obs(i) + 1);
    }
    out.push_back({"separated_obs"_nm = as_doubles(separated_obs_r2)});
    if (result.separation_support.n_elem > 0) {
      out.push_back(
          {"separation_support"_nm = as_doubles(result.separation_support)});
    }
  }

  if (result.has_fe && result.fixed_effects.n_elem > 0) {
    writable::list fe_list(K);
    writable::strings fe_list_names(K);

    for (size_t k = 0; k < K; ++k) {
      writable::doubles fe_values = as_doubles(result.fixed_effects(k));

      if (k < fe_levels.n_elem && fe_levels(k).n_elem > 0) {
        writable::strings level_names(fe_levels(k).n_elem);
        for (size_t l = 0; l < fe_levels(k).n_elem; ++l) {
          if (!fe_levels(k)(l).empty()) {
            level_names[l] = fe_levels(k)(l);
          } else {
            level_names[l] = std::to_string(l + 1);
          }
        }
        fe_values.attr("names") = level_names;
      }

      fe_list[k] = fe_values;

      if (k < fe_names.n_elem && !fe_names(k).empty()) {
        fe_list_names[k] = fe_names(k);
      } else {
        fe_list_names[k] = std::to_string(k + 1);
      }
    }

    fe_list.names() = fe_list_names;
    out.push_back({"fixed_effects"_nm = fe_list});
  }

  if (params.keep_tx && result.has_tx) {
    out.push_back({"tx"_nm = as_doubles_matrix(result.TX)});
    // Keep residuals aligned with tx after separation removes observations.
    uvec keep_flags(y_clean.n_elem, fill::ones);
    if (result.separated_obs.n_elem > 0) {
      keep_flags.elem(result.separated_obs).zeros();
    }
    uvec keep_idx = find(keep_flags);
    out.push_back({"working_residuals"_nm =
                       as_doubles(y_clean.elem(keep_idx) -
                                  result.fitted_values.elem(keep_idx))});
  }

  // Add term names
  writable::strings term_names_out(p);
  for (size_t i = 0; i < p; ++i) {
    if (i < term_names.size()) {
      term_names_out[i] = term_names[i];
    } else {
      term_names_out[i] = "V" + std::to_string(i + 1);
    }
  }
  out.push_back({"term_names"_nm = term_names_out});

  // Add observation indices and metadata
  writable::integers obs_idx_r2(n_valid);
  for (size_t i = 0; i < n_valid; ++i) {
    obs_idx_r2[i] = static_cast<int>(keep_idx[i] + 1);
  }
  out.push_back({"obs_indices"_nm = obs_idx_r2});
  out.push_back(
      {"nobs_used"_nm = writable::integers({static_cast<int>(n_valid)})});

  // Add FE metadata
  writable::list nms_fe_list(K);
  writable::strings nms_fe_names(K);
  for (size_t k = 0; k < K; ++k) {
    writable::strings lvls(fe_levels(k).n_elem);
    for (size_t l = 0; l < fe_levels(k).n_elem; ++l) {
      lvls[l] = fe_levels(k)(l);
    }
    nms_fe_list[k] = lvls;
    nms_fe_names[k] = fe_names(k);
  }
  nms_fe_list.names() = nms_fe_names;
  out.push_back({"nms_fe"_nm = nms_fe_list});

  writable::integers fe_lvl_counts(K);
  for (size_t k = 0; k < K; ++k) {
    fe_lvl_counts[k] = static_cast<int>(fe_levels(k).n_elem);
  }
  fe_lvl_counts.attr("names") = nms_fe_names;
  out.push_back({"fe_levels"_nm = fe_lvl_counts});

  return out;
}

[[cpp4r::register]] doubles
feglm_offset_fit_(const doubles &eta_r, const doubles &y_r,
                  const doubles &offset_r, const doubles &wt_r,
                  const std::string &family, const list &control,
                  const list &fe_codes) {
  vec eta = as_col(eta_r);
  vec y = as_col(y_r);
  vec offset = as_col(offset_r);
  vec w = as_col(wt_r);

  CapybaraParameters params(control);

  capybara::FlatFEMap fe_map = R_codes_to_FlatFEMap(fe_codes);

  std::string fam = capybara::tidy_family(family);
  capybara::Family family_type = capybara::get_family_type(fam);

  return as_doubles(capybara::feglm_offset_fit(eta, y, offset, w, family_type,
                                               fe_map, params));
}

[[cpp4r::register]] list
fenegbin_fit_(const std::string &formula_str, SEXP df, const doubles &w_r,
              const std::string &link, const doubles &beta_r,
              const doubles &eta_r, const double &init_theta,
              const doubles &offset_r, const list &control) {
  CapybaraParameters params(control);

  // Build matrices directly from formula + data.frame
  const double *weights_ptr = (w_r.size() > 0) ? REAL(w_r) : nullptr;
  size_t weights_len = w_r.size();

  capybara::FormulaMatrixResult fm = capybara::build_matrix_from_formula(
      formula_str, df, weights_ptr, weights_len);

  if (!fm.valid) {
    Rf_error("Formula error: %s", fm.error.c_str());
  }

  size_t n_valid = fm.keep_idx.n_elem;
  size_t N_orig = static_cast<size_t>(Rf_xlength(VECTOR_ELT(df, 0)));
  bool all_valid = (n_valid == N_orig);

  // Build weights vector
  vec w;
  if (weights_ptr != nullptr) {
    w.set_size(n_valid);
    for (size_t i = 0; i < n_valid; ++i) {
      w[i] = weights_ptr[fm.keep_idx[i]];
    }
  } else {
    w.ones(n_valid);
  }

  // Update FE map weights
  if (fm.fe_map.structure_built) {
    fm.fe_map.update_weights(w);
  }

  // Handle offset
  vec offset_vec;
  if (offset_r.size() == 0) {
    offset_vec.zeros(n_valid);
  } else if (all_valid) {
    offset_vec = as_col(offset_r);
  } else {
    offset_vec.set_size(n_valid);
    for (size_t i = 0; i < n_valid; ++i) {
      offset_vec(i) =
          static_cast<double>(offset_r[static_cast<R_xlen_t>(fm.keep_idx[i])]);
    }
  }

  capybara::InferenceNegBin result = capybara::fenegbin_fit(
      fm.X, fm.y, w, fm.fe_map, params, offset_vec, init_theta, nullptr,
      fm.suppress_intercept, fm.has_intercept_column);

  // Replace collinear coefficients with NA
  uvec collinear_mask = (result.coef_status == 0);
  if (any(collinear_mask)) {
    for (uword i = 0; i < result.coef_table.n_rows; ++i) {
      if (collinear_mask(i)) {
        for (uword j = 0; j < result.coef_table.n_cols; ++j) {
          result.coef_table(i, j) = NA_REAL;
        }
      }
    }
  }

  auto out = writable::list(
      {"eta"_nm = as_doubles(result.eta),
       "fitted_values"_nm = as_doubles(result.fitted_values),
       "weights"_nm = as_doubles(result.weights),
       "vcov"_nm = as_doubles_matrix(result.vcov),
       "coef_table"_nm = as_doubles_matrix(result.coef_table),
       "deviance"_nm = writable::doubles({result.deviance}),
       "null_deviance"_nm = writable::doubles({result.null_deviance}),
       "conv"_nm = writable::logicals({cpp4r::r_bool(result.conv)}),
       "iter"_nm = writable::integers({static_cast<int>(result.iter + 1)}),
       "theta"_nm = writable::doubles({result.theta}),
       "iter.outer"_nm =
           writable::integers({static_cast<int>(result.iter_outer)}),
       "conv_outer"_nm =
           writable::logicals({cpp4r::r_bool(result.conv_outer)})});

  if (params.return_hessian) {
    out.push_back({"hessian"_nm = as_doubles_matrix(result.hessian)});
  }

  if (result.has_fe && result.fixed_effects.n_elem > 0) {
    size_t K = fm.fe_map.K;
    writable::list fe_list(K);
    writable::strings fe_list_names(K);

    for (size_t k = 0; k < K; ++k) {
      writable::doubles fe_values = as_doubles(result.fixed_effects(k));

      if (k < fm.fe_levels.n_elem && fm.fe_levels(k).n_elem > 0) {
        writable::strings level_names(fm.fe_levels(k).n_elem);
        for (size_t j = 0; j < fm.fe_levels(k).n_elem; ++j) {
          if (!fm.fe_levels(k)(j).empty()) {
            level_names[j] = fm.fe_levels(k)(j);
          } else {
            level_names[j] = std::to_string(j + 1);
          }
        }
        fe_values.attr("names") = level_names;
      }

      fe_list[k] = fe_values;

      if (k < fm.fe_names.n_elem && !fm.fe_names(k).empty()) {
        fe_list_names[k] = fm.fe_names(k);
      } else {
        fe_list_names[k] = std::to_string(k + 1);
      }
    }

    fe_list.names() = fe_list_names;
    out.push_back({"fixed_effects"_nm = fe_list});
    out.push_back({"has_fe"_nm = result.has_fe});
  }

  if (result.has_tx) {
    out.push_back({"TX"_nm = as_doubles_matrix(result.TX)});
    // Store working residuals for vcov recomputation without needing keep_data
    out.push_back(
        {"working_residuals"_nm = as_doubles(fm.y - result.fitted_values)});
  }

  // Add term names
  size_t p = fm.term_names.size();
  writable::strings term_names_r(p);
  for (size_t i = 0; i < p; ++i) {
    term_names_r[i] = fm.term_names[i];
  }
  out.push_back({"term_names"_nm = term_names_r});

  // Add observation indices and metadata
  writable::integers obs_idx_r(n_valid);
  for (size_t i = 0; i < n_valid; ++i) {
    obs_idx_r[i] = static_cast<int>(fm.keep_idx[i] + 1);
  }
  out.push_back({"obs_indices"_nm = obs_idx_r});
  out.push_back(
      {"nobs_used"_nm = writable::integers({static_cast<int>(n_valid)})});

  // Add FE metadata
  size_t K = fm.fe_names.n_elem;
  writable::list nms_fe_list(K);
  writable::strings nms_fe_names(K);
  for (size_t k = 0; k < K; ++k) {
    writable::strings lvls(fm.fe_levels(k).n_elem);
    for (size_t j = 0; j < fm.fe_levels(k).n_elem; ++j) {
      lvls[j] = fm.fe_levels(k)(j);
    }
    nms_fe_list[k] = lvls;
    nms_fe_names[k] = fm.fe_names(k);
  }
  nms_fe_list.names() = nms_fe_names;
  out.push_back({"nms_fe"_nm = nms_fe_list});

  writable::integers fe_lvl_counts(K);
  for (size_t k = 0; k < K; ++k) {
    fe_lvl_counts[k] = static_cast<int>(fm.fe_levels(k).n_elem);
  }
  fe_lvl_counts.attr("names") = nms_fe_names;
  out.push_back({"fe_levels"_nm = fe_lvl_counts});

  return out;
}

[[cpp4r::register]] list
fepoisson_asymmetric_fit_(const std::string &formula_str, SEXP df,
                          const doubles &w_r, const doubles &beta_r,
                          const doubles &eta_r, const doubles &offset_r,
                          const list &control) {
  CapybaraParameters params(control);

  // Validate expectile is specified
  if (params.expectile <= 0.0 || params.expectile >= 1.0) {
    Rf_error("expectile must be specified and between 0 and 1 (exclusive)");
  }

  // Build matrices directly from formula + data.frame
  const double *weights_ptr = (w_r.size() > 0) ? REAL(w_r) : nullptr;
  size_t weights_len = w_r.size();

  capybara::FormulaMatrixResult fm = capybara::build_matrix_from_formula(
      formula_str, df, weights_ptr, weights_len);

  if (!fm.valid) {
    Rf_error("Formula error: %s", fm.error.c_str());
  }

  size_t n_valid = fm.keep_idx.n_elem;
  size_t N_orig = static_cast<size_t>(Rf_xlength(VECTOR_ELT(df, 0)));
  bool all_valid = (n_valid == N_orig);

  // Build weights vector
  vec w;
  if (weights_ptr != nullptr) {
    w.set_size(n_valid);
    for (size_t i = 0; i < n_valid; ++i) {
      w[i] = weights_ptr[fm.keep_idx[i]];
    }
  } else {
    w.ones(n_valid);
  }

  // Update FE map weights
  if (fm.fe_map.structure_built) {
    fm.fe_map.update_weights(w);
  }

  // Handle offset
  vec offset_vec;
  if (offset_r.size() == 0) {
    offset_vec.zeros(n_valid);
  } else if (all_valid) {
    offset_vec = as_col(offset_r);
  } else {
    offset_vec.set_size(n_valid);
    for (size_t i = 0; i < n_valid; ++i) {
      offset_vec(i) =
          static_cast<double>(offset_r[static_cast<R_xlen_t>(fm.keep_idx[i])]);
    }
  }

  capybara::InferenceAPPML result = capybara::fepoisson_asymmetric_fit(
      fm.X, fm.y, w, fm.fe_map, params, offset_vec, nullptr,
      fm.suppress_intercept, fm.has_intercept_column);

  // Replace collinear coefficients with NA
  uvec collinear_mask = (result.coef_status == 0);
  if (any(collinear_mask)) {
    for (uword i = 0; i < result.coef_table.n_rows; ++i) {
      if (collinear_mask(i)) {
        for (uword j = 0; j < result.coef_table.n_cols; ++j) {
          result.coef_table(i, j) = NA_REAL;
        }
      }
    }
  }

  auto out = writable::list(
      {"eta"_nm = as_doubles(result.eta),
       "fitted_values"_nm = as_doubles(result.fitted_values),
       "weights"_nm = as_doubles(result.weights),
       "vcov"_nm = as_doubles_matrix(result.vcov),
       "coef_table"_nm = as_doubles_matrix(result.coef_table),
       "deviance"_nm = writable::doubles({result.deviance}),
       "null_deviance"_nm = writable::doubles({result.null_deviance}),
       "conv"_nm = writable::logicals({cpp4r::r_bool(result.conv)}),
       "iter"_nm = writable::integers({static_cast<int>(result.iter + 1)}),
       "expectile"_nm = writable::doubles({result.expectile}),
       "iter_outer"_nm =
           writable::integers({static_cast<int>(result.iter_outer)}),
       "conv_outer"_nm = writable::logicals({cpp4r::r_bool(result.conv_outer)}),
       "objective_function"_nm = writable::doubles({result.objective_function}),
       "negative_residuals_share"_nm =
           writable::doubles({result.negative_residuals_share}),
       "residuals"_nm = as_doubles(result.residuals),
       "appml_weights"_nm = as_doubles(result.appml_weights)});

  if (params.return_hessian) {
    out.push_back({"hessian"_nm = as_doubles_matrix(result.hessian)});
  }

  // Add separation info
  if (result.has_separation) {
    out.push_back(
        {"has_separation"_nm = writable::logicals({cpp4r::r_bool(true)})});
    out.push_back({"num_separated"_nm = writable::integers(
                       {static_cast<int>(result.num_separated)})});
  }

  if (result.has_fe && result.fixed_effects.n_elem > 0) {
    size_t K = fm.fe_map.K;
    writable::list fe_list(K);
    writable::strings fe_list_names(K);

    for (size_t k = 0; k < K; ++k) {
      writable::doubles fe_values = as_doubles(result.fixed_effects(k));

      if (k < fm.fe_levels.n_elem && fm.fe_levels(k).n_elem > 0) {
        writable::strings level_names(fm.fe_levels(k).n_elem);
        for (size_t j = 0; j < fm.fe_levels(k).n_elem; ++j) {
          if (!fm.fe_levels(k)(j).empty()) {
            level_names[j] = fm.fe_levels(k)(j);
          } else {
            level_names[j] = std::to_string(j + 1);
          }
        }
        fe_values.attr("names") = level_names;
      }

      fe_list[k] = fe_values;

      if (k < fm.fe_names.n_elem && !fm.fe_names(k).empty()) {
        fe_list_names[k] = fm.fe_names(k);
      } else {
        fe_list_names[k] = std::to_string(k + 1);
      }
    }

    fe_list.names() = fe_list_names;
    out.push_back({"fixed_effects"_nm = fe_list});
    out.push_back({"has_fe"_nm = result.has_fe});
  }

  if (result.has_tx) {
    out.push_back({"TX"_nm = as_doubles_matrix(result.TX)});
    // Store working residuals for vcov recomputation without needing keep_data
    out.push_back(
        {"working_residuals"_nm = as_doubles(fm.y - result.fitted_values)});
  }

  // Add term names
  size_t p_appml = fm.term_names.size();
  writable::strings term_names_r(p_appml);
  for (size_t i = 0; i < p_appml; ++i) {
    term_names_r[i] = fm.term_names[i];
  }
  out.push_back({"term_names"_nm = term_names_r});

  // Add observation indices and metadata
  // working_obs_idx contains 0-based indices into the formula matrix data
  // (after NA removal) We need to map these back to original data row indices
  // via fm.keep_idx
  size_t n_work = result.working_obs_idx.n_elem;
  writable::integers obs_idx_r(n_work);
  for (size_t i = 0; i < n_work; ++i) {
    // working_obs_idx[i] is index into fm.keep_idx
    size_t fm_idx = result.working_obs_idx[i];
    // fm.keep_idx[fm_idx] + 1 gives 1-based original row index
    obs_idx_r[i] = static_cast<int>(fm.keep_idx[fm_idx] + 1);
  }
  out.push_back({"obs_indices"_nm = obs_idx_r});
  out.push_back(
      {"nobs_used"_nm = writable::integers({static_cast<int>(n_work)})});

  // Add FE metadata
  size_t K_appml = fm.fe_names.n_elem;
  writable::list nms_fe_list(K_appml);
  writable::strings nms_fe_names(K_appml);
  for (size_t k = 0; k < K_appml; ++k) {
    writable::strings lvls(fm.fe_levels(k).n_elem);
    for (size_t j = 0; j < fm.fe_levels(k).n_elem; ++j) {
      lvls[j] = fm.fe_levels(k)(j);
    }
    nms_fe_list[k] = lvls;
    nms_fe_names[k] = fm.fe_names(k);
  }
  nms_fe_list.names() = nms_fe_names;
  out.push_back({"nms_fe"_nm = nms_fe_list});

  writable::integers fe_lvl_counts(K_appml);
  for (size_t k = 0; k < K_appml; ++k) {
    fe_lvl_counts[k] = static_cast<int>(fm.fe_levels(k).n_elem);
  }
  fe_lvl_counts.attr("names") = nms_fe_names;
  out.push_back({"fe_levels"_nm = fe_lvl_counts});

  return out;
}

// ============================================================
// Recompute variance-covariance matrix with different clustering
// ============================================================
// This allows post-hoc recomputation of vcov from a fitted model
// without re-fitting. Requires MX (centered design matrix),
// residuals, and Hessian from the original fit.

[[cpp4r::register]] doubles_matrix<>
compute_sandwich_vcov_(const doubles_matrix<> &MX_r, const doubles &resid_r,
                       const doubles_matrix<> &H_r,
                       const std::string &vcov_type, SEXP cluster1_r,
                       SEXP cluster2_r) {
  mat MX = as_mat(MX_r);
  vec resid = as_col(resid_r);
  mat H = as_mat(H_r);

  const size_t n = MX.n_rows;
  const size_t p = MX.n_cols;

  // Build keep indices (all rows - data already subset to match fit)
  uvec keep_idx = regspace<uvec>(0, n - 1);

  // Heteroskedasticity-robust (HC0) - no clustering
  if (vcov_type == "hetero" || vcov_type == "HC0") {
    return as_doubles_matrix(capybara::sandwich_vcov_hetero_(MX, resid, H));
  }

  // One-way clustered
  if (vcov_type == "clustered" || vcov_type == "m-estimator") {
    if (cluster1_r == R_NilValue) {
      Rf_error("cluster1 required for clustered vcov");
    }
    field<uvec> cluster_groups = build_cluster_groups(cluster1_r, keep_idx);
    return as_doubles_matrix(
        capybara::sandwich_vcov_mestimator_(H, MX, resid, cluster_groups));
  }

  // Two-way clustered (Cameron-Gelbach-Miller)
  if (vcov_type == "two-way") {
    if (cluster1_r == R_NilValue || cluster2_r == R_NilValue) {
      Rf_error("cluster1 and cluster2 required for two-way vcov");
    }
    field<uvec> cl1_groups = build_cluster_groups(cluster1_r, keep_idx);
    field<uvec> cl2_groups = build_cluster_groups(cluster2_r, keep_idx);

    // V_{2way} = V_{c1} + V_{c2} - V_{c1*c2}
    mat V1 = capybara::sandwich_vcov_mestimator_(H, MX, resid, cl1_groups);
    mat V2 = capybara::sandwich_vcov_mestimator_(H, MX, resid, cl2_groups);

    // Build interaction groups
    std::vector<uword> obs_to_cl1(n), obs_to_cl2(n);
    for (uword g = 0; g < cl1_groups.n_elem; ++g) {
      const uvec &idx = cl1_groups(g);
      for (uword i = 0; i < idx.n_elem; ++i)
        obs_to_cl1[idx(i)] = g;
    }
    for (uword h = 0; h < cl2_groups.n_elem; ++h) {
      const uvec &idx = cl2_groups(h);
      for (uword i = 0; i < idx.n_elem; ++i)
        obs_to_cl2[idx(i)] = h;
    }

    std::unordered_map<uword, uword> pair_map;
    std::vector<std::vector<uword>> pair_buckets;
    uword G2 = cl2_groups.n_elem;
    for (uword i = 0; i < n; ++i) {
      const uword key = obs_to_cl1[i] * G2 + obs_to_cl2[i];
      auto it = pair_map.find(key);
      if (it == pair_map.end()) {
        pair_map[key] = pair_buckets.size();
        pair_buckets.push_back({i});
      } else {
        pair_buckets[it->second].push_back(i);
      }
    }

    field<uvec> cl12_groups(pair_buckets.size());
    for (uword g = 0; g < pair_buckets.size(); ++g) {
      cl12_groups(g) = uvec(pair_buckets[g]);
    }

    mat V12 = capybara::sandwich_vcov_mestimator_(H, MX, resid, cl12_groups);
    return as_doubles_matrix(V1 + V2 - V12);
  }

  // Dyadic clustered (Cameron-Miller for trade/network data)
  if (vcov_type == "dyadic" || vcov_type == "m-estimator-dyadic") {
    if (cluster1_r == R_NilValue || cluster2_r == R_NilValue) {
      Rf_error("cluster1 (entity1) and cluster2 (entity2) required for dyadic "
               "vcov");
    }
    field<uvec> entity1_groups, entity2_groups;
    build_aligned_entity_groups(cluster1_r, cluster2_r, keep_idx,
                                entity1_groups, entity2_groups);
    return as_doubles_matrix(capybara::sandwich_vcov_mestimator_dyadic_(
        H, MX, resid, entity1_groups, entity2_groups));
  }

  // Default: return matrix of NaN
  Rf_warning("Unknown vcov_type '%s', returning NA matrix", vcov_type.c_str());
  return as_doubles_matrix(mat(p, p, fill::value(datum::nan)));
}

[[cpp4r::register]] doubles_matrix<>
wild_score_draws_(SEXP mx_r, SEXP resid_r, SEXP weights_r, SEXP hessian_r,
                  SEXP groups_r, const int &B,
                  const std::string &weights_type) {
  SEXP dims = Rf_getAttrib(mx_r, R_DimSymbol);
  const uword n = INTEGER(dims)[0];
  const uword p = INTEGER(dims)[1];
  const double *mx = REAL(mx_r);
  const double *resid = REAL(resid_r);
  const double *weights = REAL(weights_r);
  const int *groups = INTEGER(groups_r);
  const int G = *std::max_element(groups, groups + n);

  mat scores(G, p, fill::zeros);
  for (uword i = 0; i < n; ++i) {
    const double r = resid[i] * weights[i];
    if (!std::isfinite(r) || groups[i] < 1 || groups[i] > G) {
      cpp4r::stop("Non-finite or invalid bootstrap scores");
    }
    for (uword j = 0; j < p; ++j) {
      const double x = mx[i + n * j];
      if (!std::isfinite(x))
        cpp4r::stop("Non-finite bootstrap design matrix");
      scores(groups[i] - 1, j) += x * r;
    }
  }
  const mat H(REAL(hessian_r), p, p, true);
  mat influence;
  if (!H.is_finite() ||
      !solve(influence, H, scores.t(), solve_opts::no_approx) ||
      !influence.is_finite()) {
    cpp4r::stop("Cannot solve the bootstrap Hessian system");
  }

  mat draws(B, p);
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
    draws.row(b) = (influence * wild).t();
    if (b % 128 == 0)
      R_CheckUserInterrupt();
  }
  return as_doubles_matrix(draws);
}
