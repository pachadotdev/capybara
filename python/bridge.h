#ifndef CAPYBARA_R_ARMA_BRIDGE_H
#define CAPYBARA_R_ARMA_BRIDGE_H

namespace capybara {

// Flat FE structure using std::vector for guaranteed contiguous memory
struct FlatFEMap {
  std::vector<std::vector<uword>>
      fe_map;                   // K * n_obs: fe_map[k][i] = group of obs i
  std::vector<vec> inv_weights; // K: precomputed 1/sum(w) per group
  std::vector<uword> n_groups;  // K: number of groups per FE
  uword n_obs;
  uword K;
  bool structure_built;

  FlatFEMap() : n_obs(0), K(0), structure_built(false) {}

  void build(const field<field<uvec>> &group_indices) {
    K = group_indices.n_elem;
    if (K == 0)
      return;

    n_groups.resize(K);
    n_obs = 0;

    for (uword k = 0; k < K; ++k) {
      n_groups[k] = group_indices(k).n_elem;
      for (uword g = 0; g < n_groups[k]; ++g) {
        const uvec &idx = group_indices(k)(g);
        if (idx.n_elem > 0) {
          n_obs = std::max(n_obs, idx.max() + 1);
        }
      }
    }

    fe_map.resize(K);
    for (uword k = 0; k < K; ++k) {
      fe_map[k].assign(n_obs, 0);
    }

    for (uword k = 0; k < K; ++k) {
      uword *map_k = fe_map[k].data();
      for (uword g = 0; g < n_groups[k]; ++g) {
        const uvec &idx = group_indices(k)(g);
        const uword *idx_ptr = idx.memptr();
        const uword cnt = idx.n_elem;
        for (uword j = 0; j < cnt; ++j) {
          map_k[idx_ptr[j]] = g;
        }
      }
    }

    structure_built = true;
  }

  // Create a subset of the FE map keeping only specified observation indices
  // Returns a new FlatFEMap with n_obs = keep_idx.n_elem
  // Group assignments are preserved (same group numbers, just fewer obs)
  FlatFEMap subset(const uvec &keep_idx) const {
    FlatFEMap result;
    if (K == 0 || !structure_built) {
      return result;
    }

    // Validate indices are in bounds
    if (keep_idx.n_elem > 0) {
      const uword max_idx = keep_idx.max();
      if (max_idx >= n_obs) {
        cpp4r::stop("FlatFEMap::subset: index %u >= n_obs %u",
                    (unsigned)max_idx, (unsigned)n_obs);
      }
    }

    result.K = K;
    result.n_obs = keep_idx.n_elem;
    result.n_groups = n_groups; // Same number of groups (some may be empty)
    result.fe_map.resize(K);

    for (uword k = 0; k < K; ++k) {
      result.fe_map[k].resize(result.n_obs);
      const uword *src_map = fe_map[k].data();
      uword *dst_map = result.fe_map[k].data();
      const uword *idx_ptr = keep_idx.memptr();
      for (uword i = 0; i < result.n_obs; ++i) {
        dst_map[i] = src_map[idx_ptr[i]];
      }
    }

    result.structure_built = true;
    return result;
  }

  void update_weights(const vec &w) {
    if (K == 0)
      return;

    inv_weights.resize(K);
    const bool use_w = (w.n_elem == n_obs);
    const double *w_ptr = w.memptr();

    for (uword k = 0; k < K; ++k) {
      inv_weights[k].zeros(n_groups[k]);
      double *inv_w_ptr = inv_weights[k].memptr();
      const uword *map_k = fe_map[k].data();

      if (use_w) {
        for (uword i = 0; i < n_obs; ++i) {
          inv_w_ptr[map_k[i]] += w_ptr[i];
        }
      } else {
        for (uword i = 0; i < n_obs; ++i) {
          inv_w_ptr[map_k[i]] += 1.0;
        }
      }

      for (uword g = 0; g < n_groups[k]; ++g) {
        inv_w_ptr[g] = (inv_w_ptr[g] > 1e-12) ? (1.0 / inv_w_ptr[g]) : 0.0;
      }
    }
  }
};

} // namespace capybara

// Passing parameters from R to C++ functions
// see R/fit_control.R
struct CapybaraParameters {
  double dev_tol;
  double center_tol;
  double collin_tol;
  double step_halving_factor;
  double alpha_tol;

  // Separation detection parameters
  double sep_tol;              // Convergence tolerance
  double sep_zero_tol;         // Tolerance for treating values as zero
  double sep_mu_tol;           // Mu-based separation tolerance (ppmlhdfe style)
  size_t sep_max_iter;         // Max iterations for ReLU algorithm
  size_t sep_simplex_max_iter; // Max iterations for simplex algorithm
  bool check_separation;       // Whether to perform separation detection
  bool sep_use_relu;           // Use ReLU algorithm
  bool sep_use_simplex;        // Use simplex algorithm
  bool sep_use_mu;             // Use mu-based detection during IRLS

  size_t iter_max;
  size_t iter_center_max;
  size_t iter_inner_max;
  size_t iter_alpha_max;
  bool return_fe;
  bool keep_tx;
  bool return_hessian;

  // Step-halving parameters
  double step_halving_memory;
  size_t max_step_halving;
  double start_inner_tol;

  // Centering acceleration parameters
  size_t grand_acc_period;

  // Centering algorithm: "stammann" (alternating projections) or "berge"
  // (fixed-point)
  std::string centering;

  // Variance-covariance estimator type
  std::string vcov_type;

  // Expectile (APPML) parameters
  double expectile;          // Expectile value (0 < tau < 1), 0 = not used
  double expectile_tol;      // Convergence tolerance for expectile iteration
  size_t expectile_iter_max; // Max iterations for expectile reweighting
  size_t expectile_glm_iter_max; // Max inner GLM iters per APPML step (0 = use
                                 // iter_max)
  bool expectile_trace;          // Print iteration info

#ifdef CAPYBARA_PYTHON
  CapybaraParameters() = default;
#else
  explicit CapybaraParameters(const cpp4r::list &control) {
    dev_tol = as_cpp<double>(control["dev_tol"]);
    center_tol = as_cpp<double>(control["center_tol"]);
    collin_tol = as_cpp<double>(control["collin_tol"]);
    step_halving_factor = as_cpp<double>(control["step_halving_factor"]);
    alpha_tol = as_cpp<double>(control["alpha_tol"]);

    // Separation detection parameters
    sep_tol = as_cpp<double>(control["sep_tol"]);
    sep_zero_tol = as_cpp<double>(control["sep_zero_tol"]);
    sep_mu_tol = as_cpp<double>(control["sep_mu_tol"]);
    sep_max_iter = as_cpp<size_t>(control["sep_max_iter"]);
    sep_simplex_max_iter = as_cpp<size_t>(control["sep_simplex_max_iter"]);
    check_separation = as_cpp<bool>(control["check_separation"]);
    sep_use_relu = as_cpp<bool>(control["sep_use_relu"]);
    sep_use_simplex = as_cpp<bool>(control["sep_use_simplex"]);
    sep_use_mu = as_cpp<bool>(control["sep_use_mu"]);

    iter_max = as_cpp<size_t>(control["iter_max"]);
    iter_center_max = as_cpp<size_t>(control["iter_center_max"]);
    iter_inner_max = as_cpp<size_t>(control["iter_inner_max"]);
    iter_alpha_max = as_cpp<size_t>(control["iter_alpha_max"]);
    return_fe = as_cpp<bool>(control["return_fe"]);
    keep_tx = as_cpp<bool>(control["keep_tx"]);

    // Optional: skip returning hessian to save memory (vcov is usually enough)
    SEXP return_hessian_sexp = control["return_hessian"];
    if (return_hessian_sexp != R_NilValue) {
      return_hessian = as_cpp<bool>(return_hessian_sexp);
    } else {
      return_hessian = true; // default: return hessian for backward compat
    }
    step_halving_memory = as_cpp<double>(control["step_halving_memory"]);
    max_step_halving = as_cpp<size_t>(control["max_step_halving"]);
    start_inner_tol = as_cpp<double>(control["start_inner_tol"]);
    grand_acc_period = as_cpp<size_t>(control["grand_acc_period"]);

    // Extract centering method
    SEXP centering_sexp = control["centering"];
    if (centering_sexp != R_NilValue) {
      centering = as_cpp<std::string>(centering_sexp);
    } else {
      centering = "berge";
    }

    // Extract vcov_type (optional string parameter)
    SEXP vcov_type_sexp = control["vcov_type"];
    if (vcov_type_sexp != R_NilValue) {
      vcov_type = as_cpp<std::string>(vcov_type_sexp);
    } else {
      vcov_type = "";
    }

    // Extract expectile parameters
    SEXP expectile_sexp = control["expectile"];
    if (expectile_sexp != R_NilValue && !Rf_isNull(expectile_sexp)) {
      expectile = as_cpp<double>(expectile_sexp);
    } else {
      expectile = 0.0; // 0 = not used (standard symmetric estimation)
    }

    SEXP expectile_tol_sexp = control["expectile_tol"];
    if (expectile_tol_sexp != R_NilValue) {
      expectile_tol = as_cpp<double>(expectile_tol_sexp);
    } else {
      expectile_tol = 1.0e-12;
    }

    SEXP expectile_iter_max_sexp = control["expectile_iter_max"];
    if (expectile_iter_max_sexp != R_NilValue) {
      expectile_iter_max = as_cpp<size_t>(expectile_iter_max_sexp);
    } else {
      expectile_iter_max = 50;
    }

    SEXP expectile_trace_sexp = control["expectile_trace"];
    if (expectile_trace_sexp != R_NilValue) {
      expectile_trace = as_cpp<bool>(expectile_trace_sexp);
    } else {
      expectile_trace = false;
    }

    SEXP expectile_glm_iter_max_sexp = control["expectile_glm_iter_max"];
    if (expectile_glm_iter_max_sexp != R_NilValue &&
        !Rf_isNull(expectile_glm_iter_max_sexp)) {
      expectile_glm_iter_max = as_cpp<size_t>(expectile_glm_iter_max_sexp);
    } else {
      expectile_glm_iter_max = 0; // 0 = use iter_max (default behaviour)
    }
  }
#endif
};

#ifndef CAPYBARA_PYTHON
// Convert R indexing to C++ indexing
inline uvec R_1based_to_Cpp_0based_indices(const integers &r_indices) {
  uvec cpp_indices(r_indices.size());

  std::transform(
      r_indices.begin(), r_indices.end(), cpp_indices.begin(),
      [](size_t r_val) -> uword { return static_cast<uword>(r_val - 1); });

  return cpp_indices;
}

// Build FlatFEMap directly from R integer code vectors (the lean path).
// fe_codes is a list of K integer vectors, each of length N, with 0-based
// group codes. This is O(N*K) with zero intermediate allocation - no more
// field<field<uvec>> of hundreds of small heap-allocated uvecs.
// Uses direct R INTEGER() pointer access to avoid cpp4r wrapper overhead.
inline capybara::FlatFEMap R_codes_to_FlatFEMap(const list &fe_codes) {
  capybara::FlatFEMap map;
  const size_t K = fe_codes.size();
  if (K == 0)
    return map;

  map.K = K;
  map.n_groups.resize(K);
  map.fe_map.resize(K);
  map.n_obs = 0;

  for (size_t k = 0; k < K; ++k) {
    // Direct R INTEGER() access - avoids cpp4r integers wrapper allocation
    SEXP codes_sexp = fe_codes[k];
    const int *codes_ptr = INTEGER(codes_sexp);
    const size_t N = static_cast<size_t>(Rf_xlength(codes_sexp));
    if (k == 0)
      map.n_obs = N;

    // Find max code to determine n_groups, and copy into fe_map in one pass
    map.fe_map[k].resize(N);
    uword *map_k = map.fe_map[k].data();
    uword max_code = 0;
    for (size_t i = 0; i < N; ++i) {
      const uword c = static_cast<uword>(codes_ptr[i]);
      map_k[i] = c;
      if (c > max_code)
        max_code = c;
    }
    map.n_groups[k] = max_code + 1;
  }

  map.structure_built = true;
  return map;
}

// Extract FE level names from an R list of character vectors.
// Returns field<field<string>> for output labeling.
inline void extract_fe_names_and_levels(const list &fe_codes,
                                        const list &fe_levels_r,
                                        field<std::string> &fe_names,
                                        field<field<std::string>> &fe_levels) {
  const size_t K = fe_codes.size();
  fe_names.set_size(K);
  fe_levels.set_size(K);

  // FE variable names
  if (!fe_codes.names().empty()) {
    cpp4r::strings names_r = fe_codes.names();
    for (R_xlen_t i = 0; i < names_r.size(); i++) {
      fe_names(i) = std::string(names_r[i]);
    }
  }

  // Level names per FE
  for (size_t k = 0; k < K; ++k) {
    const cpp4r::strings lvl_k = as_cpp<cpp4r::strings>(fe_levels_r[k]);
    fe_levels(k).set_size(lvl_k.size());
    for (R_xlen_t j = 0; j < lvl_k.size(); j++) {
      fe_levels(k)(j) = std::string(lvl_k[j]);
    }
  }
}

// ============================================================
// Raw data preparation: NA removal + FE coding + cluster coding
// ============================================================

// Result struct for prepare_raw_data
struct PreparedData {
  mat X;
  vec y;
  vec w;
  capybara::FlatFEMap fe_map;
  field<std::string> fe_names;
  field<field<std::string>> fe_levels;
  field<uvec> cluster_groups;
  bool has_clusters;
  uvec obs_indices; // 1-based R indices of kept rows
  size_t nobs_used;
};

// Check if an R SEXP element is NA depending on type
// For INTSXP (including factors): NA_INTEGER
// For REALSXP: R_IsNA or !R_finite
// For STRSXP: STRING_ELT == NA_STRING
// Returns true if the value at index i is NA/NaN/Inf
inline bool sexp_is_na(SEXP col, R_xlen_t i) {
  switch (TYPEOF(col)) {
  case INTSXP:
    return INTEGER(col)[i] == NA_INTEGER;
  case REALSXP:
    return !R_finite(REAL(col)[i]);
  case STRSXP:
    return STRING_ELT(col, i) == NA_STRING;
  case LGLSXP:
    return LOGICAL(col)[i] == NA_LOGICAL;
  default:
    return false;
  }
}

// Format a double to string matching R's as.character() behaviour
// (strips trailing zeros, e.g. 6.0 -> "6", 3.14 -> "3.14")
inline std::string double_to_string(double val) {
  char buf[64];
  snprintf(buf, sizeof(buf), "%.15g", val);
  return std::string(buf);
}

// Code a single raw R column into 0-based integer codes + level names.
// Handles: factor (INTSXP with levels attr), integer, real, character, logical.
struct CodedColumn {
  std::vector<uword> codes;
  std::vector<std::string> levels;
};

inline CodedColumn code_column(SEXP col, const uvec &keep_indices) {
  CodedColumn result;
  const size_t n = keep_indices.n_elem;
  result.codes.resize(n);

  // Check if it's a factor (INTSXP with "levels" attribute)
  SEXP levels_attr = Rf_getAttrib(col, R_LevelsSymbol);
  if (levels_attr != R_NilValue && TYPEOF(col) == INTSXP) {
    // Factor: integer codes are 1-based, convert to 0-based
    const int *idata = INTEGER(col);
    R_xlen_t n_levels = Rf_xlength(levels_attr);
    result.levels.resize(n_levels);
    for (R_xlen_t j = 0; j < n_levels; ++j) {
      result.levels[j] = std::string(CHAR(STRING_ELT(levels_attr, j)));
    }
    // We may need to remap if not all levels are present after NA removal.
    // But for now, keep all original levels (matches old droplevels behavior
    // approximately). Actually, let's do a proper remap to drop unused levels.
    std::vector<bool> level_used(n_levels, false);
    for (size_t i = 0; i < n; ++i) {
      int code = idata[keep_indices(i)] - 1; // 0-based
      level_used[code] = true;
    }
    // Build remap
    std::vector<uword> remap(n_levels, 0);
    std::vector<std::string> new_levels;
    new_levels.reserve(n_levels);
    for (R_xlen_t j = 0; j < n_levels; ++j) {
      if (level_used[j]) {
        remap[j] = new_levels.size();
        new_levels.push_back(result.levels[j]);
      }
    }
    result.levels = std::move(new_levels);
    for (size_t i = 0; i < n; ++i) {
      result.codes[i] = remap[idata[keep_indices(i)] - 1];
    }
    return result;
  }

  // Non-factor: use hash map for coding
  if (TYPEOF(col) == INTSXP) {
    const int *idata = INTEGER(col);
    std::unordered_map<int, uword> map;
    for (size_t i = 0; i < n; ++i) {
      int val = idata[keep_indices(i)];
      auto it = map.find(val);
      if (it == map.end()) {
        uword code = map.size();
        map[val] = code;
        result.codes[i] = code;
      } else {
        result.codes[i] = it->second;
      }
    }
    result.levels.resize(map.size());
    for (auto &kv : map) {
      result.levels[kv.second] = std::to_string(kv.first);
    }
  } else if (TYPEOF(col) == REALSXP) {
    const double *ddata = REAL(col);
    std::unordered_map<double, uword> map;
    for (size_t i = 0; i < n; ++i) {
      double val = ddata[keep_indices(i)];
      auto it = map.find(val);
      if (it == map.end()) {
        uword code = map.size();
        map[val] = code;
        result.codes[i] = code;
      } else {
        result.codes[i] = it->second;
      }
    }
    result.levels.resize(map.size());
    for (auto &kv : map) {
      result.levels[kv.second] = double_to_string(kv.first);
    }
  } else if (TYPEOF(col) == STRSXP) {
    std::unordered_map<std::string, uword> map;
    for (size_t i = 0; i < n; ++i) {
      std::string val(CHAR(STRING_ELT(col, keep_indices(i))));
      auto it = map.find(val);
      if (it == map.end()) {
        uword code = map.size();
        map[val] = code;
        result.codes[i] = code;
      } else {
        result.codes[i] = it->second;
      }
    }
    result.levels.resize(map.size());
    for (auto &kv : map) {
      result.levels[kv.second] = kv.first;
    }
  } else if (TYPEOF(col) == LGLSXP) {
    const int *ldata = LOGICAL(col);
    std::unordered_map<int, uword> map;
    for (size_t i = 0; i < n; ++i) {
      int val = ldata[keep_indices(i)];
      auto it = map.find(val);
      if (it == map.end()) {
        uword code = map.size();
        map[val] = code;
        result.codes[i] = code;
      } else {
        result.codes[i] = it->second;
      }
    }
    result.levels.resize(map.size());
    for (auto &kv : map) {
      result.levels[kv.second] = kv.first ? "TRUE" : "FALSE";
    }
  }

  return result;
}

// Build cluster inverted index: field<uvec> where each element contains
// the 0-based row indices for one cluster group
inline field<uvec> build_cluster_groups(SEXP col, const uvec &keep_indices) {
  const size_t n = keep_indices.n_elem;

  // First, code the column
  CodedColumn coded = code_column(col, keep_indices);

  // Count observations per group
  size_t n_groups = coded.levels.size();
  std::vector<size_t> group_counts(n_groups, 0);
  for (size_t i = 0; i < n; ++i) {
    group_counts[coded.codes[i]]++;
  }

  // Allocate and fill
  field<uvec> groups(n_groups);
  std::vector<size_t> offsets(n_groups, 0);
  for (size_t g = 0; g < n_groups; ++g) {
    groups(g).set_size(group_counts[g]);
  }
  for (size_t i = 0; i < n; ++i) {
    uword g = coded.codes[i];
    groups(g)(offsets[g]++) = i; // 0-based index into the clean data
  }

  return groups;
}

// Build entity groups for two columns sharing the same IDs
// (e.g. ctry1 = exporter, ctry2 = importer).
// Both field<uvec> are coded with the same shared codebook so that
// entity1_groups(e) and entity2_groups(e) refer to the same entities.
// This is required by the dyadic sandwich cross-terms
// B_12 = sum_e S^1_e (S^2_e)'   [entity1_i = entity2_j]
// which only make sense when index e is consistent across dimensions.
inline void build_aligned_entity_groups(SEXP col1, SEXP col2,
                                        const uvec &keep_indices,
                                        field<uvec> &groups1,
                                        field<uvec> &groups2) {
  const size_t n = keep_indices.n_elem;

  // Build shared codebook from the union of both columns ---
  // This works with a shared SEXP types as code_column: integer (incl. factor),
  // real, character, logical.
  // Treat every value as a string (i.e., 1 -> "1") and
  // use a string-keyed map
  // => low overhead vs sandwich of two separate code_column + map + remap steps
  auto to_string = [](SEXP col, R_xlen_t i) -> std::string {
    switch (TYPEOF(col)) {
    case INTSXP: {
      // Check for factor first
      SEXP lvls = Rf_getAttrib(col, R_LevelsSymbol);
      int v = INTEGER(col)[i];
      if (lvls != R_NilValue)
        return std::string(CHAR(STRING_ELT(lvls, v - 1)));
      return std::to_string(v);
    }
    case REALSXP: {
      char buf[64];
      snprintf(buf, sizeof(buf), "%.15g", REAL(col)[i]);
      return std::string(buf);
    }
    case STRSXP:
      return std::string(CHAR(STRING_ELT(col, i)));
    case LGLSXP:
      return LOGICAL(col)[i] ? "TRUE" : "FALSE";
    default:
      return "";
    }
  };

  // First pass: collect all entity names in encounter order from col1 then
  // col2, building a shared map.
  std::unordered_map<std::string, uword> entity_map;
  entity_map.reserve(512);
  std::vector<std::string> ordered_names; // for consistent ordering

  for (size_t i = 0; i < n; ++i) {
    std::string nm = to_string(col1, keep_indices(i));
    if (entity_map.find(nm) == entity_map.end()) {
      entity_map[nm] = ordered_names.size();
      ordered_names.push_back(nm);
    }
  }
  for (size_t i = 0; i < n; ++i) {
    std::string nm = to_string(col2, keep_indices(i));
    if (entity_map.find(nm) == entity_map.end()) {
      entity_map[nm] = ordered_names.size();
      ordered_names.push_back(nm);
    }
  }

  const size_t n_entities = ordered_names.size();

  // Second pass: assign codes and count
  std::vector<uword> codes1(n), codes2(n);
  std::vector<size_t> cnt1(n_entities, 0), cnt2(n_entities, 0);
  for (size_t i = 0; i < n; ++i) {
    codes1[i] = entity_map[to_string(col1, keep_indices(i))];
    cnt1[codes1[i]]++;
    codes2[i] = entity_map[to_string(col2, keep_indices(i))];
    cnt2[codes2[i]]++;
  }

  // Allocate groups
  groups1.set_size(n_entities);
  groups2.set_size(n_entities);
  for (size_t g = 0; g < n_entities; ++g) {
    groups1(g).set_size(cnt1[g]);
    groups2(g).set_size(cnt2[g]);
  }

  std::vector<size_t> off1(n_entities, 0), off2(n_entities, 0);
  for (size_t i = 0; i < n; ++i) {
    uword g1 = codes1[i];
    groups1(g1)(off1[g1]++) = i;
    uword g2 = codes2[i];
    groups2(g2)(off2[g2]++) = i;
  }
}

// Main preparation function: takes raw R data, returns clean C++ data
inline PreparedData prepare_raw_data(const doubles_matrix<> &X_r,
                                     const doubles &y_r, const doubles &w_r,
                                     const list &fe_cols_r, SEXP cl_col_r) {
  PreparedData out;
  const size_t N = y_r.size();
  const size_t p = X_r.ncol();
  const size_t K = fe_cols_r.size();

  // --- Step 1: Scan for NA/NaN/Inf across y, X, w, FE cols, cluster col ---

  // Start with all valid
  std::vector<bool> valid(N, true);

  // y - access via cpp4r doubles API
  for (size_t i = 0; i < N; ++i) {
    if (!R_finite(static_cast<double>(y_r[i])))
      valid[i] = false;
  }

  // X (column-major) - access via cpp4r doubles_matrix API
  for (size_t j = 0; j < p; ++j) {
    for (size_t i = 0; i < N; ++i) {
      if (valid[i] && !R_finite(static_cast<double>(X_r(i, j))))
        valid[i] = false;
    }
  }

  // w (skip if empty - means unit weights)
  const bool has_weights = (w_r.size() > 0);
  if (has_weights) {
    for (size_t i = 0; i < N; ++i) {
      if (valid[i] && !R_finite(static_cast<double>(w_r[i])))
        valid[i] = false;
    }
  }

  // FE columns
  for (size_t k = 0; k < K; ++k) {
    SEXP col = VECTOR_ELT(static_cast<SEXP>(fe_cols_r), k);
    for (size_t i = 0; i < N; ++i) {
      if (valid[i] && sexp_is_na(col, i))
        valid[i] = false;
    }
  }

  // Cluster column
  out.has_clusters = (cl_col_r != R_NilValue);
  if (out.has_clusters) {
    for (size_t i = 0; i < N; ++i) {
      if (valid[i] && sexp_is_na(cl_col_r, i))
        valid[i] = false;
    }
  }

  // --- Step 2: Build keep indices (1-based for R, but store 0-based too) ---

  size_t n_valid = 0;
  for (size_t i = 0; i < N; ++i) {
    if (valid[i])
      n_valid++;
  }

  uvec keep_0based(n_valid);
  out.obs_indices.set_size(n_valid);
  size_t idx = 0;
  for (size_t i = 0; i < N; ++i) {
    if (valid[i]) {
      keep_0based(idx) = i;
      out.obs_indices(idx) = i + 1; // 1-based for R
      idx++;
    }
  }
  out.nobs_used = n_valid;

  // If no rows dropped, we can skip subsetting for y, X, w (just copy)
  bool all_valid = (n_valid == N);

  // --- Step 3: Subset y, X, w ---

  if (all_valid) {
    out.y = as_col(y_r);
    out.X = as_mat(X_r);
    if (has_weights) {
      out.w = as_col(w_r);
    } else {
      out.w.ones(n_valid);
    }
  } else {
    out.y.set_size(n_valid);
    out.X.set_size(n_valid, p);

    for (size_t i = 0; i < n_valid; ++i) {
      size_t src = keep_0based(i);
      out.y(i) = static_cast<double>(y_r[src]);
    }
    if (has_weights) {
      out.w.set_size(n_valid);
      for (size_t i = 0; i < n_valid; ++i) {
        out.w(i) =
            static_cast<double>(w_r[static_cast<R_xlen_t>(keep_0based(i))]);
      }
    } else {
      out.w.ones(n_valid);
    }
    for (size_t j = 0; j < p; ++j) {
      for (size_t i = 0; i < n_valid; ++i) {
        out.X(i, j) = static_cast<double>(X_r(keep_0based(i), j));
      }
    }
  }

  // --- Step 4: Code FE columns ---

  out.fe_map.K = K;
  out.fe_map.n_obs = n_valid;
  out.fe_map.n_groups.resize(K);
  out.fe_map.fe_map.resize(K);
  out.fe_names.set_size(K);
  out.fe_levels.set_size(K);

  // Get FE variable names
  if (K > 0 && !fe_cols_r.names().empty()) {
    cpp4r::strings names_r = fe_cols_r.names();
    for (R_xlen_t i = 0; i < static_cast<R_xlen_t>(K); i++) {
      out.fe_names(i) = std::string(names_r[i]);
    }
  }

  for (size_t k = 0; k < K; ++k) {
    SEXP col = VECTOR_ELT(static_cast<SEXP>(fe_cols_r), k);
    CodedColumn coded = code_column(col, keep_0based);

    out.fe_map.fe_map[k] = std::move(coded.codes);
    out.fe_map.n_groups[k] = coded.levels.size();

    out.fe_levels(k).set_size(coded.levels.size());
    for (size_t j = 0; j < coded.levels.size(); ++j) {
      out.fe_levels(k)(j) = std::move(coded.levels[j]);
    }
  }
  out.fe_map.structure_built = (K > 0);

  // --- Step 5: Build cluster inverted index ---

  if (out.has_clusters) {
    out.cluster_groups = build_cluster_groups(cl_col_r, keep_0based);
  }

  return out;
}

// Helper: package FE names and levels into R list for return
inline void add_fe_metadata_to_result(
    writable::list &ret, const field<std::string> &fe_names,
    const field<field<std::string>> &fe_levels, size_t nobs_used,
    const uvec &obs_indices, bool all_valid) {
  // nobs_used
  ret.push_back(
      {"nobs_used"_nm = writable::integers({static_cast<int>(nobs_used)})});

  // obs_indices (1-based) - only if some rows were dropped
  if (!all_valid) {
    writable::integers r_indices(obs_indices.n_elem);
    for (size_t i = 0; i < obs_indices.n_elem; ++i) {
      r_indices[i] = static_cast<int>(obs_indices(i));
    }
    ret.push_back({"obs_indices"_nm = r_indices});
  }

  // nms_fe: list of character vectors (one per FE)
  size_t K = fe_names.n_elem;
  writable::list nms_fe_list(K);
  writable::strings nms_fe_names(K);
  for (size_t k = 0; k < K; ++k) {
    writable::strings lvls(fe_levels(k).n_elem);
    for (size_t j = 0; j < fe_levels(k).n_elem; ++j) {
      lvls[j] = fe_levels(k)(j);
    }
    nms_fe_list[k] = lvls;
    nms_fe_names[k] = fe_names(k);
  }
  nms_fe_list.names() = nms_fe_names;
  ret.push_back({"nms_fe"_nm = nms_fe_list});

  // fe_levels: named integer vector with number of levels per FE
  writable::integers fe_lvl_counts(K);
  for (size_t k = 0; k < K; ++k) {
    fe_lvl_counts[k] = static_cast<int>(fe_levels(k).n_elem);
  }
  fe_lvl_counts.attr("names") = nms_fe_names;
  ret.push_back({"fe_levels"_nm = fe_lvl_counts});
}

#endif // !CAPYBARA_PYTHON
#endif // CAPYBARA_R_ARMA_BRIDGE_H
