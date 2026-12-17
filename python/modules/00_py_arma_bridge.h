#ifndef CAPYBARA_PYTHON_ARMA_BRIDGE_H
#define CAPYBARA_PYTHON_ARMA_BRIDGE_H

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
        python::raise_error("FlatFEMap::subset: index %u >= n_obs %u",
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

// Python fitting parameters are populated in bindings.cpp.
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

  CapybaraParameters() = default;
};


#endif // CAPYBARA_PYTHON_ARMA_BRIDGE_H
