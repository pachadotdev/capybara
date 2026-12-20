// ReLU Separation Detection
// Algorithm: Iterative least squares with ReLU activation
// Reference: Section 3.2 of Correia, Guimaraes, Zylkin (2019)

#ifndef CAPYBARA_SEPARATION_RELU_H
#define CAPYBARA_SEPARATION_RELU_H

namespace capybara {

// Workspace struct to avoid repeated allocations in ReLU separation
struct SeparationReluWorkspace {
  vec xbd;
  vec xbd_prev1;
  vec xbd_prev2;
  vec resid;
  vec u;
  vec weights;
  vec boundary_xbd; // sized to num_boundary

  // WLS solver buffers (avoid allocations in hot loop)
  mat Xw;         // n * p weighted design matrix
  mat XtWX;       // p * p normal equations matrix
  vec XtWy;       // p * 1 RHS of normal equations
  mat R;          // p * p Cholesky factor
  vec z_wls;      // p * 1 intermediate solve vector
  vec beta;       // p * 1 coefficients
  uvec excluded;  // p * 1 excluded columns mask
  uword cached_p; // cached number of columns
  uword rank;

  SeparationReluWorkspace() : cached_p(0), rank(0) {}

  void ensure_size(uword n, uword num_boundary, uword p = 0) {
    if (xbd.n_elem != n) {
      // Use zeros() for deterministic initialization
      xbd.zeros(n);
      xbd_prev1.zeros(n);
      xbd_prev2.zeros(n);
      resid.zeros(n);
      u.zeros(n);
      weights.zeros(n);
    }
    if (boundary_xbd.n_elem != num_boundary) {
      boundary_xbd.zeros(num_boundary);
    }
    // Allocate WLS buffers if needed
    if (p > 0 && cached_p != p) {
      XtWX.zeros(p, p);
      XtWy.zeros(p);
      R.zeros(p, p);
      z_wls.zeros(p);
      beta.zeros(p);
      excluded.zeros(p);
      cached_p = p;
    }
  }
};

// Inlined WLS solver using workspace buffers (avoids allocations)
inline void solve_wls_inplace(const mat &X, const vec &y, const vec &w,
                              vec &residuals, SeparationReluWorkspace &ws,
                              bool reuse_factor) {
  const uword p = X.n_cols;
  if (p == 0) {
    residuals = y;
    return;
  }

  // Reuse workspace buffers
  mat &Xw = ws.Xw;
  mat &XtWX = ws.XtWX;
  vec &XtWy = ws.XtWy;
  mat &R = ws.R;
  vec &z = ws.z_wls;
  vec &beta = ws.beta;
  uvec &excluded = ws.excluded;

  // Resize Xw only if dimensions changed (common case: same size)
  if (Xw.n_rows != X.n_rows || Xw.n_cols != p) {
    Xw.set_size(X.n_rows, p);
  }

  if (!reuse_factor) {
    Xw = X.each_col() % w;
    XtWX = X.t() * Xw;
    chol_rank(R, excluded, ws.rank, XtWX, "upper");
  }
  XtWy = Xw.t() * y;

  beta.zeros();

  if (ws.rank == p) {
    // Full rank: solve via back-substitution
    solve(z, trimatl(R.t()), XtWy, solve_opts::fast);
    solve(beta, trimatu(R), z, solve_opts::fast);
  } else if (ws.rank > 0) {
    // Rank-deficient: solve on non-excluded columns
    const uvec included = find(excluded == 0);
    if (included.n_elem > 0) {
      const mat R_sub = R.submat(included, included);
      const vec XtWy_sub = XtWy.elem(included);
      vec z_sub;
      solve(z_sub, trimatl(R_sub.t()), XtWy_sub, solve_opts::fast);
      vec beta_sub;
      solve(beta_sub, trimatu(R_sub), z_sub, solve_opts::fast);
      beta.elem(included) = beta_sub;
    }
  }

  residuals = y - X * beta;
}

// Check that thresholding has not turned numerical noise into a direction
// outside the span of the regressors and fixed effects.
inline bool valid_separation_direction(const vec &z, const mat &X,
                                       FlatFEMap *fe_map,
                                       const CapybaraParameters &params) {
  const double norm_z = dot(z, z);
  if (norm_z == 0.0 || !std::isfinite(norm_z))
    return false;
  const vec centered_values = z - mean(z);
  const double total_variation = dot(centered_values, centered_values);
  if (total_variation == 0.0)
    return false;

  const uword n = z.n_elem;
  const uword p = X.n_cols;
  vec weights(n, fill::ones);
  mat centered(n, p + 1);
  centered.col(0) = z;
  if (p > 0)
    centered.cols(1, p) = X;
  if (fe_map != nullptr && fe_map->K > 0) {
    fe_map->update_weights(weights);
    center_variables(centered, weights, *fe_map,
                     std::min(params.center_tol, 1e-10), params.iter_center_max,
                     params.grand_acc_period);
  }
  const vec centered_z = centered.col(0);
  const mat centered_X = p > 0 ? mat(centered.cols(1, p)) : mat(n, 0);
  SeparationReluWorkspace work;
  work.ensure_size(n, 0, p);
  vec resid(n);
  solve_wls_inplace(centered_X, centered_z, weights, resid, work, false);
  return dot(resid, resid) <= 1e-3 * total_variation;
}

// ppmlhdfe's prettify_z: rescale the certificate so that its most common
// positive value (to 6 decimals) becomes 1, when the factor is moderate
inline void rescale_separation_certificate(vec &z) {
  std::unordered_map<long long, uword> counts;
  long long mode = 0;
  uword best = 0;
  for (uword i = 0; i < z.n_elem; ++i) {
    if (z(i) > 0.0) {
      const long long key = std::llround(1e6 * z(i));
      const uword c = ++counts[key];
      if (c > best || (c == best && key < mode)) {
        best = c;
        mode = key;
      }
    }
  }
  if (mode <= 0)
    return;
  const double factor = 1e6 / static_cast<double>(mode);
  if (factor >= 0.01 && factor <= 100.0)
    z *= factor;
}

// Main ReLU separation detection algorithm
inline SeparationResult detect_separation_relu(
    const vec &y, const mat &X, const vec &w, const CapybaraParameters &params,
    FlatFEMap *fe_map = nullptr, SeparationReluWorkspace *ws = nullptr) {
  SeparationResult result;
  result.converged = false;
  result.num_separated = 0;

  const uword n = y.n_elem;

  const uvec boundary_sample = find(y == 0);
  const uvec interior_sample = find(y > 0);
  const uword num_boundary = boundary_sample.n_elem;
  const uword *bnd_ptr = boundary_sample.memptr();
  const uword *int_ptr = interior_sample.memptr();
  const uword num_interior = interior_sample.n_elem;

  if (num_boundary == 0) {
    result.converged = true;
    return result;
  }

  const uword p = X.n_cols;

  // Use workspace if provided, otherwise create local buffers
  SeparationReluWorkspace local_ws;
  SeparationReluWorkspace &work = ws ? *ws : local_ws;
  work.ensure_size(n, num_boundary, p);

  vec &xbd = work.xbd;
  vec &xbd_prev1 = work.xbd_prev1;
  vec &xbd_prev2 = work.xbd_prev2;
  vec &resid = work.resid;
  vec &u = work.u;
  vec &weights = work.weights;
  vec &boundary_xbd = work.boundary_xbd;

  xbd.zeros();
  xbd_prev1.zeros();
  xbd_prev2.zeros();

  // Initialize u = indicator(y == 0)
  u.zeros();
  for (uword i = 0; i < num_boundary; ++i) {
    u(bnd_ptr[i]) = 1.0;
  }

  const double M = 1.0 / std::sqrt(datum::eps);
  // ppmlhdfe's implied tolerance scales by the ratio of the 1-norms of X on
  // the unconstrained (y > 0) and constrained (y == 0) samples
  double norm_ratio = 1.0;
  if (p > 0 && num_interior > 0) {
    const double norm_int =
        max(sum(abs(X.rows(interior_sample)), 0));
    const double norm_bnd =
        max(sum(abs(X.rows(boundary_sample)), 0));
    if (norm_bnd > 0.0)
      norm_ratio = std::max(norm_int / norm_bnd, 1.0);
  }

  // Acceleration for stuck convergence: boundary obs whose predictions keep
  // decreasing get larger weights
  double ee_cumulative = 0.0;
  const double ee_boundary = static_cast<double>(num_boundary);
  double progress_ratio_prev1 = 0.0;
  double progress_ratio_prev2 = 0.0;
  uword num_candidates_prev1 = 0;
  uword num_candidates_prev2 = 0;
  bool convergence_is_stuck = false;
  double acceleration_value = 1.0;

  for (uword iter = 0; iter < params.sep_max_iter; ++iter) {
    if (iter % 100 == 0)
      check_user_interrupt();

    // Shift xbd history for acceleration detection
    std::swap(xbd_prev2, xbd_prev1);
    std::swap(xbd_prev1, xbd);

    // Build weights with potential acceleration (reuse buffer)
    weights.ones();
    double *wgt_ptr = weights.memptr();
    for (uword i = 0; i < num_interior; ++i) {
      wgt_ptr[int_ptr[i]] = M;
    }

    // Apply acceleration to stuck negative boundary observations
    if (convergence_is_stuck && iter > 3) {
      const double neg_tol = -0.1 * params.sep_tol;
      for (uword i = 0; i < num_boundary; ++i) {
        const uword idx = bnd_ptr[i];
        if (xbd_prev1(idx) < neg_tol && xbd_prev2(idx) < 1.01 * xbd_prev1(idx))
          wgt_ptr[idx] = acceleration_value;
      }
    }

    if (fe_map != nullptr && fe_map->K > 0) {
      mat centered(n, p + 1);
      centered.col(0) = u;
      if (p > 0)
        centered.cols(1, p) = X;
      fe_map->update_weights(weights);
      center_variables(centered, weights, *fe_map,
                       std::min(params.center_tol, 1e-10),
                       params.iter_center_max, params.grand_acc_period);
      const vec centered_u = centered.col(0);
      const mat centered_X = p > 0 ? mat(centered.cols(1, p)) : mat(n, 0);
      solve_wls_inplace(centered_X, centered_u, weights, resid, work, false);
    } else {
      // Before acceleration, X and the regression weights are unchanged.
      solve_wls_inplace(X, u, weights, resid, work,
                        iter > 0 && !convergence_is_stuck);
    }
    xbd = u - resid;

    const double epsilon =
        std::max(dot(u, u) / M * norm_ratio * norm_ratio, 1e-8);
    const double delta = epsilon + params.sep_tol;

    ee_cumulative += dot(resid, resid);
    const double progress_ratio = 100.0 * ee_cumulative / ee_boundary;
    uword num_candidates = 0;
    for (uword i = 0; i < num_boundary; ++i) {
      if (xbd(bnd_ptr[i]) > delta)
        ++num_candidates;
    }

    if (!convergence_is_stuck && iter > 3) {
      if (progress_ratio - progress_ratio_prev2 < 1.0 &&
          num_candidates == num_candidates_prev2) {
        convergence_is_stuck = true;
        acceleration_value = 4.0;
      }
    } else if (convergence_is_stuck) {
      acceleration_value = std::min(256.0, 4.0 * acceleration_value);
    }
    progress_ratio_prev2 = progress_ratio_prev1;
    progress_ratio_prev1 = progress_ratio;
    num_candidates_prev2 = num_candidates_prev1;
    num_candidates_prev1 = num_candidates;

    // Enforce constraints on interior (direct access)
    double *xbd_ptr = xbd.memptr();
    for (uword i = 0; i < num_interior; ++i) {
      xbd_ptr[int_ptr[i]] = 0.0;
    }

    // Extract boundary_xbd and zero out near-zero values (direct access)
    const double neg_delta = -0.1 * delta;
    for (uword i = 0; i < num_boundary; ++i) {
      uword idx = bnd_ptr[i];
      double val = xbd_ptr[idx];
      if (val > neg_delta && val < delta) {
        xbd_ptr[idx] = 0.0;
        val = 0.0;
      }
      boundary_xbd(i) = xbd_ptr[idx];
    }

    // Check separation - all non-negative means we found it
    bool all_nonneg = true;
    for (uword i = 0; i < num_boundary && all_nonneg; ++i) {
      if (boundary_xbd(i) < 0)
        all_nonneg = false;
    }
    if (all_nonneg) {
      if (!valid_separation_direction(xbd, X, fe_map, params)) {
        result.iterations = iter + 1;
        return result;
      }
      rescale_separation_certificate(xbd);
      const uvec sep_ind_local = find(boundary_xbd > 0);
      result.separated_obs = boundary_sample.elem(sep_ind_local);
      result.num_separated = result.separated_obs.n_elem;
      result.support = xbd;
      result.converged = true;
      result.iterations = iter + 1;
      return result;
    }

    // No negative residuals: by the normal equations (X'e = 0) no further
    // separated observations can be uncovered. With candidates present the
    // shortcut can discard small but genuine positive values, so keep
    // iterating instead.
    if (num_candidates == 0) {
      resid.clean(params.sep_zero_tol);
      if (resid.elem(boundary_sample).min() >= 0.0) {
        result.converged = true;
        result.iterations = iter + 1;
        return result;
      }
    }

    // ReLU update: u = max(xbd, 0) on boundary (direct access)
    u.zeros();
    double *u_ptr = u.memptr();
    for (uword i = 0; i < num_boundary; ++i) {
      u_ptr[bnd_ptr[i]] = std::max(boundary_xbd(i), 0.0);
    }

    result.iterations = iter + 1;
  }

  return result;
}

} // namespace capybara

#endif // CAPYBARA_SEPARATION_RELU_H
