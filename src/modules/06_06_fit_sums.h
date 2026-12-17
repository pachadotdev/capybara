#ifndef CAPYBARA_GLM_SUMS_H
#define CAPYBARA_GLM_SUMS_H

namespace capybara {

///////////////////////////////////////////////////////////////////////////
// Group aggregation functions
///////////////////////////////////////////////////////////////////////////

// Per-group column sums of M (G * P): row g holds sum_{i in g} M_i.
// Columns are traversed contiguously (column-major storage).
inline mat accumulate_groups(const mat &M, const FlatFEMap &fe_map, uword k) {
  const uword n = M.n_rows;
  const uword P = M.n_cols;
  const uword G = fe_map.n_groups[k];
  const uword *gk = fe_map.fe_map[k].data();

  mat sums(G, P, fill::zeros);
  for (uword j = 0; j < P; ++j) {
    const double *m = M.colptr(j);
    double *s = sums.colptr(j);
    for (uword i = 0; i < n; ++i) {
      s[gk[i]] += m[i];
    }
  }
  return sums;
}

// Weighted group sums: sum_g (sum_i M_i / sum_i w_i) for each group g
inline vec group_sums(const mat &M, const vec &w, const FlatFEMap &fe_map,
                      uword k) {
  const uword n = M.n_rows;
  const uword G = fe_map.n_groups[k];
  const uword *gk = fe_map.fe_map[k].data();

  const mat group_num = accumulate_groups(M, fe_map, k);
  vec group_denom(G, fill::zeros);
  for (uword i = 0; i < n; ++i) {
    group_denom(gk[i]) += w(i);
  }

  // Groups with non-positive total weight contribute nothing
  vec inv_denom(G, fill::zeros);
  for (uword g = 0; g < G; ++g) {
    if (group_denom(g) > 0.0) {
      inv_denom(g) = 1.0 / group_denom(g);
    }
  }
  return group_num.t() * inv_denom;
}

// Group covariance: V = sum_g (M_g * N_g') where M_g, N_g are group sums
inline mat group_sums_cov(const mat &M, const mat &N, const FlatFEMap &fe_map,
                          uword k) {
  return accumulate_groups(M, fe_map, k).t() * accumulate_groups(N, fe_map, k);
}

// Group variance: V = sum_g (M_g * M_g') where M_g = sum_i M_i for obs in
// group g
inline mat group_sums_var(const mat &M, const FlatFEMap &fe_map, uword k) {
  const mat grp_sums = accumulate_groups(M, fe_map, k);
  return grp_sums.t() * grp_sums;
}

} // namespace capybara

#endif // CAPYBARA_GLM_SUMS_H
