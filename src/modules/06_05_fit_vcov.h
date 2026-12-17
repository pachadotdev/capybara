#ifndef CAPYBARA_GLM_VCOV_H
#define CAPYBARA_GLM_VCOV_H

namespace capybara {

///////////////////////////////////////////////////////////////////////////
// Shared helpers
///////////////////////////////////////////////////////////////////////////

// Inverse of a symmetric matrix, falling back to a general inverse. Returns
// false when the matrix is singular.
inline bool inv_sym_or_gen(mat &H_inv, const mat &H) {
  return inv_sympd(H_inv, H) || inv(H_inv, H);
}

// Small-sample adjustment G / (G - 1)
inline double cluster_adjustment(uword G) {
  return (G > 1) ? static_cast<double>(G) / (G - 1.0) : 1.0;
}

// Observation -> group index map from a list of per-group observation indices
inline std::vector<uword> obs_to_group_map(const field<uvec> &groups,
                                           uword n) {
  std::vector<uword> map(n);
  for (uword g = 0; g < groups.n_elem; ++g) {
    const uvec &idx = groups(g);
    for (uword i = 0; i < idx.n_elem; ++i) {
      map[idx(i)] = g;
    }
  }
  return map;
}

// Cluster-level scores s_g = sum_{i in g} resid_i * MX_i, returned as a p * G
// matrix. Columns of MX are traversed contiguously and no n * p score matrix
// is allocated.
inline mat cluster_scores(const mat &MX, const vec &resid,
                          const field<uvec> &groups) {
  const uword p = MX.n_cols;
  const uword G = groups.n_elem;
  const double *r_ptr = resid.memptr();
  mat S(p, G, fill::zeros);

  for (uword g = 0; g < G; ++g) {
    const uword *idx = groups(g).memptr();
    const uword ng = groups(g).n_elem;
    double *s = S.colptr(g);
    for (uword j = 0; j < p; ++j) {
      const double *xj = MX.colptr(j);
      double acc = 0.0;
      for (uword i = 0; i < ng; ++i) {
        acc += xj[idx[i]] * r_ptr[idx[i]];
      }
      s[j] = acc;
    }
  }
  return S;
}

// Groups defined by the (g, h) combination of two group maps. `key` holds the
// packed pair index g * G2 + h of every resulting group.
struct PairGroups {
  field<uvec> groups;
  std::vector<uword> key;
};

inline PairGroups pair_groups(const std::vector<uword> &map1,
                              const std::vector<uword> &map2, uword G2) {
  const uword n = map1.size();
  std::unordered_map<uword, uword> pair_map;
  pair_map.reserve(n);
  std::vector<std::vector<uword>> buckets;
  PairGroups out;

  for (uword i = 0; i < n; ++i) {
    const uword key = map1[i] * G2 + map2[i];
    auto it = pair_map.find(key);
    if (it == pair_map.end()) {
      pair_map.emplace(key, buckets.size());
      out.key.push_back(key);
      buckets.push_back({i});
    } else {
      buckets[it->second].push_back(i);
    }
  }

  out.groups.set_size(buckets.size());
  for (uword g = 0; g < buckets.size(); ++g) {
    out.groups(g) = uvec(buckets[g]);
  }
  return out;
}

///////////////////////////////////////////////////////////////////////////
// Clustered covariance matrix (Sandwich estimator)
///////////////////////////////////////////////////////////////////////////

// MX: centered design matrix (n * p)
// resid: score residual (n); score_i = resid_i * MX_i
// H: Hessian matrix (p * p), i.e., MX' W MX
// cluster_groups: observation indices for each cluster
// Returns: sandwich covariance matrix (p * p)

inline mat sandwich_vcov_resid_(const mat &MX, const vec &resid, const mat &H,
                                const field<uvec> &cluster_groups) {
  const uword p = MX.n_cols;

  mat H_inv;
  if (!inv_sym_or_gen(H_inv, H)) {
    return mat(p, p, fill::value(datum::inf));
  }

  // Meat: B = sum_g s_g s_g'
  const mat S = cluster_scores(MX, resid, cluster_groups);
  const mat B = S * S.t();

  return (cluster_adjustment(cluster_groups.n_elem) * H_inv) * B * H_inv;
}

///////////////////////////////////////////////////////////////////////////
// Two-way cluster covariance matrix (Cameron-Gelbach-Miller 2011)
// V_{2way} = V_{c1} + V_{c2} - V_{c1 * c2}
///////////////////////////////////////////////////////////////////////////

inline mat sandwich_vcov_twoway_resid_(const mat &MX, const vec &resid,
                                       const mat &H,
                                       const field<uvec> &cl1_groups,
                                       const field<uvec> &cl2_groups) {
  const uword n = MX.n_rows;
  const PairGroups cl12 =
      pair_groups(obs_to_group_map(cl1_groups, n),
                  obs_to_group_map(cl2_groups, n), cl2_groups.n_elem);

  return sandwich_vcov_resid_(MX, resid, H, cl1_groups) +
         sandwich_vcov_resid_(MX, resid, H, cl2_groups) -
         sandwich_vcov_resid_(MX, resid, H, cl12.groups);
}

///////////////////////////////////////////////////////////////////////////
// Heteroskedastic-robust (HC0) covariance matrix
///////////////////////////////////////////////////////////////////////////

// HC0: V = H^{-1} * (sum_i e_i^2 * x_i x_i') * H^{-1}
// This is the sandwich with every observation as its own cluster.
// Works for both LM and GLM; just pass the demeaned design matrix (MX)
// and the fitted residuals e = y - mu (or y - fitted for LM).

inline mat sandwich_vcov_hetero_(const mat &MX, const vec &resid,
                                 const mat &H) {
  const uword p = MX.n_cols;

  mat H_inv;
  if (!inv_sym_or_gen(H_inv, H)) {
    return mat(p, p, fill::value(datum::inf));
  }

  // Meat: sum_i e_i^2 x_i x_i' = MX' diag(e^2) MX (single BLAS call)
  const mat meat = symmatu(MX.t() * (MX.each_col() % square(resid)));

  return H_inv * meat * H_inv;
}

///////////////////////////////////////////////////////////////////////////
// Dyadic for M-estimators and GMM
///////////////////////////////////////////////////////////////////////////

// This borrows from
// Dyad-Robust Inference for International Trade Data
// Colin Cameron (U.C. Davis) and Doug Miller (Cornell University) .
// Presented at IAAE session at ASSA Meetings
// January 5, 2024

// Consider dyads for countries g and h
// For simplicity consider cross-section data
// y_{gh} = x'_{gh} \beta + u_{gh}.
// Errors correlated between dyads (g,h) with at least one of g and h in common
// $E[u_{gh} u_{g' h'} | x_{gh} , x_{g' h'}] = 0
// unless $g = g'$ or $h = h'$ or $g = h'$ or $h = g'$
// Extra complication over two-way clustering is $g = h'$ or $h = g'$.
// Results generalize immediately to multiple observations per data such
// as panel data
// y_{ght} = x'_{ght} \beta + u_{ght}.

// Example: G=4 countries and bidirectional trade
// Six Pairs (1, 2), (1, 3), (1, 4), (2, 3), (2, 4) and (3, 4)
//  country-pair: only (g , h) = (g 0, h0) diagonal entries denoted CP
//  two-way: g = g 0 and/or h = h0 denoted CP and 2way.
//  dyadic: also g = h0 or h = g 0 denoted CP, 2way and DYAD.
// (g,h) / (g',h') | (1,2) | (1,3) | (1,4) | (2,3) | (2,4) | (3,4)
// ----------------|-------|-------|-------|-------|-------|-------
// (1,2)           | CP    | 2way  | 2way  | DYAD  | DYAD  |
// (1,3)           | 2way  | CP    | 2way  | 2way  |       | DYAD |
// (1,4)           | 2way  | 2way  | CP    |       | 2way  | 2way |
// (2,3)           | DYAD  | 2way  |       | CP    | 2way  | DYAD |
// (2,4)           | DYAD  |       | 2way  | 2way  | CP    | 2way |
// (3,4)           |       | DYAD  | 2way  | DYAD  | 2way  |   CP |
// For small G large fraction of correlation matrix is nonzero
//  G = 10 : 38% of error correlations are nonzero
//  G = 30 : 13% of error correlations are nonzero.
// For large G the fraction potentially correlated ! 4/(G  1).

// Extends to m-estimators (e.g. probit), IV, and GMM.
// M-estimator based on $E[m_{gh} (theta)] = 0$ solves $\sum_{g,h} m_{gh}
// (\hat{\theta}) = 0$.
// $\hat{\theta}$ is asymptotically normal with
// $\hat{V}[\hat{\theta}] = \hat{A}^{-1} \hat{B} \hat{A}^{-1}$
// $\hat{A} = \sum_{g, h} \left. \frac{\partial m_{gh}}{\partial \theta}
// \hat{\theta} \right|_{\hat{\theta}}$
// $\hat{B} = \sum_{g, h} 1[g = g' or h = h' or g = h' or h = g'] \times
// \hat{m}_{gh} \hat{m}_{g'h'}$ Straightforward generalization to GMM.
//  Santos and Silva (2006) gravity model has dependent variable in levels
//  (rather than logs) use an exponential mean model with multiplicative fixed
//  effects estimate by Poisson quasi-MLE Graham (2020ba) provides a dyadic
//  empirical application.

// Dyadic clustering for M-estimators (score_i = resid_i * MX_i)
// Observations (g,h) and (g',h') are correlated if they share at least one
// entity: g==g', h==h', g==h', or h==g'. Entity IDs use an aligned codebook
// (same entity set for both dimensions).
//
// Meat (Cameron & Miller 2014):
//   B = B_11 + B_22 + B_12 + B_21 - B_same - B_rev
// with S1_g / S2_h entity scores and T_{gh} dyad-aggregate scores:
//   B_11   = sum_g S1_g S1_g'      [same entity 1]
//   B_22   = sum_h S2_h S2_h'      [same entity 2]
//   B_12   = sum_e S1_e S2_e'      [entity1_i = entity2_j]
//   B_21   = B_12'                 [entity2_i = entity1_j]
//   B_same = sum_{g,h} T_gh T_gh'  [same dyad, double-counted in B11+B22]
//   B_rev  = sum_{g,h} T_gh T_hg'  [reverse dyad, double-counted in B12+B21]
inline mat sandwich_vcov_mestimator_dyadic_(const mat &A, const mat &MX,
                                            const vec &resid,
                                            const field<uvec> &entity1_groups,
                                            const field<uvec> &entity2_groups) {
  const uword p = A.n_cols;
  const uword n_obs = MX.n_rows;
  const uword G1 = entity1_groups.n_elem;
  const uword G2 = entity2_groups.n_elem;

  mat A_inv;
  if (!inv_sym_or_gen(A_inv, A)) {
    return mat(p, p, fill::value(datum::inf));
  }

  const mat S1 = cluster_scores(MX, resid, entity1_groups); // p * G1
  const mat S2 = cluster_scores(MX, resid, entity2_groups); // p * G2

  const PairGroups dyads =
      pair_groups(obs_to_group_map(entity1_groups, n_obs),
                  obs_to_group_map(entity2_groups, n_obs), G2);
  const mat T = cluster_scores(MX, resid, dyads.groups); // p * n_dyads

  // Match every dyad (g,h) with its reverse (h,g), when present
  std::unordered_map<uword, uword> dyad_index;
  dyad_index.reserve(dyads.key.size());
  for (uword d = 0; d < dyads.key.size(); ++d) {
    dyad_index.emplace(dyads.key[d], d);
  }
  std::vector<uword> fwd, rev;
  for (uword d = 0; d < dyads.key.size(); ++d) {
    const uword g = dyads.key[d] / G2;
    const uword h = dyads.key[d] % G2;
    auto it = dyad_index.find(h * G2 + g);
    if (it != dyad_index.end()) {
      fwd.push_back(d);
      rev.push_back(it->second);
    }
  }

  // G1 == G2 after codebook alignment, so S1 and S2 columns pair up by entity
  const mat B12 = S1 * S2.t();
  mat B = S1 * S1.t() + S2 * S2.t() + B12 + B12.t() - T * T.t();
  if (!fwd.empty()) {
    B -= T.cols(uvec(fwd)) * T.cols(uvec(rev)).t();
  }

  return (cluster_adjustment(G1) * A_inv) * B * A_inv;
}

///////////////////////////////////////////////////////////////////////////
// Dispatcher shared by LM and GLM
///////////////////////////////////////////////////////////////////////////

// Computes the robust covariance selected by `vcov_type`. Returns false when
// no sandwich estimator applies (caller falls back to the model-based vcov).
// "m-estimator" and the default one-way cluster estimator are identical.
inline bool robust_vcov(mat &out, const std::string &vcov_type, const mat &MX,
                        const vec &resid, const mat &H,
                        const field<uvec> *cluster_groups,
                        const field<uvec> *entity1_groups,
                        const field<uvec> *entity2_groups) {
  const bool has_entities =
      entity1_groups != nullptr && entity2_groups != nullptr;

  if (vcov_type == "hetero") {
    out = sandwich_vcov_hetero_(MX, resid, H);
  } else if (vcov_type == "two-way" && has_entities) {
    out = sandwich_vcov_twoway_resid_(MX, resid, H, *entity1_groups,
                                      *entity2_groups);
  } else if (vcov_type == "m-estimator-dyadic" && has_entities) {
    out = sandwich_vcov_mestimator_dyadic_(H, MX, resid, *entity1_groups,
                                           *entity2_groups);
  } else if (cluster_groups != nullptr && cluster_groups->n_elem > 0) {
    out = sandwich_vcov_resid_(MX, resid, H, *cluster_groups);
  } else {
    return false;
  }
  return true;
}

} // namespace capybara

#endif // CAPYBARA_GLM_VCOV_H
