#' @title Wild score bootstrap for fixed-effects Poisson models
#'
#' @description Fits a Poisson model once and perturbs its fitted scores using
#'  the wild score bootstrap of Kline and Santos (2012).
#'
#' @inheritParams feglm
#' @param cluster Optional vector with one entry per row of `data`. Observations
#'  in the same cluster share a bootstrap weight. By default each observation
#'  receives its own weight. Missing cluster labels are not allowed in the
#'  estimation sample.
#' @param B Number of bootstrap draws, at least two.
#' @param level Confidence level, strictly between zero and one.
#' @param weights_type Distribution of the mean-zero, unit-variance wild weights:
#'  `"rademacher"`, `"mammen"`, or `"normal"`.
#' @param seed Optional seed passed to [set.seed()].
#'
#' @details
#' The score contribution is the fixed-effect-residualized regressor multiplied
#' by the Poisson residual and the observation weight. Contributions are summed
#' within clusters, multiplied by independent wild weights, and mapped to
#' coefficient perturbations using the inverse fitted Hessian. The model is not
#' re-estimated. Only structural coefficients are bootstrapped; inference on
#' fixed effects is not provided.
#'
#' Standard errors are the standard deviations of the draws. Confidence
#' intervals are basic (centered percentile) intervals. Two-sided p-values
#' compare the absolute observed estimate to the absolute centered bootstrap
#' draws, with a plus-one Monte Carlo correction. These are unstudentized,
#' unrestricted-score tests, not the studentized or null-restricted tests in
#' Kline and Santos. No finite-cluster correction is applied. Clusters must be
#' independent and inference relies on having sufficiently many clusters.
#' Fits with collinear regressors are not supported because the existing
#' `fepoisson` implementation cannot retain their reduced design matrix.
#'
#' @return A list of class `fepoisson_wild_bootstrap` containing the original
#'  `fit`, `coefficients`, bootstrap `draws`, `vcov`, `se`, `p_value`, `ci`,
#'  `level`, and number of clusters `n_clusters`.
#'
#' @references Kline, P. and Santos, A. (2012). A Score Based Approach to Wild
#'  Bootstrap Inference. Journal of Econometric Methods, 1(1).
#'
#' @examples
#' d <- rose2004[rose2004$year == 1999, ]
#' d <- d[d$ltrade > quantile(d$ltrade, 0.75), ]
#' fepoisson_wild_bootstrap(ltrade ~ ldist | ctry1, d,
#'   cluster = d$ctry1, B = 99, seed = 1)
#'
#' @export
fepoisson_wild_bootstrap <- function(
  formula = NULL, data = NULL, cluster = NULL, B = 999L, level = 0.95,
  weights_type = c("rademacher", "mammen", "normal"), weights = NULL,
  beta_start = NULL, eta_start = NULL, offset = NULL, control = NULL, seed = NULL
) {
  check_formula_(formula)
  check_data_(data)
  check_control_(control)
  weights_type <- match.arg(weights_type)
  if (!is.numeric(B) || length(B) != 1L || !is.finite(B) ||
      B < 2 || B != floor(B) || B > .Machine$integer.max) {
    stop("'B' must be an integer of at least 2.", call. = FALSE)
  }
  if (!is.numeric(level) || length(level) != 1L || !is.finite(level) ||
      level <= 0 || level >= 1) {
    stop("'level' must be a number between 0 and 1.", call. = FALSE)
  }
  if (!is.null(cluster) && (length(cluster) != nrow(data) || !is.null(dim(cluster)))) {
    stop("'cluster' must be a vector with one entry per row of 'data'.", call. = FALSE)
  }

  control[["keep_tx"]] <- TRUE
  control[["return_hessian"]] <- TRUE
  fit <- tryCatch(
    fepoisson(formula, data, weights = weights, beta_start = beta_start,
              eta_start = eta_start, offset = offset, control = control),
    error = function(e) {
      if (identical(conditionMessage(e),
                    "length of 'dimnames' [2] not equal to array extent")) {
        stop("Cannot retain the design matrix; remove collinear regressors before bootstrapping.",
             call. = FALSE)
      }
      stop(e)
    }
  )
  if (!isTRUE(fit[["conv"]])) {
    stop("The full-sample Poisson model did not converge.", call. = FALSE)
  }
  beta <- stats::setNames(fit[["coef_table"]][, 1L], rownames(fit[["coef_table"]]))
  keep <- fit[["model_indices"]]
  if (!is.matrix(fit[["tx"]]) || !is.matrix(fit[["hessian"]]) ||
      is.null(keep) || length(keep) == 0L || length(keep) != nrow(fit[["tx"]]) ||
      length(fit[["working_residuals"]]) != length(keep)) {
    stop("The fit does not contain aligned scores for the bootstrap.", call. = FALSE)
  }
  if (is.null(cluster)) cluster <- seq_len(nrow(data))
  cluster <- cluster[keep]
  if (anyNA(cluster)) {
    stop("'cluster' must not contain missing values in the estimation sample.", call. = FALSE)
  }
  groups <- match(cluster, unique(cluster))
  n_clusters <- max(groups)
  if (n_clusters < 2L) {
    stop("At least two clusters are required for bootstrap inference.", call. = FALSE)
  }
  wt <- if (is.null(weights)) {
    rep(1, length(keep))
  } else if (is.numeric(weights)) {
    weights[keep]
  } else if (is.character(weights)) {
    data[[weights]][keep]
  } else {
    data[[all.vars(weights)]][keep]
  }
  estimable <- is.finite(beta)
  if (!any(estimable) || ncol(fit[["tx"]]) != sum(estimable) ||
      nrow(fit[["hessian"]]) != sum(estimable) ||
      ncol(fit[["hessian"]]) != sum(estimable)) {
    stop("The fit does not contain aligned estimable coefficients and scores.", call. = FALSE)
  }
  if (!is.null(seed)) set.seed(seed)
  delta <- wild_score_draws_(fit[["tx"]], fit[["working_residuals"]],
                             as.double(wt), fit[["hessian"]], groups,
                             as.integer(B), weights_type)
  draws <- matrix(NA_real_, B, length(beta), dimnames = list(NULL, names(beta)))
  draws[, estimable] <- sweep(delta, 2L, beta[estimable], "+")
  v <- matrix(NA_real_, length(beta), length(beta), dimnames = list(names(beta), names(beta)))
  v[estimable, estimable] <- stats::cov(draws[, estimable, drop = FALSE])
  se <- sqrt(diag(v))
  p_value <- rep(NA_real_, length(beta))
  names(p_value) <- names(beta)
  p_value[estimable] <- (colSums(sweep(abs(delta), 2L, abs(beta[estimable]), ">=")) + 1) / (B + 1)
  ci <- matrix(NA_real_, length(beta), 2L,
               dimnames = list(names(beta), c("lower", "upper")))
  q <- apply(delta, 2L, stats::quantile, probs = c((1 - level) / 2, (1 + level) / 2),
             names = FALSE)
  q <- matrix(q, nrow = 2L)
  ci[estimable, ] <- cbind(beta[estimable] - q[2L, ], beta[estimable] - q[1L, ])

  structure(list(fit = fit, coefficients = beta, draws = draws, vcov = v,
                 se = se, p_value = p_value, ci = ci, level = level,
                 n_clusters = n_clusters), class = "fepoisson_wild_bootstrap")
}

#' @export
print.fepoisson_wild_bootstrap <- function(x, ...) {
  cat("Wild score bootstrap:", nrow(x$draws), "draws,",
      x$n_clusters, "clusters\n\n")
  print(cbind(Estimate = x$coefficients, `Bootstrap SE` = x$se,
              `Bootstrap p` = x$p_value, x$ci), ...)
  invisible(x)
}

#' @export
summary.fepoisson_wild_bootstrap <- function(object, ...) {
  object
}

#' @export
coef.fepoisson_wild_bootstrap <- function(object, ...) {
  object$coefficients
}

#' @export
vcov.fepoisson_wild_bootstrap <- function(object, ...) {
  object$vcov
}

#' @export
confint.fepoisson_wild_bootstrap <- function(object, parm, level = 0.95, ...) {
  if (!is.numeric(level) || length(level) != 1L || !is.finite(level) ||
      level <= 0 || level >= 1) {
    stop("'level' must be a number between 0 and 1.", call. = FALSE)
  }
  beta <- object$coefficients
  ci <- matrix(NA_real_, length(beta), 2L,
               dimnames = list(names(beta), c("lower", "upper")))
  estimable <- is.finite(beta)
  q <- apply(object$draws[, estimable, drop = FALSE], 2L, stats::quantile,
             probs = c((1 - level) / 2, (1 + level) / 2), names = FALSE)
  q <- matrix(q, nrow = 2L)
  ci[estimable, ] <- cbind(2 * beta[estimable] - q[2L, ],
                           2 * beta[estimable] - q[1L, ])
  if (!missing(parm)) ci <- ci[parm, , drop = FALSE]
  ci
}
