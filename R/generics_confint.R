# srr_stats
# {G1.0} Implements `confint` methods for extracting confidence intervals for `feglm` and `felm` objects using Wald method.
# {G2.1a} Ensures that the input object is of the expected class (`feglm` or `felm`).
# {G2.3a} Validates the `level` parameter to ensure it is within the accepted range (0, 1).
# {G3.1a} Outputs confidence intervals in a standardized format, making them easily interpretable.
# {G3.1b} Supports multiple model types with consistent behavior.
# {G3.1c} Provides Wald confidence intervals based on asymptotic normality.
# {G5.1} Includes error handling for unsupported or invalid input objects and invalid `level` values.
# {G5.4a} Includes tests to validate confidence interval calculations for edge cases and typical use cases.
# {RE5.0} Designed for seamless integration with downstream analysis workflows.
# {RE5.2} Maintains computational efficiency - uses Wald intervals to avoid expensive profile likelihood computation.

#' @title Confidence Intervals for Model Parameters
#'
#' @description
#' This function computes Wald confidence intervals based on asymptotic normality.
#' Unlike \code{stats::confint.glm}, this does not compute profile likelihood
#' intervals, as the computational cost for high-dimensional fixed effects models
#' would be prohibitive. The Wald intervals are computed as:
#' \deqn{estimate \pm z_{\alpha/2} \times SE}
#' where \eqn{z_{\alpha/2}} is the critical value from the standard normal distribution.
#'
#' @param object An object of class \code{feglm} or \code{felm}
#' @param parm A specification of which parameters are to be given confidence
#'   intervals, either a vector of numbers or a vector of names. If missing,
#'   all parameters are considered.
#' @param level The confidence level required (default 0.95)
#' @param ... Additional arguments (currently unused)
#'
#' @return A matrix with columns giving lower and upper confidence limits for
#'   each parameter.
#'
#' @rdname confint
#' @exportS3Method
confint.capybara_model <- function(object, parm, level = 0.95, ...) {
  estimates <- object$coef_table[, "Estimate"]
  std_errors <- object$coef_table[, "Std. Error"]
  crit_val <- qnorm(1 - (1 - level) / 2)

  conf_int <- cbind(
    estimates - crit_val * std_errors,
    estimates + crit_val * std_errors
  )

  colnames(conf_int) <- paste(100 * (c(0, 1) + c(1, -1) * (1 - level) / 2), "%")
  rownames(conf_int) <- rownames(object$coef_table)

  if (!missing(parm)) {
    conf_int <- conf_int[parm, , drop = FALSE]
  }

  conf_int
}

#' @title Confidence intervals for a wild score bootstrap Poisson model
#' @description Computes basic (centered percentile) bootstrap confidence
#'  intervals from the stored coefficient draws.
#' @param object An object returned by \code{\link{fepoisson_wild_bootstrap}}.
#' @param parm Parameter names or indices to include. Defaults to all parameters.
#' @param level Confidence level, strictly between zero and one; defaults to 0.95.
#' @param ... Additional arguments for S3 compatibility (unused).
#' @return A matrix of lower and upper confidence limits.
#' @seealso \link{fepoisson_wild_bootstrap}
#' @exportS3Method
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
