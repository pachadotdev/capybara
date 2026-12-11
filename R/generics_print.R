# srr_stats
# {G1.0} Implements `print` methods for various model objects (`apes`, `feglm`, `felm`) and their summaries.
# {G2.1a} Ensures that input objects are of the expected class (`apes`, `feglm`, `felm`, or summaries of these classes).
# {G3.2} Provides detailed output, including coefficients, significance levels, and iteration counts, tailored to the model type.
# {G3.3} Includes well-structured significance indicators (`***`, `**`, `*`, `.`) for coefficient p-values.
# {G5.2a} Outputs are formatted for clarity, with aligned columns and headers.
# {G5.4a} Validates consistency of printed summaries across model types, ensuring uniform presentation.
# {RE4.17} Specific default `print()` method for summaries and coefficients.
# {RE5.0} Reduces cyclomatic complexity by modularizing summary and print methods.
# {RE5.2} Facilitates easy interpretation of model summaries, including R-squared, deviance, and fixed-effects estimates.
# {RE5.3} Designed for extensibility to accommodate additional model types or summary elements.

#' @title Refactors for and 'feglm' summaries
#' @description Reduces the cyclomatic complexity of print.summary.feglm
#' @noRd
summary_formula_ <- function(x) {
  cat("Formula: ")
  print(x[["formula"]])
}

#' @title Refactors for and 'feglm' summaries
#' @description Reduces the cyclomatic complexity of print.summary.feglm
#' @noRd
summary_family_ <- function(x) {
  fam <- x[["family"]]
  cat(
    "\nFamily: ",
    gsub("^([a-z])", "\\U\\1", fam[["family"]], perl = TRUE),
    "\n",
    sep = ""
  )
}

#' @title Refactors for and 'feglm' summaries
#' @description Reduces the cyclomatic complexity of print.summary.feglm
#' @noRd
summary_estimates_ <- function(x, digits) {
  # Use pre-computed coefficient table from C++ (already has row/col names)
  coefficients <- x[["coef_table"]]

  # Skip printing if there are no slope coefficients (fixed effects only models)
  if (is.null(coefficients) || nrow(coefficients) == 0) {
    cat("\nNo slope coefficients\n")
    return(invisible(NULL))
  }

  cat("\nEstimates:\n\n")

  coefmat <- as.data.frame(coefficients)

  coefmat <- summary_estimates_signif_(coefmat, digits)
  coefmat <- summary_estimates_cols_(coefmat, digits)

  coef_width <- max(nchar(rownames(coefmat))) + 2L
  max_widths <- summary_estimates_max_width_(coefmat)

  summary_estimates_header_(coef_width, max_widths, colnames(coefficients))
  summary_estimates_dashes_(coef_width, max_widths)
  summary_estimates_print_rows_(coefmat, coef_width, max_widths)

  cat("\nSignificance codes: ** p < 0.01; * p < 0.05; + p < 0.10\n")
}

summary_estimates_signif_ <- function(coefmat, digits) {
  last_col <- max(ncol(coefmat))
  pval_col <- coefmat[, last_col]

  pval_col <- vapply(
    pval_col,
    function(x) {
      if (is.na(x)) {
        return("NA")
      }
      formatted <- formatC(x, format = "f", digits = digits)
      if (x < 0.01) {
        paste(formatted, "** ")
      } else if (x < 0.05) {
        paste(formatted, "*  ")
      } else if (x < 0.1) {
        paste(formatted, "+  ")
      } else {
        formatted
      }
    },
    character(1)
  )

  pval_col <- gsub("\\*\\s+$", "*", pval_col)
  pval_col <- gsub("\\+\\s+$", "+", pval_col)

  signif_width <- max(nchar(pval_col))
  coefmat[, last_col] <- sprintf("%-*s", signif_width, pval_col)

  coefmat
}

summary_estimates_cols_ <- function(coefmat, digits) {
  n_cols <- ncol(coefmat) - 1
  coefmat[1:n_cols] <- lapply(coefmat[1:n_cols], function(col) {
    vapply(
      col,
      function(x) {
        if (is.na(x)) {
          "NA"
        } else {
          formatC(as.double(x), format = "f", digits = digits)
        }
      },
      character(1)
    )
  })
  coefmat
}

summary_estimates_max_width_ <- function(coefmat) {
  # max_widths <- c(nchar("Estimate"), nchar("Std. Error"), nchar("t value"),
  #   nchar("Pr(>|t|)"))
  max_widths <- c(8L, 10L, 7L, 8L)

  Reduce(
    function(widths, i) {
      row_values <- coefmat[i, ]
      mapply(
        function(value, width) {
          max(width, nchar(value))
        },
        value = row_values,
        width = widths
      )
    },
    seq_len(nrow(coefmat)),
    init = max_widths
  )
}

summary_estimates_header_ <- function(coef_width, max_widths, col_names) {
  header <- mapply(
    function(name, width) {
      sprintf("| %-*s", width, name)
    },
    name = col_names,
    width = max_widths + 1L
  )

  cat(
    "|",
    paste(rep(" ", coef_width), collapse = ""),
    paste(header, collapse = ""),
    "|\n",
    sep = ""
  )
}

summary_estimates_dashes_ <- function(coef_width, max_widths) {
  dashes <- mapply(
    function(width) {
      sprintf("|%s", paste(rep("-", width), collapse = ""))
    },
    width = max_widths + 2L
  )

  cat(
    "|",
    paste(rep("-", coef_width), collapse = ""),
    paste(dashes, collapse = ""),
    "|\n",
    sep = ""
  )
}

summary_estimates_print_rows_ <- function(coefmat, coef_width, max_widths) {
  invisible(lapply(seq_len(nrow(coefmat)), function(i) {
    cat("| ", sprintf("%-*s", coef_width - 1L, rownames(coefmat)[i]), sep = "")
    row_values <- coefmat[i, ]
    formatted_values <- mapply(
      function(value, width) {
        sprintf("| %*s ", width, value)
      },
      value = row_values,
      width = max_widths
    )

    cat(formatted_values, "|\n", sep = "")
  }))
}

#' @title Refactors for and 'feglm' summaries
#' @description Reduces the cyclomatic complexity of print.summary.feglm
#' @noRd
summary_r2_ <- function(x, digits) {
  cat(
    sprintf("\nR-squared%*s:", nchar("Adj. "), " "),
    format(x[["r_squared"]], digits = digits, nsmall = 2L),
    "\n"
  )
  cat(
    "Adj. R-squared:",
    format(x[["adj_r_squared"]], digits = digits, nsmall = 2L),
    "\n"
  )
}

#' @title Refactors for and 'feglm' summaries
#' @description Reduces the cyclomatic complexity of print.summary.feglm
#' @noRd
summary_r_squared_ <- function(x, digits) {
  fam <- x[["family"]]
  if (fam[["family"]] == "poisson" && !is.null(x[["r_squared"]])) {
    cat(
      "\nPseudo R-squared:",
      format(x[["r_squared"]], digits = digits, nsmall = 2L),
      "\n"
    )
  }
}

#' @title Refactors for and 'feglm' summaries
#' @description Reduces the cyclomatic complexity of print.summary.feglm
#' @noRd
summary_nobs_ <- function(x) {
  nobs_vec <- x[["nobs"]]

  # Check if we have separation info (Poisson models)
  has_separated <- !is.null(nobs_vec[["nobs_separated"]]) &&
    nobs_vec[["nobs_separated"]] > 0

  if (has_separated) {
    # Show "Separated" instead of "Missing" for Poisson models with separation
    cat(
      "\nNumber of observations:",
      paste0("Full ", nobs_vec[["nobs"]] + nobs_vec[["nobs_separated"]], ";"),
      paste0("Separated ", nobs_vec[["nobs_separated"]], ";"),
      paste0("Perfect classification ", nobs_vec[["nobs_pc"]]),
      "\n"
    )
  } else {
    # Standard output for models without separation
    missing_count <- if (!is.null(nobs_vec[["nobs_na"]])) {
      nobs_vec[["nobs_na"]]
    } else {
      0
    }
    cat(
      "\nNumber of observations:",
      paste0("Full ", nobs_vec[["nobs"]], ";"),
      paste0("Missing ", missing_count, ";"),
      paste0("Perfect classification ", nobs_vec[["nobs_pc"]]),
      "\n"
    )
  }
}

#' @title Refactors for and 'feglm' summaries
#' @description Reduces the cyclomatic complexity of print.summary.feglm
#' @noRd
summary_fixed_effects_ <- function(x) {
  fe_levels <- x[["fe_levels"]]

  if (is.null(fe_levels) || length(fe_levels) == 0L) {
    return(invisible(NULL))
  }

  cat("\nFixed effects:\n")
  for (k in seq_along(fe_levels)) {
    cat("  ", names(fe_levels)[k], ": ", fe_levels[[k]], "\n", sep = "")
  }
}

#' @title Refactors for and 'feglm' summaries
#' @description Reduces the cyclomatic complexity of print.summary.feglm
#' @noRd
summary_fisher_ <- function(x, digits) {
  if (is.null(x[["theta"]])) {
    cat("\nNumber of Fisher Scoring iterations:", x[["iter"]], "\n")
  } else {
    cat("\nNumber of Fisher Scoring iterations:", x[["iter"]])
    cat("\nNumber of outer iterations:", x[["iter.outer"]])
    cat(
      "\ntheta= ",
      format(x[["theta"]], digits = digits, nsmall = 2L),
      ", std. error= ",
      format(attr(x[["theta"]], "SE"), digits = digits, nsmall = 2L),
      "\n",
      sep = ""
    )
  }
}

#' @title Print method for 'feglm' objects (detailed output)
#' @description Similar to the 'print' method for 'glm' objects
#' @param x 'feglm' object
#' @param digits how many digits to display
#' @param ... additional arguments for S3 compliance (unused)
#' @exportS3Method
#' @noRd
print.feglm <- function(x, digits = max(3L, getOption("digits") - 3L), ...) {
  summary_formula_(x)

  summary_family_(x)

  summary_estimates_(x, digits)

  summary_r_squared_(x, digits)

  summary_fixed_effects_(x)

  summary_nobs_(x)

  summary_fisher_(x, digits)

  invisible(x)
}

#' @title Print method for 'summary.feglm' objects
#' @description Similar to the 'print' method for 'summary.glm' objects
#' @param x 'summary.feglm' object
#' @param digits how many digits to display
#' @param ... additional arguments for S3 compliance (unused)
#' @exportS3Method
#' @noRd
print.summary.feglm <- function(
  x,
  digits = max(3L, getOption("digits") - 3L),
  ...
) {
  print.feglm(x, digits = digits, ...)
}

#' @title Print method for 'felm' objects (detailed output)
#' @description Similar to the 'print' method for 'lm' objects
#' @param x 'felm' object
#' @param digits how many digits to display
#' @param ... additional arguments for S3 compliance (unused)
#' @exportS3Method
print.felm <- function(x, digits = max(3L, getOption("digits") - 3L), ...) {
  summary_formula_(x)

  summary_estimates_(x, digits)

  summary_r2_(x, digits)

  summary_fixed_effects_(x)

  summary_nobs_(x)

  invisible(x)
}

#' @title Print method for 'summary.felm' objects
#' @description Similar to the 'print' method for 'summary.lm' objects
#' @param x 'summary.felm' object
#' @param digits how many digits to display
#' @param ... additional arguments for S3 compliance (unused)
#' @exportS3Method
print.summary.felm <- function(
  x,
  digits = max(3L, getOption("digits") - 3L),
  ...
) {
  print.felm(x, digits = digits, ...)
}

#' title Print method for regression tables
#' @param x A summary_table object
#' @param ... additional arguments for S3 compliance (unused)
#' @exportS3Method
print.summary_table <- function(x, ...) {
  cat(x$content, sep = "\n")
  invisible(x)
}

#' @title Print method for regression tables
#' @param x 'feglm' object
#' @param ... additional arguments for S3 compliance (unused)
#' @exportS3Method
print.capybara_separation <- function(x, ...) {
  cat("Separation Check Result\n")
  cat("-----------------------\n")
  cat("Separated observations:", x$num_separated, "\n")
  cat("Converged:", x$converged, "\n")
  if (x$num_separated > 0 && length(x$separated_obs) <= 20) {
    cat("Observation indices:", paste(x$separated_obs, collapse = ", "), "\n")
  } else if (x$num_separated > 0) {
    cat(
      "First 20 observation indices:",
      paste(head(x$separated_obs, 20), collapse = ", "),
      "...\n"
    )
  }
  invisible(x)
}

#' @title Print a wild score bootstrap Poisson model
#' @description Displays the full-sample model and bootstrap inference,
#'  including basic confidence intervals.
#' @param x An object returned by \code{\link{fepoisson_wild_bootstrap}}.
#' @param digits Number of digits after the decimal point in the estimates table.
#' @param ... Additional arguments for S3 compatibility (unused).
#' @return The object \code{x}, invisibly.
#' @seealso \link{fepoisson_wild_bootstrap}
#' @exportS3Method
print.fepoisson_wild_bootstrap <- function(
  x, digits = max(3L, getOption("digits") - 3L), ...
) {
  fit <- x[["fit"]]
  summary_formula_(fit)
  summary_family_(fit)

  cat(
    "\nWild score bootstrap:", nrow(x$draws), "draws,",
    x$n_clusters, "clusters\n"
  )
  cat("\nEstimates (", format(100 * x$level, trim = TRUE),
    "% basic bootstrap confidence intervals):\n\n",
    sep = ""
  )
  coefmat <- as.data.frame(cbind(
    Estimate = x$coefficients, `Bootstrap SE` = x$se,
    lower = x$ci[, 1L], upper = x$ci[, 2L], `Bootstrap p` = x$p_value
  ))
  coefmat <- summary_estimates_signif_(coefmat, digits)
  coefmat <- summary_estimates_cols_(coefmat, digits)
  coef_width <- max(nchar(rownames(coefmat))) + 2L
  max_widths <- pmax(nchar(names(coefmat)), vapply(coefmat, function(col) {
    max(nchar(col))
  }, integer(1)))
  summary_estimates_header_(coef_width, max_widths, names(coefmat))
  summary_estimates_dashes_(coef_width, max_widths)
  summary_estimates_print_rows_(coefmat, coef_width, max_widths)
  cat("\nSignificance codes: ** p < 0.01; * p < 0.05; + p < 0.10\n")

  summary_r_squared_(fit, digits)
  summary_fixed_effects_(fit)
  nobs <- fit[["nobs"]]
  cat(
    "\nNumber of observations:",
    paste0("Full ", nobs[["nobs_full"]], ";"),
    paste0("Missing ", nobs[["nobs_na"]], ";"),
    paste0("Separated ", nobs[["nobs_separated"]], ";"),
    paste0("Used ", nobs[["nobs"]]), "\n"
  )
  summary_fisher_(fit, digits)
  invisible(x)
}
