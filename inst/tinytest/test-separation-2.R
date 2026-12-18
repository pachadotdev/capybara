# srr_stats (tests)
# {G5.4} Tests for separation detection in GLMs
# {G5.4a} Tests edge cases and typical separation scenarios
# {RE4.6} Validates separation detection algorithm

source(system.file("tinytest", "helper.R", package = "capybara"))

local({
  if (Sys.getenv("CAPYBARA_FULL_TESTING") != "yes") {
    return(NULL)
  }

  # Test the package's combined separation detector against the same labels.
  # Stata's tagsep mode instead runs ReLU alone.
  for (i in seq_len(17L)) {
    name <- paste0("bench", i)
    dat <- correia2019[[name]]
    xs <- grep("^x", names(dat), value = TRUE)
    ids <- grep("^id", names(dat), value = TRUE)

    # A constant is redundant when fixed effects are present, but avoids the
    # current formula parser's handling of an intercept-only right-hand side.
    if (length(xs) == 0L) {
      dat$benchmark_constant <- 1
      xs <- "benchmark_constant"
    }

    rhs <- paste(xs, collapse = " + ")
    if (length(ids) > 0L) {
      rhs <- paste(rhs, "|", paste(ids, collapse = " + "))
    }
    formula <- as.formula(paste("y ~", rhs))
    control <- if (i == 7L) {
      fit_control(sep_zero_tol = 1e-10, sep_max_iter = 1000L)
    } else {
      fit_control()
    }
    fit <- suppressMessages(fepoisson(formula, dat, control = control))

    expect_equal(
      unname(fit$separation_dropped),
      as.integer(dat$separated),
      info = name
    )
  }

  # The Stata benchmark also checks the R-squared of a regression on its
  # separation certificate. fepoisson does not generally return a certificate.

  # TODO: full mimic ppmhdfe and return the certificate
})
