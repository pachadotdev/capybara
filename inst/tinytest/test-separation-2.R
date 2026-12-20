# srr_stats (tests)
# {G5.4} Tests for separation detection in GLMs
# {G5.4a} Tests edge cases and typical separation scenarios
# {RE4.6} Validates separation detection algorithm

source(system.file("tinytest", "helper.R", package = "capybara"))

local({
  dat <- data.frame(
    y = c(1, 2, 3, 0, 0, 1),
    x = c(0, 0, 0, 1, 2, NA),
    row.names = letters[1:6]
  )
  fit <- suppressMessages(fepoisson(y ~ x, dat))
  z <- fit$separation_support
  expect_equal(names(z), rownames(dat))
  expect_true(is.null(fit[["separation_certificate"]]))
  expect_equal(unname(fit$separation_dropped), c(0L, 0L, 0L, 1L, 1L, 0L))
  expect_true(is.na(z[6]))
  expect_true(z[5] > z[4] && z[4] > 0)
  expect_true(all(z[1:3] == 0))
  expect_equal(unname(z[5] / z[4]), 2, tolerance = 1e-6)

  dat <- correia2019$bench2
  dat$benchmark_constant <- 1
  fit <- suppressMessages(fepoisson(y ~ benchmark_constant | id1 + id2, dat))
  expect_equal(unname(fit$separation_dropped), as.integer(dat$separated))
  expect_equal(as.integer(fit$separation_support > 0), as.integer(dat$separated))

  dat <- correia2019$bench9
  fit <- suppressMessages(fepoisson(y ~ x1 + x2 + x3, dat))
  expect_true(all(fit$separation_dropped == 0L))
  expect_true(is.null(fit$separation_support))
})

local({
  if (Sys.getenv("CAPYBARA_FULL_TESTING") != "yes") {
    return(NULL)
  }

  # Also disable simplex and mu to approximate Stata's ReLU-only tagsep mode.
  # The package's fixed-effect group prefilter remains enabled.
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
    relu_control <- control
    relu_control$sep_use_simplex <- FALSE
    relu_control$sep_use_mu <- FALSE
    for (method in c("combined", "relu")) {
      current_control <- if (method == "relu") relu_control else control
      info <- paste(name, method)
      fit <- suppressMessages(fepoisson(formula, dat, control = current_control))

      expect_equal(
        unname(fit$separation_dropped),
        as.integer(dat$separated),
        info = info
      )

      if (any(dat$separated)) {
        expect_true(!is.null(fit$separation_support), info = info)
        if (is.null(fit$separation_support)) {
          next
        }
        dat$separation_certificate <- unname(fit$separation_support)
        expect_equal(
          as.integer(dat$separation_certificate > 0),
          as.integer(dat$separated),
          info = info
        )
        certificate_terms <- c(
          xs,
          if (length(ids) > 0L) paste0("factor(", ids, ")") else character()
        )
        certificate_formula <- as.formula(paste(
          "separation_certificate ~",
          paste(certificate_terms, collapse = " + ")
        ))
        certificate_fit <- stats::lm(certificate_formula, data = dat)

        expect_equal(
          suppressWarnings(summary(certificate_fit)$r.squared),
          1,
          tolerance = 1e-3,
          info = info
        )
      }
    }
  }
})
