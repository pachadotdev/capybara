local({
  set.seed(42)
  n <- 100
  d <- data.frame(
    x = rnorm(n), z = rnorm(n), fe = rep(1:10, each = 10),
    cluster = rep(letters[1:10], 10), wt = runif(n, 0.5, 2),
    off = runif(n, -0.2, 0.2)
  )
  d$y <- rpois(n, exp(0.5 + 0.2 * d$x - 0.1 * d$z + d$off))
  d$x[3] <- NA
  d$cluster[3] <- NA
  B <- 39L

  for (type in c("rademacher", "mammen", "normal")) {
    # fepoisson(
    #   y ~ x + z | fe, d, weights = "wt", offset = ~off
    # )
    result <- fepoisson_wild_bootstrap(
      y ~ x + z | fe, d,
      cluster = d$cluster, weights = "wt", offset = ~off,
      B = B, level = 0.8, weights_type = type, seed = 123
    )
    rng_native <- .Random.seed
    fit <- result$fit
    kept <- fit$model_indices
    groups <- match(d$cluster[kept], unique(d$cluster[kept]))
    G <- max(groups)
    set.seed(123)
    w <- switch(type,
      rademacher = sample(c(-1, 1), G * B, replace = TRUE),
      mammen = {
        s5 <- sqrt(5)
        ifelse(runif(G * B) < (s5 + 1) / (2 * s5), -(s5 - 1) / 2, (s5 + 1) / 2)
      },
      normal = rnorm(G * B)
    )
    expect_equal(rng_native, .Random.seed)
    scores <- rowsum(fit$tx * (fit$working_residuals * d$wt[kept]), groups, reorder = FALSE)
    delta <- t(solve(fit$hessian, crossprod(scores, matrix(w, G, B))))
    beta <- result$coefficients
    reference <- sweep(delta, 2, beta, "+")
    expect_equal(unname(result$draws), unname(reference), tolerance = 1e-10)
    expect_equal(unname(result$vcov), unname(cov(reference)), tolerance = 1e-10)
    q <- apply(delta, 2, quantile, probs = c(0.1, 0.9), names = FALSE)
    expect_equal(unname(result$ci), unname(cbind(beta - q[2, ], beta - q[1, ])),
      tolerance = 1e-10
    )
    p <- (colSums(sweep(abs(delta), 2, abs(beta), ">=")) + 1) / (B + 1)
    expect_equal(unname(result$p_value), unname(p))
    expect_equal(beta, coef(fepoisson(y ~ x + z | fe, d, weights = "wt", offset = ~off)))
    expect_equal(coef(result), beta)
    expect_equal(vcov(result), result$vcov)
    expect_equal(confint(result, level = 0.8), result$ci, tolerance = 1e-10)
    expect_equal(confint(result, parm = "x", level = 0.8), result$ci["x", , drop = FALSE],
      tolerance = 1e-10
    )
  }

  output <- capture.output(visible <- withVisible(print(result, digits = 3)))
  expect_false(visible$visible)
  expect_equal(visible$value, result)
  expect_equal(capture.output(print(summary(result), digits = 3)), output)
  expect_true(any(grepl("Formula: y ~ x + z | fe", output, fixed = TRUE)))
  expect_true(any(grepl("Family: Poisson", output, fixed = TRUE)))
  expect_true(any(grepl("39 draws, 10 clusters", output, fixed = TRUE)))
  expect_true(any(grepl("80% basic bootstrap confidence intervals", output, fixed = TRUE)))
  expect_true(any(grepl("Bootstrap SE", output, fixed = TRUE)))
  expect_true(any(grepl("Bootstrap p", output, fixed = TRUE)))
  expect_true(any(grepl("Full 100; Missing 1; Separated 0; Used 99", output, fixed = TRUE)))
  row <- output[grepl("^\\| x +\\|", output)]
  cells <- trimws(strsplit(row, "|", fixed = TRUE)[[1]])
  expect_equal(cells[3:6], unname(formatC(c(
    result$coefficients["x"], result$se["x"],
    result$ci["x", ]
  ), format = "f", digits = 3)))
  expect_true(startsWith(cells[7], formatC(result$p_value["x"], format = "f", digits = 3)))

  # Separation drops rows in addition to those excluded for missing data.
  d$y[d$fe == 1] <- 0
  result <- fepoisson_wild_bootstrap(y ~ x | fe, d,
    weights = ~wt,
    B = B, weights_type = "normal", seed = 321
  )
  fit <- result$fit
  kept <- fit$model_indices
  expect_true(length(kept) < n - 1L)
  set.seed(321)
  w <- matrix(rnorm(length(kept) * B), length(kept), B)
  scores <- fit$tx * (fit$working_residuals * d$wt[kept])
  delta <- t(solve(fit$hessian, crossprod(scores, w)))
  expect_equal(unname(result$draws),
    unname(sweep(delta, 2, result$coefficients, "+")),
    tolerance = 1e-10
  )
  expect_equal(names(result$coefficients), "x")
  output <- capture.output(print(result))
  expect_true(any(grepl("Full 100; Missing 1; Separated 9; Used 90", output, fixed = TRUE)))

  # Include an intercept without fixed effects.
  plain <- fepoisson_wild_bootstrap(y ~ x, d, B = 7, seed = 2)
  expect_equal(names(plain$coefficients), c("(Intercept)", "x"))
  expect_equal(dim(plain$draws), c(7L, 2L))
  output <- capture.output(print(plain, digits = 2))
  expect_false(any(grepl("Fixed effects:", output, fixed = TRUE)))
  expect_true(any(grepl("(Intercept)", output, fixed = TRUE)))

  # With the minimum number of draws, use R's type-7 interpolated quantiles.
  set.seed(9)
  minimal <- fepoisson_wild_bootstrap(y ~ x | fe, d,
    B = 2, level = 0.6,
    weights_type = "normal"
  )
  rng_native <- .Random.seed
  fit <- minimal$fit
  set.seed(9)
  w <- matrix(rnorm(length(fit$model_indices) * 2), ncol = 2)
  scores <- fit$tx * fit$working_residuals
  delta <- t(solve(fit$hessian, crossprod(scores, w)))
  reference <- sweep(delta, 2, minimal$coefficients, "+")
  q <- quantile(delta[, 1], c(0.2, 0.8), names = FALSE)
  expect_equal(rng_native, .Random.seed)
  expect_equal(unname(minimal$draws), unname(reference), tolerance = 1e-10)
  expect_equal(unname(minimal$vcov), unname(cov(reference)), tolerance = 1e-10)
  expect_equal(unname(minimal$ci), matrix(minimal$coefficients - rev(q), 1),
    tolerance = 1e-10
  )
  expect_equal(
    unname(minimal$p_value),
    (sum(abs(delta) >= abs(minimal$coefficients)) + 1) / 3
  )

  expect_error(fepoisson_wild_bootstrap(y ~ x, d, B = 1), "at least 2")
  expect_error(fepoisson_wild_bootstrap(y ~ x, d, B = 2.5), "at least 2")
  expect_error(fepoisson_wild_bootstrap(y ~ x, d, level = NA_real_), "level")
  expect_error(fepoisson_wild_bootstrap(y ~ x, d, cluster = rep(1, n)), "two clusters")
  d$cluster[4] <- NA
  expect_error(fepoisson_wild_bootstrap(y ~ x, d, cluster = d$cluster), "missing")
  d$x2 <- 2 * d$x
  expect_error(fepoisson_wild_bootstrap(y ~ x + x2 | fe, d), "collinear")
})
