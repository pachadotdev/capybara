# srr_stats (tests)
# {RE2.1} Ensures that models throw meaningful error messages when input parameters or data are invalid.
# {RE3.1} Validates consistency between `felm` and base R `lm` in terms of coefficients, R-squared, and fitted values.
# {RE3.2} Compares model outputs against established benchmarks such as base R's `lm`.
# {RE5.1} Validates appropriate error handling for omitted arguments or missing data.
# {RE6.0} Implements robust testing for invalid or collinear regressors.
# {RE7.1} Validates that proportional regressors or collinear terms are detected and produce errors.
# {RE7.1a} Checks that response noise minimally affects fitting time.
# {RE7.2} Confirms that model computations remain consistent when small noise is added to data.

source(system.file("tinytest", "helper.R", package = "capybara"))

local({
  if (Sys.getenv("CAPYBARA_FULL_TESTING") != "yes") {
    return(NULL)
  }

  # felm 1-FE ----

  rose2004_subset <- rose2004[rose2004$year == 1999, ]
  rose2004_subset <- rose2004_subset[rose2004_subset$ltrade > quantile(rose2004_subset$ltrade, 0.75), ]

  m1 <- felm(formula = ltrade ~ ldist | ctry1, data = rose2004_subset)
  m2 <- lm(ltrade ~ ldist + as.factor(ctry1), rose2004_subset)

  expect_equal(coef(m1), coef(m2)[2], tolerance = 1e-2)

  n <- nrow(rose2004_subset)
  expect_equal(length(fitted(m1)), n)
  expect_equal(length(predict(m1)), n)
  expect_equal(length(coef(m1)), 1)
  expect_equal(length(coef(summary(m1))), 4)

  m1 <- felm(ltrade ~ ldist + border | ctry1, rose2004_subset)
  m2 <- lm(ltrade ~ ldist + border + as.factor(ctry1), rose2004_subset)

  expect_equal(coef(m1), coef(m2)[c(2, 3)], tolerance = 1e-2)

  # felm 2-FE ----

  m1 <- felm(ltrade ~ ldist + border | ctry1 + ctry2, rose2004_subset)

  m2 <- lm(ltrade ~ ldist + border + as.factor(ctry1) + as.factor(ctry2), rose2004_subset)

  expect_equal(coef(m1), coef(m2)[c(2, 3)], tolerance = 1e-2)

  s1 <- summary(m1)
  s2 <- summary(m2)

  expect_equal(s1$r_squared, s2$r.squared, tolerance = 1e-2)
  expect_equal(s1$adj_r_squared, s2$adj.r.squared, tolerance = 1e-2)

  rose2004_subset2 <- rose2004_subset
  rose2004_subset2$ldist[2] <- NA

  m1 <- felm(ltrade ~ ldist + border | ctry1 + ctry2, rose2004_subset2)
  m2 <- lm(ltrade ~ ldist + border + as.factor(ctry1) + as.factor(ctry2), rose2004_subset2)

  expect_equal(coef(m1), coef(m2)[c(2, 3)], tolerance = 1e-2)

  s1 <- summary(m1)
  s2 <- summary(m2)

  expect_equal(s1$r_squared, s2$r.squared, tolerance = 1e-2)
  expect_equal(s1$adj_r_squared, s2$adj.r.squared, tolerance = 1e-2)

  m1 <- felm(ltrade ~ ldist + border | ctry1 + ctry2 | year, rose2004_subset)

  expect_equal(coef(m1), coef(m2)[c(2, 3)], tolerance = 1e-2)

  # felm 3-FE ----

  rose2004_subset <- rose2004[rose2004$year %in% c(1994, 1999), ]
  rose2004_subset <- rose2004_subset[rose2004_subset$ltrade > quantile(rose2004_subset$ltrade, 0.75), ]

  m1 <- felm(ltrade ~ ldist + border | ctry1 + ctry2 + year, rose2004_subset)
  m2 <- lm(
    ltrade ~ ldist + border + as.factor(ctry1) + as.factor(ctry2) + as.factor(year),
    rose2004_subset
  )

  expect_equal(coef(m1), coef(m2)[c(2, 3)], tolerance = 1e-2)

  s1 <- summary(m1)
  s2 <- summary(m2)
  expect_equal(s1$r_squared, s2$r.squared, tolerance = 1e-2)
  expect_equal(s1$adj_r_squared, s2$adj.r.squared, tolerance = 1e-2)

  # felm is correct without fixed effects ----

  m1 <- felm(ltrade ~ ldist, rose2004_subset)
  m2 <- lm(ltrade ~ ldist, rose2004_subset)

  s2 <- summary(m2)

  expect_equal(coef(m1), coef(m2), tolerance = 1e-2)

  expect_equal(m1$r_squared, s2$r.squared, tolerance = 1e-2)
  expect_equal(m1$adj_r_squared, s2$adj.r.squared, tolerance = 1e-2)

  # felm results are unchanged by machine-precision noise ----

  rose2004_subset2 <- rose2004_subset[, c("ltrade", "ldist", "ctry1")]
  set.seed(200100)
  rose2004_subset2$ltrade <- rose2004_subset2$ltrade + rbinom(nrow(rose2004_subset2), 1, 0.5) * .Machine$double.eps
  m1 <- felm(ltrade ~ ldist | ctry1, rose2004_subset, control = fit_control(return_fe = TRUE))
  m2 <- felm(ltrade ~ ldist | ctry1, rose2004_subset2, control = fit_control(return_fe = TRUE))
  expect_equal(coef(m1), coef(m2))
  expect_equal(m1$fixed_effects, m2$fixed_effects)

  # proportional regressors return NA coefficients ----

  set.seed(200100)
  d <- data.frame(
    y = rnorm(100),
    x1 = rnorm(100),
    f = factor(sample(1:2, 100, replace = TRUE))
  )

  d$x2 <- 2 * d$x1
  fit1 <- lm(y ~ x1 + x2 + as.factor(f), data = d)
  fit2 <- felm(y ~ x1 + x2 | f, data = d)

  expect_equal(coef(fit2), coef(fit1)[2:3], tolerance = 1e-2)
  expect_equal(predict(fit2), predict(fit1), tolerance = 1e-2)

  # felm correctly predicts values outside the inter-quartile range ----

  d1 <- rose2004_subset[
    rose2004_subset$ltrade >= quantile(rose2004_subset$ltrade, 0.25) &
      rose2004_subset$ltrade <= quantile(rose2004_subset$ltrade, 0.75),
  ]
  d2 <- rose2004_subset[
    rose2004_subset$ltrade < quantile(rose2004_subset$ltrade, 0.25) |
      rose2004_subset$ltrade > quantile(rose2004_subset$ltrade, 0.75),
  ]

  m1_lm <- felm(ltrade ~ ldist + border | ctry1, rose2004_subset)
  m2_lm <- lm(ltrade ~ ldist + border + as.factor(ctry1), rose2004_subset)

  pred1_lm <- predict(m1_lm, newdata = d1)
  pred2_lm <- predict(m1_lm, newdata = d2)

  mape1_lm <- mape(d1$ltrade, pred1_lm)
  mape2_lm <- mape(d2$ltrade, pred2_lm)

  expect_true(mape1_lm < mape2_lm)

  # Compare with base R linear model
  pred1_base_lm <- predict(m2_lm, newdata = d1)
  pred2_base_lm <- predict(m2_lm, newdata = d2)

  expect_equal(pred1_lm, pred1_base_lm, tolerance = 1e-2)
  expect_equal(pred2_lm, pred2_base_lm, tolerance = 1e-2)

  # felm with weights works ----

  rose2004_subset$trade_pair <- ave(rose2004_subset$ltrade, rose2004_subset$pair,
    FUN = function(x) sum(x, na.rm = TRUE)
  )

  m1 <- felm(ltrade ~ ldist | ctry1, weights = ~trade_pair, data = rose2004_subset)
  m2 <- felm(ltrade ~ ldist | ctry1, weights = rose2004_subset$trade_pair, data = rose2004_subset)

  w <- rose2004_subset$trade_pair
  m3 <- felm(ltrade ~ ldist | ctry1, weights = w, data = rose2004_subset)

  expect_equal(coef(m2), coef(m1))
  expect_equal(coef(m3), coef(m1))

  w <- NULL
  m4 <- felm(ltrade ~ ldist | ctry1, weights = w, data = rose2004_subset)

  expect_true(coef(m1) != coef(m4))

  # rejected JSS manuscript: change z statistic to t with finite correction ----
  s1 <- summary(felm(ltrade ~ ldist + border | ctry1 + ctry2 + year, rose2004_subset))
  s2 <- summary(lm(
    ltrade ~ ldist + border + as.factor(ctry1) + as.factor(ctry2) + as.factor(year),
    rose2004_subset
  ))

  expect_equal(s1$coef_table[, "t value"], coef(s2)[c("ldist", "border"), "t value"])
})

local({
  if (Sys.getenv("CAPYBARA_FULL_TESTING") != "yes") {
    return(NULL)
  }

  # felm fitting time is minimally affected by response noise ----

  original <- rose2004[rose2004$year %in% c(1994, 1999), c("ltrade", "ldist", "ctry1")]
  original <- original[original$ltrade > quantile(original$ltrade, 0.75), ]
  set.seed(200100)
  noisy <- original
  noisy$ltrade <- noisy$ltrade + rnorm(nrow(noisy), sd = 0.01 * sd(original$ltrade))

  # Warm up both fits before measuring steady-state runtimes.
  for (i in seq_len(3L)) {
    felm(ltrade ~ ldist | ctry1, original)
    felm(ltrade ~ ldist | ctry1, noisy)
  }

  time_fits <- function(data, batch_size) {
    # Process CPU time reduces interference from scheduling on shared runners.
    sum(system.time(
      for (i in seq_len(batch_size)) {
        felm(ltrade ~ ldist | ctry1, data)
      }
    )[c("user.self", "sys.self")])
  }

  # Batches lasting at least 0.1 seconds reduce timer-resolution effects.
  batch_size <- 1L
  while (time_fits(original, batch_size) < 0.1) {
    batch_size <- batch_size * 2L
  }

  set.seed(200100)
  original_first <- sample(rep(c(TRUE, FALSE), each = 15L))
  original_times <- noisy_times <- numeric(length(original_first))
  for (i in seq_along(original_first)) {
    if (original_first[i]) {
      original_times[i] <- time_fits(original, batch_size)
      noisy_times[i] <- time_fits(noisy, batch_size)
    } else {
      noisy_times[i] <- time_fits(noisy, batch_size)
      original_times[i] <- time_fits(original, batch_size)
    }
  }

  log_ratios <- log(noisy_times / original_times)
  bootstrap_ratios <- replicate(2000L, median(sample(log_ratios, replace = TRUE)))
  ratio_ci <- exp(quantile(bootstrap_ratios, c(0.025, 0.975)))
  # Practical equivalence: the entire 95% interval must be within +/-20%.
  expect_true(
    all(is.finite(ratio_ci)) && ratio_ci[1L] >= 0.8 && ratio_ci[2L] <= 1.2,
    info = paste("95% CI for paired noisy/original CPU-time ratio:", paste(signif(ratio_ci, 3), collapse = ", "))
  )
})
