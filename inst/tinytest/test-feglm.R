# srr_stats (tests)
# {G5.2} Confirms that prediction errors increase outside the inter-quartile range, ensuring model generalization testing.
# {RE2.1} Ensures that models throw meaningful error messages when input parameters or data are invalid.
# {RE3.2} Compares model outputs (coefficients and fixed effects) against established benchmarks like base R's `glm`.
# {RE3.3} Confirms consistency of fixed effects and structural parameters between `feglm` and equivalent base models.
# {RE4.3} Tests robustness of predicted values using inter-quartile and outlier data subsets.
# {RE4.15} This is not a time-series package, so I show that the error increases when we predict outside the inter-quartile range.
# {RE5.1} Validates appropriate error handling for omitted arguments, such as missing formula or data.
# {RE5.2} Confirms that incorrect control settings result in appropriate error messages.
# {RE5.3} Verifies that the function stops execution when given unsupported model families or inappropriate responses.
# {RE5.4} Ensures that the model gracefully handles invalid starting values for beta, eta, or theta.
# {RE5.5} Ensures accuracy of prediction methods with unseen data subsets, maintaining expected patterns of error.
# {RE6.0} Implements robust testing for invalid combinations of fixed effects or missing parameters in APEs and GLMs.
# {RE7.1} Validates consistency in output types and structures across all supported families and link functions.
# {RE7.2} Confirms that confidence intervals and standard errors are computed correctly for coefficients.

source(system.file("tinytest", "helper.R", package = "capybara"))

local({
  # feglm works without fixed effects ----

  rose2004_subset <- rose2004[rose2004$year == 1999, ]
  rose2004_subset <- rose2004_subset[rose2004_subset$ltrade > quantile(rose2004_subset$ltrade, 0.75), ]

  m1 <- feglm(ltrade ~ ldist, data = rose2004_subset)
  m2 <- glm(ltrade ~ ldist, data = rose2004_subset)

  expect_equal(coef(m1), coef(m2), tolerance = 1e-6)

  # out of sample predictions have larger margins of error ----

  rose2004_subset2 <- rose2004_subset[
    rose2004_subset$ltrade >= quantile(rose2004_subset$ltrade, 0.25) &
      rose2004_subset$ltrade <= quantile(rose2004_subset$ltrade, 0.75),
  ]

  mod <- fepoisson(ltrade ~ ldist | ctry1, rose2004_subset2)

  p1 <- predict(mod, newdata = rose2004_subset, type = "response")
  p2 <- predict(mod, newdata = rose2004_subset2, type = "response")

  mape1 <- mape(rose2004_subset$ltrade, p1)
  mape2 <- mape(rose2004_subset2$ltrade, p2)

  expect_true(mape1 > mape2)

  # proportional regressors return NA coefficients ----

  set.seed(200100)
  d <- data.frame(
    y = rnorm(100),
    x1 = rnorm(100),
    f = factor(sample(1:2, 100, replace = TRUE)) # Fixed: was 1000, now 100
  )
  d$x2 <- 2 * d$x1

  fit1 <- glm(y ~ x1 + x2 + as.factor(f), data = d, family = gaussian())
  fit2 <- feglm(y ~ x1 + x2 | f, data = d, family = gaussian())

  expect_equal(coef(fit2), coef(fit1)[2:3], tolerance = 1e-2)
  expect_equal(predict(fit2), predict(fit1), tolerance = 1e-2)

  # feglm with weights works ----

  rose2004_subset <- rose2004[rose2004$year == 1999, ]
  rose2004_subset$trade_pair <- ave(rose2004_subset$ltrade, rose2004_subset$pair,
    FUN = function(x) sum(x, na.rm = TRUE)
  )

  m1 <- feglm(ltrade ~ ldist | ctry1, weights = ~trade_pair, data = rose2004_subset)
  m2 <- feglm(ltrade ~ ldist | ctry1, weights = rose2004_subset$trade_pair, data = rose2004_subset)

  w <- rose2004_subset$trade_pair
  m3 <- feglm(ltrade ~ ldist | ctry1, weights = w, data = rose2004_subset)

  expect_equal(coef(m2), coef(m1))
  expect_equal(coef(m3), coef(m1))

  w <- NULL
  m4 <- feglm(ltrade ~ ldist | ctry1, weights = w, data = rose2004_subset)

  expect_true(coef(m1) != coef(m4))

  # Additional GLM families use their canonical links in the shared C++ fitter
  set.seed(814)
  n <- 400
  d <- data.frame(
    x = rnorm(n),
    g = rep(seq_len(4), length.out = n),
    cl = rep(seq_len(n / 20), each = 20),
    w = runif(n, 0.5, 2),
    off = runif(n, -0.05, 0.05)
  )
  control <- fit_control(dev_tol = 1e-10, center_tol = 1e-10, keep_data = TRUE)
  for (fam in c("binomial", "probit", "Gamma", "inverse.gaussian")) {
    positive <- fam %in% c("Gamma", "inverse.gaussian")
    eta <- if (positive) 0.5 else 0.1
    eta <- eta + 0.05 * d$x + 0.03 * d$g + d$off
    d$y <- switch(fam,
      binomial = rbinom(n, 1, plogis(eta)),
      probit = rbinom(n, 1, pnorm(eta)),
      Gamma = rgamma(n, shape = 5, scale = 1 / eta / 5),
      inverse.gaussian = rgamma(n, shape = 8, scale = 1 / sqrt(eta) / 8)
    )
    d <- d[c("y", "x", "g", "cl", "w", "off")]
    family_obj <- switch(fam,
      binomial = binomial(),
      probit = binomial(link = "probit"),
      Gamma = Gamma(),
      inverse.gaussian = inverse.gaussian()
    )
    fit <- feglm(y ~ x | g | cl, d, family = family_obj, weights = d$w,
                 offset = d$off, control = control)
    ref <- suppressWarnings(glm(y ~ x + factor(g), d, family = family_obj,
                                weights = d$w, offset = d$off,
                                control = glm.control(epsilon = 1e-10)))
    expect_true(fit$conv)
    expect_true(all(is.finite(vcov(fit))))
    expect_equal(unname(coef(fit)["x"]), unname(coef(ref)["x"]), tolerance = 1e-5)
    expect_equal(unname(fit$fitted_values), unname(fitted(ref)), tolerance = 1e-5)
    expect_equal(fit$deviance, ref$deviance, tolerance = 1e-5)
    refit_eta <- capybara:::feglm_offset_(fit, d$off + coef(fit)["x"] * d$x)
    expect_equal(unname(refit_eta), unname(fit$eta), tolerance = 1e-5)
  }

  for (fam in c("gaussian", "poisson")) {
    d$y <- if (fam == "gaussian") {
      rnorm(n, 1 + 0.1 * d$x + 0.1 * d$g + d$off)
    } else {
      rpois(n, exp(0.1 * d$x + 0.1 * d$g + d$off))
    }
    fit <- feglm(y ~ x | g, d, family = fam, weights = d$w,
                 offset = d$off, control = control)
    refit_eta <- capybara:::feglm_offset_(fit, d$off + coef(fit)["x"] * d$x)
    expect_equal(unname(refit_eta), unname(fit$eta), tolerance = 1e-5)
  }

  d$y <- rnbinom(n, mu = exp(0.3 + 0.2 * d$x + 0.1 * d$g + d$off),
                 size = 0.8)
  nb_fit <- fenegbin(y ~ x | g, d, weights = d$w, offset = d$off,
                     control = control)
  nb_offset <- d$off + 0.2 * d$x
  for (theta in c(nb_fit$theta, 0.3, 5)) {
    nb_fit$theta <- theta
    refit_eta <- capybara:::feglm_offset_(nb_fit, nb_offset)
    ref <- glm(y ~ factor(g), d, family = MASS::negative.binomial(theta),
               weights = w, offset = nb_offset,
               control = glm.control(epsilon = 1e-11))
    expect_equal(unname(refit_eta), unname(ref$linear.predictors), tolerance = 1e-5)
  }
  for (theta in c(0, -1, Inf)) {
    nb_fit$theta <- theta
    expect_error(capybara:::feglm_offset_(nb_fit, nb_offset),
                 "theta must be finite and positive")
  }
  nb_fit$family$link <- "identity"
  expect_error(capybara:::feglm_offset_(nb_fit, nb_offset),
               "requires a log link")

  d_sep <- data.frame(
    y = c(rep(0, 30), rep(1, 30), rep(c(0, 1), 30)),
    x = rnorm(120),
    g = rep(seq_len(4), each = 30)
  )
  for (fam in c("binomial", "probit")) {
    fit <- feglm(y ~ x | g, d_sep, family = fam)
    expect_true(fit$conv)
    expect_equal(unname(fit$nobs["nobs_separated"]), 60)
    expect_true(all(is.na(fit$fitted_values[seq_len(60)])))
  }
})
