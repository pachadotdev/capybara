args <- commandArgs(trailingOnly = TRUE)
library(capybara)

d <- read.csv(args[1], row.names = 1, check.names = FALSE)
asym_data <- subset(d, year == 1999)
d <- subset(d, year %in% c(1994, 1999))
d <- d[d$ltrade > quantile(d$ltrade, 0.75), ]
d$trade <- exp(d$ltrade)
d$ldist2 <- 2 * d$ldist
d$ldist_missing <- d$ldist
d$ldist_missing[c(2, 20)] <- NA_real_
d$weight <- 1 + (seq_len(nrow(d)) %% 5) / 10
d$off <- (seq_len(nrow(d)) %% 7) / 100

cases <- list(
  linear = list("felm", "ltrade ~ ldist + border"),
  linear_fe1 = list("felm", "ltrade ~ ldist | ctry1"),
  linear_fe2 = list("felm", "ltrade ~ ldist + border | ctry1 + ctry2"),
  linear_fe3 = list("felm", "ltrade ~ ldist + border | ctry1 + ctry2 + year"),
  linear_cluster = list("felm", "ltrade ~ ldist | ctry1 | year"),
  linear_iid_cluster = list("felm", "ltrade ~ ldist | ctry1"),
  linear_hetero = list("felm", "ltrade ~ ldist | ctry1"),
  linear_m = list("felm", "ltrade ~ ldist | ctry1 | year"),
  linear_dyadic = list("felm", "ltrade ~ ldist | year | ctry1 + ctry2"),
  linear_weight = list("felm", "ltrade ~ ldist | ctry1", "weight"),
  linear_collinear = list("felm", "ltrade ~ ldist + ldist2 | ctry1"),
  linear_missing = list("felm", "ltrade ~ ldist_missing | ctry1"),
  gaussian = list("feglm", "ltrade ~ ldist | ctry1 + ctry2"),
  gaussian_weight = list("feglm", "ltrade ~ ldist | ctry1", "weight"),
  gaussian_collinear = list("feglm", "ltrade ~ ldist + ldist2 | ctry1"),
  poisson = list("fepoisson", "trade ~ ldist | ctry1 + ctry2 + year"),
  negative_binomial = list("fenegbin", "trade ~ ldist | ctry1 + year"),
  poisson_subset = list("fepoisson", "trade ~ ldist | ctry1"),
  poisson_weight_offset = list("fepoisson", "trade ~ ldist | ctry1",
                               "weight", TRUE),
  poisson_cluster = list("fepoisson", "trade ~ ldist | ctry1 | year"),
  poisson_hetero = list("fepoisson", "trade ~ ldist | ctry1"),
  poisson_dyadic = list("fepoisson", "trade ~ ldist | year | ctry1 + ctry2"),
  asymmetric_lower = list("fepoisson_asymmetric", "ltrade ~ ldist | ctry1"),
  asymmetric_baseline = list("fepoisson", "ltrade ~ ldist | ctry1")
)

result <- list()
asym_fits <- list()
add <- function(case, field, value) {
  if (!length(value)) stop(sprintf("No values for %s/%s", case, field))
  result[[length(result) + 1L]] <<- data.frame(
    case = case, field = field, i = seq_along(value),
    value = as.numeric(value))
}
for (case in names(cases)) {
  spec <- cases[[case]]
  training <- d
  if (case == "poisson_subset") {
    limits <- quantile(d$ltrade, c(0.25, 0.75))
    training <- d[d$ltrade >= limits[1] & d$ltrade <= limits[2], ]
  }
  if (startsWith(case, "asymmetric_")) training <- asym_data
  call_args <- list(formula = as.formula(spec[[2]]), data = training)
  if (length(spec) >= 3) call_args$weights <- spec[[3]]
  if (length(spec) >= 4) call_args$offset <- ~off
  if (grepl("_hetero$", case)) call_args$vcov <- "hetero"
  if (grepl("_iid_cluster$", case)) call_args$vcov <- "iid"
  if (grepl("_m$", case)) call_args$vcov <- "m-estimator"
  if (grepl("_dyadic$", case)) call_args$vcov <- "dyadic"
  if (spec[[1]] == "fepoisson_asymmetric") {
    call_args$control <- fit_control(expectile = 0.25, return_fe = TRUE)
  }
  fit <- do.call(get(spec[[1]]), call_args)
  if (startsWith(case, "asymmetric_")) asym_fits[[case]] <- fit
  if (startsWith(case, "asymmetric_")) {
    add(case, "coefficients", coef(fit))
    next
  }
  add(case, "coef_table", fit$coef_table)
  v <- matrix(NA_real_, nrow(fit$coef_table), nrow(fit$coef_table))
  keep <- which(!is.na(fit$coef_table[, 1]))
  if (length(keep)) {
    covariance <- fit$vcov
    if (nrow(covariance) == nrow(v)) covariance <- covariance[keep, keep, drop = FALSE]
    v[keep, keep] <- covariance
  }
  add(case, "vcov", v)
  ci <- if (spec[[1]] == "fenegbin") {
    critical <- qnorm(0.975)
    cbind(fit$coef_table[, "Estimate"] -
            critical * fit$coef_table[, "Std. Error"],
          fit$coef_table[, "Estimate"] +
            critical * fit$coef_table[, "Std. Error"])
  } else {
    confint(fit)
  }
  add(case, "confint", ci)
  add(case, "fitted", fit$fitted_values)
  add(case, "predict", predict(fit, newdata = d[1:12, ]))
  if (spec[[1]] != "felm") {
    add(case, "eta", fit$eta)
    add(case, "predict_link", predict(fit, newdata = d[1:12, ], type = "link"))
    add(case, "deviance", fit$deviance)
    add(case, "null_deviance", fit$null_deviance)
    add(case, "iterations", fit$iter)
    if (spec[[1]] == "fenegbin") {
      add(case, "theta", fit$theta)
      add(case, "outer_iterations", fit$iter.outer)
      add(case, "outer_converged", fit$conv_outer)
    }
  } else {
    add(case, "r_squared", fit$r_squared)
    add(case, "adj_r_squared", fit$adj_r_squared)
    add(case, "df_residual", fit$df_residual)
  }
  if (!is.null(fit$fixed_effects)) {
    for (name in names(fit$fixed_effects)) {
      fe <- fit$fixed_effects[[name]]
      add(case, paste0("fe_", name), fe[order(names(fe))])
    }
  }
  if (case == "linear_fe1") {
    ref <- lm(ltrade ~ ldist + as.factor(ctry1), d)
    stopifnot(isTRUE(all.equal(unname(coef(fit)[1]), unname(coef(ref)[2]),
                               tolerance = 1e-2)))
  }
  if (case == "poisson") {
    ref <- glm(trade ~ ldist + as.factor(ctry1) + as.factor(ctry2) +
                 as.factor(year), d, family = quasipoisson())
    stopifnot(isTRUE(all.equal(unname(coef(fit)[1]), unname(coef(ref)[2]),
                               tolerance = 5e-2)))
  }
}
stopifnot(
  isTRUE(asym_fits$asymmetric_lower$conv_outer),
  coef(asym_fits$asymmetric_lower)[1] < coef(asym_fits$asymmetric_baseline)[1]
)
bootstrap_data <- d[d$year == 1999, ]
wild_weights <- list()
for (type in c("rademacher", "mammen", "normal")) {
  case <- paste0("wild_bootstrap_", type)
  B <- 39L
  bootstrap <- fepoisson_wild_bootstrap(
    ltrade ~ ldist | ctry1, bootstrap_data, cluster = bootstrap_data$ctry1,
    weights = "weight", offset = ~off, B = B, weights_type = type, seed = 123
  )
  fit <- bootstrap$fit
  kept <- fit$model_indices
  groups <- match(bootstrap_data$ctry1[kept], unique(bootstrap_data$ctry1[kept]))
  scores <- rowsum(fit$tx * (fit$working_residuals * bootstrap_data$weight[kept]),
                   groups, reorder = FALSE)

  set.seed(123)
  G <- bootstrap$n_clusters
  w <- switch(type,
    rademacher = sample(c(-1, 1), G * B, replace = TRUE),
    mammen = {
      s5 <- sqrt(5)
      ifelse(runif(G * B) < (s5 + 1) / (2 * s5), -(s5 - 1) / 2, (s5 + 1) / 2)
    },
    normal = rnorm(G * B)
  )
  weights_matrix <- matrix(w, nrow = B, ncol = G, byrow = TRUE)
  delta <- t(solve(fit$hessian, crossprod(scores, t(weights_matrix))))
  stopifnot(isTRUE(all.equal(unname(bootstrap$draws),
                             unname(sweep(delta, 2, bootstrap$coefficients, "+")),
                             tolerance = 1e-10)))
  wild_weights[[type]] <- data.frame(
    type = type, draw = rep(seq_len(B), each = G),
    group = rep(seq_len(G), times = B), value = w
  )
  add(case, "coefficients", bootstrap$coefficients)
  add(case, "hessian", fit$hessian)
  add(case, "score_crossprod", crossprod(scores))
  add(case, "n_clusters", bootstrap$n_clusters)
  for (field in c("draws", "vcov", "se", "p_value", "ci")) {
    add(case, field, bootstrap[[field]])
  }
}
if (length(args) >= 3) {
  write.csv(do.call(rbind, wild_weights), args[3], row.names = FALSE)
}
write.csv(do.call(rbind, result), args[2], row.names = FALSE, na = "")
