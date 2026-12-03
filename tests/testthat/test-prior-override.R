# User-supplied prior components take precedence over the empirical-Bayes
# pre-fit, as ?jm_fit documents. Before 0.4.0 the pre-fit overwrote
# control$beta_prior_mean, beta_prior_sd, sigma_e_prior_mean and
# sigma_b_prior_mean without a word.

test_that("a user-supplied beta prior is not overwritten by the empirical-Bayes pre-fit", {
  skip_if_no_backend()

  sim <- simulate_joint_data_re2(n = 100, seed = 41)   # beta = (2, 0.5)
  fit <- jm_fit(
    long_formula = y ~ time,
    surv_formula = survival::Surv(time, event) ~ 1,
    data_long = sim$data_long, data_surv = sim$data_surv,
    id_var = "id", time_var = "time",
    method = "spline-PH-mcmc", random_effects = "intercept_slope",
    control = list(num_warmup = 100, num_samples = 100, num_chains = 1,
                   progress_bar = FALSE, scale_time = FALSE,
                   beta_prior_mean = c(2.4, 0.3), beta_prior_sd = c(1e-3, 1e-3)))
  # A prior this tight dominates: the estimates sit at its mean, well away
  # from the lme() pre-fit's (about 2.0 and 0.5) that used to replace it.
  expect_lt(abs(fit$estimates[["beta_0"]] - 2.4), 0.05)
  expect_lt(abs(fit$estimates[["beta_1"]] - 0.3), 0.05)
})

# Since 0.6.0 a user-supplied beta prior is read on the ORIGINAL scale of
# the coefficients, whatever the internal rescaling of time (the cookbook,
# recipe 04, found that a slope prior of 0.3 had meant 0.3 / max(time)).
test_that("a user beta prior is on the original scale under the default time scaling", {
  skip_if_no_backend()
  sim <- simulate_joint_data_re2(n = 100, seed = 42)
  ids <- unique(sim$data_long$id)
  x <- stats::setNames(stats::rnorm(length(ids), 50, 10), ids)
  sim$data_long$x <- x[as.character(sim$data_long$id)]
  fit <- jm_fit(
    long_formula = y ~ time + x, surv_formula = survival::Surv(time, event) ~ 1,
    data_long = sim$data_long, data_surv = sim$data_surv, id_var = "id", time_var = "time",
    method = "spline-PH-mcmc", random_effects = "intercept_slope", random_formula = ~ time,
    control = list(num_warmup = 100, num_samples = 100, num_chains = 1, progress_bar = FALSE,
                   beta_prior_mean = c(2.4, 0.3, 0.01), beta_prior_sd = c(1e-3, 1e-3, 1e-4)))
  expect_match(fit$scale_time_status, "^applied")          # time was rescaled internally
  expect_lt(abs(fit$estimates[["beta_0"]] - 2.4), 0.05)
  expect_lt(abs(fit$estimates[["beta_1"]] - 0.3), 0.05)
  expect_lt(abs(fit$estimates[["beta_2"]] - 0.01), 0.005)
  expect_error(jm_fit(
    long_formula = y ~ time + x, surv_formula = survival::Surv(time, event) ~ 1,
    data_long = sim$data_long, data_surv = sim$data_surv, id_var = "id", time_var = "time",
    method = "spline-PH-mcmc", random_effects = "intercept_slope", random_formula = ~ time,
    control = list(num_warmup = 5, num_samples = 5, num_chains = 1, progress_bar = FALSE,
                   standardize_covariates = TRUE,
                   beta_prior_mean = c(2.4, 0.3, 0.01), beta_prior_sd = c(1e-3, 1e-3, 1e-4))),
    "cannot be carried over")
  expect_error(jm_fit(
    long_formula = y ~ time, surv_formula = survival::Surv(time, event) ~ 1,
    data_long = sim$data_long, data_surv = sim$data_surv, id_var = "id", time_var = "time",
    method = "spline-PH-mcmc", random_effects = "intercept_slope",
    control = list(num_warmup = 5, num_samples = 5, num_chains = 1, progress_bar = FALSE,
                   beta_prior_mean = c(2.4, 0.3, 0.01))), "has length 3")
})

test_that("several markers: a user beta prior is on the original scale too", {
  skip_if_no_backend()
  sim <- simulate_joint_data_2m(n = 120, seed = 43)
  fit <- jm_bayes(list(y1 = y ~ time + age, y2 = y ~ time), survival::Surv(time, event) ~ 1,
                  sim$data_long, sim$data_surv, id_var = "id", time_var = "time",
                  marker_var = "marker", random_formula = ~ time, baseline = "weibull",
                  control = list(num_warmup = 100, num_samples = 100, num_chains = 1,
                                 progress_bar = FALSE,
                                 beta_prior_mean = c(2.5, 0.1, 0.6, -1.5, 0.5),
                                 beta_prior_sd = rep(1e-3, 5)))
  est <- unlist(fit$estimates[c("beta_y1_0", "beta_y1_1", "beta_y1_2", "beta_y2_0", "beta_y2_1")])
  expect_lt(max(abs(est - c(2.5, 0.1, 0.6, -1.5, 0.5))), 0.05)
})
