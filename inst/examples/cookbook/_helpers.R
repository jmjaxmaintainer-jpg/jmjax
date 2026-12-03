# ==============================================================================
# Shared helpers for the jmjax cookbook (inst/examples/cookbook): small data
# simulators with known truth, and a few printing helpers. Every recipe
# sources this file first; nothing here fits a model.
# ==============================================================================

if (!jmjax::jmjax_available()) {
  stop("the jmjax Python backend is not available; run jmjax::jmjax_setup() once.",
       call. = FALSE)
}

section <- function(...) cat("\n==== ", sprintf(...), " ====\n", sep = "")
look_at <- function(...) cat("  -> look at: ", sprintf(...), "\n", sep = "")
need_pkg <- function(pkg) {
  if (!requireNamespace(pkg, quietly = TRUE))
    stop("SKIP: this recipe needs the package '", pkg, "'.", call. = FALSE)
}

# Estimates next to the truth, for the parameters the fit and the truth share.
compare <- function(fit, truth) {
  nm <- intersect(names(truth), names(fit$estimates))
  est <- unlist(fit$estimates[nm]); se <- unlist(fit$se[nm])
  print(data.frame(truth = unname(truth[nm]), estimate = unname(est), se = unname(se),
                   z = unname((est - truth[nm]) / se), row.names = nm), digits = 3)
  invisible(nm)
}

# Smallest bulk ESS per second over the parameters whose names match `pattern`.
ess_per_sec <- function(fit, pattern = "^beta_") {
  e <- unlist(fit$diagnostics$ess); e <- e[grepl(pattern, names(e))]
  min(e, na.rm = TRUE) / fit$convergence$sampling_time_sec
}

# Event times by numerical integration of a log hazard on a grid.
# loghaz(i, t) returns subject i's log hazard at the times t (> 0).
sim_event_times <- function(n, loghaz, max_time, cens_from = 1) {
  grid <- seq(0, 2 * max_time, length.out = 4001)
  Tt <- vapply(seq_len(n), function(i) {
    lh <- loghaz(i, pmax(grid, 1e-8))
    H <- c(0, cumsum(diff(grid) * (exp(lh[-1]) + exp(lh[-length(lh)])) / 2))
    e <- -log(stats::runif(1))
    if (H[length(H)] < e) Inf else stats::approx(H, grid, e, ties = "ordered")$y
  }, numeric(1))
  cens <- pmin(max_time, stats::runif(n, cens_from, 2 * max_time))
  list(time = pmin(Tt, cens), event = as.integer(Tt <= cens))
}

# One linear marker: y = (1 + b0) + (0.3 + b1) t + 0.2 age [+ b2 t^2] + e,
# visits every 0.5; Weibull hazard with log h = log 1.2 + 0.2 log t - 3
# + 0.5 m(t) - 0.4 trt.
sim_linear <- function(n = 200, seed = 1, quadratic = FALSE, max_time = 6) {
  set.seed(seed)
  sd_b <- if (quadratic) c(0.8, 0.25, 0.05) else c(0.8, 0.25)
  R <- diag(length(sd_b)); R[1, 2] <- R[2, 1] <- 0.3
  b <- matrix(stats::rnorm(n * length(sd_b)), n) %*% chol(diag(sd_b) %*% R %*% diag(sd_b))
  age <- stats::rnorm(n); trt <- stats::rbinom(n, 1, 0.5)
  m <- function(i, t) 1 + b[i, 1] + (0.3 + b[i, 2]) * t + 0.2 * age[i] +
    (if (quadratic) b[i, 3] * t^2 else 0)
  ev <- sim_event_times(n, function(i, t) log(1.2) + 0.2 * log(t) - 3 + 0.5 * m(i, t) -
                          0.4 * trt[i], max_time)
  dl <- do.call(rbind, lapply(seq_len(n), function(i) {
    t <- seq(0, ev$time[i], by = 0.5)
    data.frame(id = i, time = t, age = age[i], y = m(i, t) + stats::rnorm(length(t), 0, 0.3))
  }))
  list(data_long = dl,
       data_surv = data.frame(id = seq_len(n), time = ev$time, event = ev$event,
                              trt = trt, age = age),
       truth = list(beta = c(intercept = 1, time = 0.3, age = 0.2), sd_b = sd_b,
                    corr01 = 0.3, sigma_e = 0.3, alpha = 0.5, gamma_trt = -0.4,
                    shape = 1.2, log_lambda0 = -3))
}

# Two linear markers observed at different times, correlated random effects:
# y1 = (2 + b0) + (0.4 + b1) t + 0.3 age (visits every 0.5),
# y2 = (-1 + b2) + (0.2 + b3) t (visits every 1, from 0.25);
# log h = log 1.2 + 0.2 log t - 2.2 + 0.5 m1(t) - 0.4 m2(t).
sim_two_markers <- function(n = 200, seed = 1, max_time = 5) {
  set.seed(seed)
  sd_b <- c(0.7, 0.2, 0.6, 0.15)
  R <- matrix(c(1, 0.2, 0.5, 0.1, 0.2, 1, 0.1, 0.4, 0.5, 0.1, 1, 0.2, 0.1, 0.4, 0.2, 1), 4)
  b <- matrix(stats::rnorm(n * 4), n) %*% chol(diag(sd_b) %*% R %*% diag(sd_b))
  age <- stats::rnorm(n)
  m1 <- function(i, t) 2 + b[i, 1] + (0.4 + b[i, 2]) * t + 0.3 * age[i]
  m2 <- function(i, t) -1 + b[i, 3] + (0.2 + b[i, 4]) * t
  ev <- sim_event_times(n, function(i, t) log(1.2) + 0.2 * log(t) - 2.2 + 0.5 * m1(i, t) -
                          0.4 * m2(i, t), max_time)
  dl <- do.call(rbind, lapply(seq_len(n), function(i) {
    t1 <- seq(0, ev$time[i], by = 0.5); t2 <- seq(0.25, max_time, by = 1); t2 <- t2[t2 <= ev$time[i]]
    rbind(data.frame(id = i, time = t1, age = age[i], marker = "y1",
                     y = m1(i, t1) + stats::rnorm(length(t1), 0, 0.3)),
          if (length(t2)) data.frame(id = i, time = t2, age = age[i], marker = "y2",
                                     y = m2(i, t2) + stats::rnorm(length(t2), 0, 0.5)))
  }))
  list(data_long = dl, data_list = list(y1 = dl[dl$marker == "y1", ], y2 = dl[dl$marker == "y2", ]),
       data_surv = data.frame(id = seq_len(n), time = ev$time, event = ev$event, age = age),
       truth = list(sd_b = sd_b, corr = R, sigma_e = c(0.3, 0.5), alpha = c(0.5, -0.4)))
}

# Tumor size (Stein-Fojo or generalized Stein-Fojo) with overall survival.
# Time in years since the start of treatment, scans every `scan_every` years
# until death or censoring; psi = (log bsld, log ks, log kg[, logit phi]),
# arm effects on ks and kg; independent random effects with SD `omega`
# (a per-arm SD for ks with omega_ks_arm1); proportional error; Weibull
# hazard log h = log shape + (shape - 1) log t + log_lambda0 + gamma arm
# + alpha log m(t). A 3-level `site` column is added (no effect).
sim_tumor_os <- function(n = 150, seed = 1, model = c("sf", "gsf"), scan_every = 6 / 52,
                         max_time = 3, omega = c(0.3, 0.4, 0.4), omega_ks_arm1 = NULL,
                         phi = 0.3, sigma = 0.1, alpha = 0.6, gamma = -0.2, shape = 1.3) {
  model <- match.arg(model)
  set.seed(seed)
  beta <- c(log(60), 0, 0.4, log(0.3), -0.3)
  log_lambda0 <- -2 - alpha * log(60)
  arm <- stats::rbinom(n, 1, 0.5)
  om <- matrix(omega, n, 3, byrow = TRUE)
  if (!is.null(omega_ks_arm1)) om[arm == 1, 2] <- omega_ks_arm1
  b <- matrix(stats::rnorm(n * 3), n) * om
  th <- exp(cbind(beta[1], beta[2] + beta[3] * arm, beta[4] + beta[5] * arm) + b)
  mfun <- if (model == "sf") function(i, t) th[i, 1] * (exp(-th[i, 2] * t) + exp(th[i, 3] * t) - 1)
          else function(i, t) th[i, 1] * (phi * exp(-th[i, 2] * t) + (1 - phi) * exp(th[i, 3] * t))
  ev <- sim_event_times(n, function(i, t) log(shape) + (shape - 1) * log(t) + log_lambda0 +
                          gamma * arm[i] + alpha * log(mfun(i, t)), max_time)
  dl <- do.call(rbind, lapply(seq_len(n), function(i) {
    t <- seq(0, ev$time[i], by = scan_every); m <- mfun(i, t)
    data.frame(id = i, time = t, sld = m + stats::rnorm(length(t), 0, sigma * m))
  }))
  truth <- c(beta_sld_bsld_0 = beta[1], beta_sld_ks_0 = beta[2], beta_sld_ks_1 = beta[3],
             beta_sld_kg_0 = beta[4], beta_sld_kg_1 = beta[5], sigma_b0 = omega[1],
             sigma_b1 = omega[2], sigma_b2 = omega[3], sigma_e_sld = sigma,
             alpha_sld_log_value = alpha, shape = shape, log_lambda0 = log_lambda0)
  if (model == "gsf") truth <- c(truth, beta_sld_phi_0 = stats::qlogis(phi))
  list(data_long = dl,
       data_surv = data.frame(id = seq_len(n), time = ev$time, event = ev$event, arm = arm,
                              site = sample(c("north", "south", "west"), n, replace = TRUE)),
       truth = truth)
}

# Claret tumor growth inhibition with overall survival:
# m(t) = bsld exp(kg t - kd (1 - exp(-lambda t)) / lambda), random effects on
# log bsld, log kg, log kd (lambda fixed at 1), an arm effect on kd.
sim_claret_os <- function(n = 120, seed = 1, scan_every = 6 / 52, max_time = 3,
                          sigma = 0.1, alpha = 0.6) {
  set.seed(seed)
  beta <- c(log(60), log(0.4), log(1.5), 0.4, 0)
  arm <- stats::rbinom(n, 1, 0.5)
  b <- matrix(stats::rnorm(n * 3), n) %*% diag(c(0.3, 0.3, 0.3))
  th <- exp(cbind(beta[1], beta[2], beta[3] + beta[4] * arm, beta[5]) + cbind(b, 0))
  mfun <- function(i, t) th[i, 1] * exp(th[i, 2] * t - th[i, 3] * (1 - exp(-th[i, 4] * t)) / th[i, 4])
  log_lambda0 <- -2 - alpha * log(60)
  ev <- sim_event_times(n, function(i, t) log(1.3) + 0.3 * log(t) + log_lambda0 - 0.2 * arm[i] +
                          alpha * log(mfun(i, t)), max_time)
  dl <- do.call(rbind, lapply(seq_len(n), function(i) {
    t <- seq(0, ev$time[i], by = scan_every); m <- mfun(i, t)
    data.frame(id = i, time = t, sld = m + stats::rnorm(length(t), 0, sigma * m))
  }))
  list(data_long = dl,
       data_surv = data.frame(id = seq_len(n), time = ev$time, event = ev$event, arm = arm),
       truth = c(beta_sld_bsld_0 = beta[1], beta_sld_kg_0 = beta[2], beta_sld_kd_0 = beta[3],
                 beta_sld_kd_1 = beta[4], beta_sld_lambda_0 = beta[5], sigma_b0 = 0.3,
                 sigma_b1 = 0.3, sigma_b2 = 0.3, sigma_e_sld = sigma,
                 alpha_sld_log_value = alpha, shape = 1.3, log_lambda0 = log_lambda0))
}
