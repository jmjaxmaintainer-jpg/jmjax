# ==============================================================================
# Nonlinear and ODE markers (jmjax 0.6.0; Milestone 2).
# ==============================================================================

test_that("parameter-level absorbable directions: the theory note's checks (numpy/scipy)", {
  skip_if_no_backend()
  jmjax:::.get_backend()
  script <- normalizePath(testthat::test_path("python", "check_parameter_level.py"))
  out <- suppressWarnings(system2(
    reticulate::py_exe(),
    c(shQuote(script), shQuote(system.file("python", package = "jmjax"))),
    stdout = TRUE, stderr = TRUE))
  status <- attr(out, "status")
  if (is.null(status)) status <- 0L
  out <- paste(out, collapse = "\n")
  expect_identical(as.integer(status), 0L, info = out)
  expect_match(out, "ALL PASS", fixed = TRUE)
})

nl_ctrl <- function(...) {
  utils::modifyList(list(num_warmup = 40, num_samples = 40, num_chains = 1,
                         progress_bar = FALSE, seed = 3), list(...))
}
sf_fit <- function(sim, ...) {
  jm_bayes(nl_marker(sld ~ sf, params = list(ks = ~ arm, kg = ~ arm)),
           survival::Surv(time, event) ~ arm, sim$data_long, sim$data_surv,
           id_var = "id", time_var = "time", baseline = "weibull",
           functional_forms = "log_value", ...)
}

test_that("nl_marker() builds and checks a parameter model", {
  m <- nl_marker(sld ~ sf, params = list(ks = ~ arm, kg = ~ arm), random = c("ks", "kg"))
  expect_s3_class(m, "jmjax_nl_marker")
  expect_identical(m$param_names, c("bsld", "ks", "kg"))
  expect_identical(m$random, c("ks", "kg"))
  expect_identical(m$transform, c("exp", "exp", "exp"))
  expect_identical(nl_marker(y ~ gsf)$transform, c("exp", "exp", "exp", "expit"))
  expect_output(print(m), "Stein|sf")
  expect_error(nl_marker(sld ~ nope), "unknown trajectory")
  expect_error(nl_marker(sld ~ sf, params = list(zz = ~ arm)), "named after the parameters")
  expect_error(jm_mle(m, survival::Surv(time, event) ~ 1, data.frame(), data.frame(),
                      id_var = "id", time_var = "time"), "jm_bayes\\(\\) only")
})

test_that("a Stein-Fojo marker fits, with the parameter-level rotation and MAP start", {
  skip_if_no_backend()
  sim <- simulate_sf_os(n = 60, seed = 1)
  fit <- sf_fit(sim, control = nl_ctrl())
  nm <- names(fit$estimates)
  expect_true(all(c("beta_sld_bsld_0", "beta_sld_ks_0", "beta_sld_ks_1", "beta_sld_kg_0",
                    "beta_sld_kg_1", "sigma_e_sld", "alpha_sld_log_value",
                    "sigma_b0", "sigma_b1", "sigma_b2", "rho_1_2") %in% nm))
  rot <- fit$convergence$orthogonalize$rotation
  expect_true(isTRUE(rot$applied))
  expect_identical(rot$construction, "parameter_level")
  expect_identical(as.integer(rot$k), 2L)                     # span{1, arm}
  expect_identical(as.integer(rot$dense_block_size), 11L)      # 5 + 2 x 3
  ini <- fit$convergence$init
  expect_true(isTRUE(ini$used))
  # the mode search must actually move (0.6.0 fix: before, a non-finite
  # first trial step ended it at the prior-median start)
  expect_lt(ini$neg_log_density, ini$neg_log_density_start - 1)
  expect_gt(as.integer(ini$descent_iters), 1L)
  expect_identical(length(fit$convergence$by_chain$step_size), 1L)
  pc <- fit$convergence$nl_param_corr$sld
  expect_true(all(c("bsld~ks", "bsld~kg", "ks~kg") %in% names(pc)))
  expect_identical(names(VarCorr(fit)$sd), c("sld:bsld", "sld:ks", "sld:kg"))
  expect_true(all(is.finite(fit$estimates)))
  expect_error(predict(fit, times = 1), "nonlinear")
})

test_that("the likelihood is exactly invariant along every parameter-level generator", {
  skip_if_no_backend()
  if (!identical(jmjax:::.backend_precision(), "float64")) skip("needs the float64 backend")
  be <- jmjax:::.get_backend()
  sim <- simulate_sf_os(n = 50, seed = 2)
  fit <- sf_fit(sim, control = nl_ctrl(num_warmup = 3, num_samples = 3, init = "median",
                                       return_backend_data = TRUE))
  bd <- fit$backend_data
  gens <- be$multi_model$absorbable_generators(bd)
  expect_gte(length(gens), 2L)        # a basis of ker M: every d here (Z = I)
  N <- nrow(sim$data_surv); Q <- 3L
  set.seed(5)
  R <- stats::cov2cor(crossprod(matrix(stats::rnorm(9), 3)) + diag(3))
  sb <- c(0.3, 0.4, 0.5); L <- diag(sb) %*% t(chol(R))
  base <- list(beta = c(log(60), 0.1, 0.3, log(0.3), -0.2), sigma_e = 0.12,
               alpha = 0.5, log_lambda0 = -4.4, log_shape = log(1.3), gamma = -0.2,
               sigma_b = sb, L_corr = t(chol(R)), b_std = matrix(stats::rnorm(N * Q), N))
  ll <- function(pp) be$multi_model$evaluate_backend(bd, pp, likelihood_only = TRUE)
  shift <- function(c, d, D) {
    b <- base$b_std %*% t(L) + c * D
    utils::modifyList(base, list(beta = base$beta + c * d, b_std = b %*% solve(t(L))))
  }
  l0 <- ll(base)
  for (g in gens) {
    for (c in c(-0.7, 0.4)) {
      l1 <- ll(shift(c, as.numeric(g$d), as.matrix(g$Delta)))
      expect_lt(abs(l1 - l0), 1e-10 * abs(l0), label = sprintf("|%.10f - %.10f|", l1, l0))
    }
  }
  # a shift that is not absorbable (the arm effect on ks, without b) changes it
  expect_gt(abs(ll(utils::modifyList(base, list(beta = base$beta + c(0, 0, 0.3, 0, 0)))) - l0), 1)

  # rotation exactness: rotated against unrotated full log density
  Qb <- reticulate::py_get_attr(be$multi_model, "_absorbable_basis_param")(
    bd$nl_data[[1]]$Xpsi, bd$nl_data[[1]]$Zsel)[[1]]
  V <- reticulate::py_get_attr(be$multi_model, "_householder_reflectors")(Qb)
  ld0 <- be$multi_model$evaluate_backend(bd, base)
  ld1 <- be$multi_model$evaluate_backend(bd, base, gen_reflectors = V)
  expect_lt(abs(ld0 - ld1), 1e-10 * max(1, abs(ld0)))
})

test_that("a linear and a nonlinear marker stack, with one union basis", {
  skip_if_no_backend()
  sim <- simulate_sf_os(n = 60, seed = 4)
  sim$data_surv$age <- stats::rnorm(60)
  lin <- sim$data_long[sim$data_long$time <= 1, ]
  lin$y <- 1 + 0.5 * lin$time + rep(stats::rnorm(60), table(lin$id)) + stats::rnorm(nrow(lin), 0, 0.3)
  lin$age <- sim$data_surv$age[lin$id]
  fit <- jm_bayes(list(sld = nl_marker(sld ~ sf, params = list(ks = ~ arm, kg = ~ arm)),
                       lab = y ~ time + age),
                  survival::Surv(time, event) ~ arm,
                  list(sld = sim$data_long, lab = lin), sim$data_surv,
                  id_var = "id", time_var = "time", baseline = "weibull",
                  random_formula = list(lab = ~ time),
                  control = nl_ctrl(num_warmup = 20, num_samples = 20))
  rot <- fit$convergence$orthogonalize$rotation
  expect_identical(rot$construction, "joint_multi_marker+parameter_level")
  expect_identical(as.integer(rot$k), 3L)          # span{1, arm} + span{1, age}
  expect_true(all(c("alpha_lab", "alpha_sld", "beta_lab_2", "beta_sld_kg_1") %in% names(fit$estimates)))
  expect_identical(dim(VarCorr(fit)$corr), c(5L, 5L))
})

test_that("Stein-Fojo with overall survival: recovery", {
  skip_if_no_backend()
  skip_if_slow_mcmc()
  sim <- simulate_sf_os(n = 300, seed = 11)
  fit <- sf_fit(sim, control = list(num_warmup = 1000, num_samples = 1000, num_chains = 2,
                                    progress_bar = FALSE, seed = 11, re_structure = "diagonal"))
  tr <- sim$truth; est <- fit$estimates; se <- fit$se
  within <- function(nm, truth) expect_lt(abs(est[[nm]] - truth), 3 * se[[nm]],
    label = sprintf("%s: %.4f vs truth %.4f (se %.4f)", nm, est[[nm]], truth, se[[nm]]))
  bn <- c("beta_sld_bsld_0", "beta_sld_ks_0", "beta_sld_ks_1", "beta_sld_kg_0", "beta_sld_kg_1")
  for (j in seq_along(bn)) within(bn[j], tr$beta[j])
  for (j in 1:3) within(paste0("sigma_b", j - 1), tr$omega[j])
  within("sigma_e_sld", tr$sigma); within("alpha_sld_log_value", tr$alpha)
  within("gamma_0", tr$gamma); within("shape", tr$shape)
  expect_lt(max(unlist(fit$diagnostics$rhat), na.rm = TRUE), 1.05)
})

# ---- ODE markers ------------------------------------------------------------
skip_if_no_ode <- function() {
  skip_if_no_backend()
  if (!reticulate::py_module_available("diffrax")) skip("diffrax not installed")
}
ode_base <- function(N, Q = 3L, beta = c(log(60), 0.1, 0.3, log(0.3), -0.2)) {
  set.seed(5)
  R <- stats::cov2cor(crossprod(matrix(stats::rnorm(Q * Q), Q)) + diag(Q))
  list(beta = beta, sigma_e = 0.12, alpha = 0.5, log_lambda0 = -4.4,
       log_shape = log(1.3), gamma = -0.2, sigma_b = seq(0.3, 0.5, length.out = Q),
       L_corr = t(chol(R)), b_std = matrix(stats::rnorm(N * Q), N))
}
bd_of <- function(model, sim, ...) {
  f <- jm_bayes(model, survival::Surv(time, event) ~ arm, sim$data_long, sim$data_surv,
                id_var = "id", time_var = "time", baseline = "weibull",
                functional_forms = "log_value",
                control = nl_ctrl(num_warmup = 2, num_samples = 2, init = "median",
                                  return_backend_data = TRUE, ...))
  f$backend_data
}

test_that("Stein-Fojo through diffrax agrees with the closed form (log density and gradient)", {
  skip_if_no_ode()
  if (!identical(jmjax:::.backend_precision(), "float64")) skip("needs the float64 backend")
  be <- jmjax:::.get_backend()
  sim <- simulate_sf_os(n = 30, seed = 6)
  pr <- list(ks = ~ arm, kg = ~ arm)
  bd_cf <- bd_of(nl_marker(sld ~ sf, params = pr), sim)
  bd_od <- bd_of(nl_marker(sld ~ sf_ode, params = pr), sim, ode_rtol = 1e-10, ode_atol = 1e-12)
  p0 <- ode_base(30)
  a <- be$multi_model$evaluate_backend(bd_cf, p0, grad_wrt = "beta")
  b <- be$multi_model$evaluate_backend(bd_od, p0, grad_wrt = "beta")
  expect_lt(abs(a[[1]] - b[[1]]), 1e-7 * abs(a[[1]]))
  expect_lt(max(abs(a[[2]] - b[[2]])), 1e-5 * max(1, max(abs(a[[2]]))))
  # finite differences against autodiff through the solver
  h <- 1e-5
  fd <- vapply(seq_along(p0$beta), function(j) {
    e <- replace(numeric(5), j, h)
    (be$multi_model$evaluate_backend(bd_od, utils::modifyList(p0, list(beta = p0$beta + e))) -
       be$multi_model$evaluate_backend(bd_od, utils::modifyList(p0, list(beta = p0$beta - e)))) / (2 * h)
  }, numeric(1))
  expect_lt(max(abs(fd - b[[2]])), 1e-4 * max(1, max(abs(b[[2]]))))
})

test_that("ODE markers: exact invariance along the generators, through the solver", {
  skip_if_no_ode()
  if (!identical(jmjax:::.backend_precision(), "float64")) skip("needs the float64 backend")
  be <- jmjax:::.get_backend()
  sim <- simulate_claret_os(n = 30, seed = 7)
  m <- nl_marker(sld ~ claret, params = list(kd = ~ arm), random = c("bsld", "kg", "kd"))
  bd <- bd_of(m, sim)
  gens <- be$multi_model$absorbable_generators(bd)
  expect_gte(length(gens), 1L)
  p0 <- ode_base(30, beta = c(log(60), log(0.4), log(1.5), 0.3, 0))
  L <- diag(p0$sigma_b) %*% p0$L_corr
  ll <- function(pp) be$multi_model$evaluate_backend(bd, pp, likelihood_only = TRUE)
  l0 <- ll(p0)
  for (g in gens) {
    b <- p0$b_std %*% t(L) + 0.5 * as.matrix(g$Delta)
    l1 <- ll(utils::modifyList(p0, list(beta = p0$beta + 0.5 * as.numeric(g$d),
                                         b_std = b %*% solve(t(L)))))
    expect_lt(abs(l1 - l0), 1e-8 * abs(l0))
  }
  expect_gt(abs(ll(utils::modifyList(p0, list(beta = p0$beta + c(0, 0, 0, 0.3, 0)))) - l0), 1)
  # lambda has no random effect: covariates of lambda alone would not be absorbable,
  # and the basis is span{1, arm} from bsld, kg, kd
  rot_k <- reticulate::py_get_attr(be$multi_model, "_absorbable_basis_param")(
    bd$nl_data[[1]]$Xpsi, bd$nl_data[[1]]$Zsel)[[2]]$k
  expect_identical(as.integer(rot_k), 2L)
})

test_that("the cumulative hazard as an ODE state agrees with the quadrature", {
  skip_if_no_ode()
  be <- jmjax:::.get_backend()
  sim <- simulate_sf_os(n = 30, seed = 8)
  pr <- list(ks = ~ arm, kg = ~ arm)
  m <- nl_marker(sld ~ sf_ode, params = pr)
  bd_q <- bd_of(m, sim, ode_rtol = 1e-10, ode_atol = 1e-12)
  bd_o <- bd_of(m, sim, ode_rtol = 1e-10, ode_atol = 1e-12, cumhaz = "ode")
  p0 <- ode_base(30)
  a <- be$multi_model$evaluate_backend(bd_q, p0)
  b <- be$multi_model$evaluate_backend(bd_o, p0)
  expect_lt(abs(a - b), 1e-4 * max(1, abs(a)))
})

test_that("a user ODE file gives the same log density as the built-in Claret model", {
  skip_if_no_ode()
  be <- jmjax:::.get_backend()
  f <- tempfile(fileext = ".py")
  writeLines(c("import jax.numpy as jnp",
               "def rhs(t, y, theta, u):",
               "    return (theta[1] - theta[2] * jnp.exp(-theta[3] * t)) * y",
               "def y0(theta, u):",
               "    return jnp.atleast_1d(theta[0])"), f)
  sim <- simulate_claret_os(n = 25, seed = 9)
  bd_b <- bd_of(nl_marker(sld ~ claret, params = list(kd = ~ arm)), sim)
  bd_u <- bd_of(nl_marker(sld ~ ode, params = list(kd = ~ arm), ode_file = f,
                          param_names = c("bsld", "kg", "kd", "lambda")), sim)
  p0 <- ode_base(25, Q = 4L, beta = c(log(60), log(0.4), log(1.5), 0.3, 0))
  expect_equal(be$multi_model$evaluate_backend(bd_u, p0),
               be$multi_model$evaluate_backend(bd_b, p0), tolerance = 1e-10)
})

test_that("a Claret ODE marker fits (fast) and reports solver failures", {
  skip_if_no_ode()
  sim <- simulate_claret_os(n = 40, seed = 10)
  fit <- jm_bayes(nl_marker(sld ~ claret, params = list(kd = ~ arm),
                            random = c("bsld", "kg", "kd")),
                  survival::Surv(time, event) ~ arm, sim$data_long, sim$data_surv,
                  id_var = "id", time_var = "time", baseline = "weibull",
                  functional_forms = "log_value", control = nl_ctrl(num_warmup = 20, num_samples = 20))
  expect_true(all(is.finite(fit$estimates)))
  expect_identical(as.integer(fit$convergence$orthogonalize$rotation$k), 2L)
  expect_false(is.null(fit$convergence$ode_failures_at_draws))
})

test_that("Claret ODE with overall survival: recovery", {
  skip_if_no_ode()
  skip_if_slow_mcmc()
  sim <- simulate_claret_os(n = 200, seed = 12)
  fit <- jm_bayes(nl_marker(sld ~ claret, params = list(kd = ~ arm),
                            random = c("bsld", "kg", "kd")),
                  survival::Surv(time, event) ~ arm, sim$data_long, sim$data_surv,
                  id_var = "id", time_var = "time", baseline = "weibull",
                  functional_forms = "log_value",
                  # 1000 draws per chain: at 500, sigma_b0 reached R-hat 1.06 with
                  # healthy chains once nonlinear fits targeted acceptance 0.9
                  control = list(num_warmup = 500, num_samples = 1000, num_chains = 2,
                                 progress_bar = FALSE, seed = 12, re_structure = "diagonal"))
  tr <- sim$truth; est <- fit$estimates; se <- fit$se
  within <- function(nm, truth) expect_lt(abs(est[[nm]] - truth), 3 * se[[nm]],
    label = sprintf("%s: %.4f vs truth %.4f (se %.4f)", nm, est[[nm]], truth, se[[nm]]))
  bn <- c("beta_sld_bsld_0", "beta_sld_kg_0", "beta_sld_kd_0", "beta_sld_kd_1", "beta_sld_lambda_0")
  for (j in seq_along(bn)) within(bn[j], tr$beta[j])
  within("alpha_sld_log_value", tr$alpha); within("sigma_e_sld", tr$sigma)
  rh <- unlist(fit$diagnostics$rhat)
  cv <- fit$convergence
  expect_lt(max(rh, na.rm = TRUE), 1.05, label = sprintf(
    "max R-hat (%s = %.3f; step sizes %s; divergences %s; rescued chains: %d)",
    names(which.max(rh)), max(rh, na.rm = TRUE),
    paste(signif(unlist(cv$by_chain$step_size), 3), collapse = ", "),
    paste(unlist(cv$by_chain$n_divergences), collapse = ", "), length(cv$rescued_chains)))
})

# ---- random-effect SDs by group (jmpost's per-arm omegas) ---------------------
test_that("re_sd_by: per-arm SDs, exact rotation, basis extended only when needed", {
  skip_if_no_backend()
  if (!identical(jmjax:::.backend_precision(), "float64")) skip("needs the float64 backend")
  be <- jmjax:::.get_backend()
  sim <- simulate_sf_os(n = 50, seed = 13)
  sim$data_surv$site <- rep(c("a", "b", "c"), length.out = 50)
  ctl <- function(...) nl_ctrl(num_warmup = 10, num_samples = 10, re_structure = "diagonal", ...)
  f1 <- sf_fit(sim, control = ctl(re_sd_by = list(var = "arm", effects = c("sld:ks", "sld:kg")),
                                  return_backend_data = TRUE))
  nm <- names(f1$estimates)
  expect_true(all(c("sigma_b1", "sigma_b2", "sigma_b1_1", "sigma_b2_1") %in% nm))
  expect_false("sigma_b0_1" %in% nm)
  expect_identical(as.integer(f1$convergence$orthogonalize$rotation$k), 2L)  # arm is in A
  f2 <- sf_fit(sim, control = ctl(re_sd_by = "site"))
  expect_identical(as.integer(f2$convergence$orthogonalize$rotation$k), 6L)  # span{1,arm} x 3 sites
  expect_true(all(c("sigma_b0_b", "sigma_b2_c") %in% names(f2$estimates)))
  expect_error(sf_fit(sim, control = ctl(re_sd_by = "nope")), "not a column")

  # exactness with group SDs: rotated vs unrotated log density
  bd <- f1$backend_data
  Qb <- reticulate::py_get_attr(be$multi_model, "_absorbable_basis_param")(
    bd$nl_data[[1]]$Xpsi, bd$nl_data[[1]]$Zsel)[[1]]
  V <- reticulate::py_get_attr(be$multi_model, "_householder_reflectors")(Qb)
  p0 <- c(ode_base(50), list(sigma_b_grp = matrix(c(0.6, 0.2), 1, 2)))
  p0$L_corr <- diag(3)
  ld0 <- be$multi_model$evaluate_backend(bd, p0)
  ld1 <- be$multi_model$evaluate_backend(bd, p0, gen_reflectors = V)
  expect_lt(abs(ld0 - ld1), 1e-10 * max(1, abs(ld0)))

  # center_absorbable with group SDs: group-blocked basis (one group per
  # column), W_c = L_g(c) U_c; the density is the unrotated one minus
  # sum_c log det L_g(c) (L_corr = I here, so log det L_g = sum log S_g).
  ext <- reticulate::py_get_attr(be$multi_model, "_extend_by_groups")(
    Qb, as.integer(unlist(bd$re_group)), blocked = TRUE)
  Qe <- ext[[1]]; cg <- as.integer(ext[[2]])
  expect_identical(ncol(Qe), 2L)
  Ve <- reticulate::py_get_attr(be$multi_model, "_householder_reflectors")(Qe)
  ld2 <- be$multi_model$evaluate_backend(bd, p0, gen_reflectors = Ve,
                                         center_absorbable = TRUE, gen_col_group = cg)
  S <- rbind(p0$sigma_b, p0$sigma_b)
  S[2, as.integer(unlist(bd$re_group_cols)) + 1L] <- p0$sigma_b_grp
  logdet <- sum(vapply(cg, function(g) sum(log(S[g + 1L, ])), numeric(1)))
  expect_lt(abs((ld0 - logdet) - ld2), 1e-9 * max(1, abs(ld0)))
  f3 <- sf_fit(sim, control = ctl(re_sd_by = list(var = "arm", effects = c("sld:ks", "sld:kg")),
                                  center_absorbable = TRUE))
  rot <- f3$convergence$orthogonalize$rotation
  expect_true(isTRUE(rot$center_absorbable))
  expect_identical(as.integer(rot$k), 2L)
  expect_identical(as.integer(rot$k_before_group_extension), 2L)
  expect_length(unlist(rot$column_groups), 2L)
})

test_that("benchmark controls: gradients, divergence info, dense beta, fixed SDs, centred, dispersed starts", {
  skip_if_no_backend()
  sim <- simulate_sf_os(n = 50, seed = 21)
  ctl <- function(...) nl_ctrl(num_warmup = 20, num_samples = 20, num_chains = 2,
                               re_structure = "diagonal",
                               re_sd_by = list(var = "arm", effects = c("sld:ks", "sld:kg")),
                               count_warmup_steps = TRUE, return_divergence_info = TRUE, ...)
  f <- sf_fit(sim, control = ctl())
  cv <- f$convergence
  expect_gt(cv$n_grad_warmup, 0); expect_gt(cv$n_grad_sampling, 0)
  di <- cv$divergence_info
  expect_length(di$diverging, 40L); expect_length(di$num_steps, 40L)
  expect_identical(dim(di$U), c(40L, 2L, 3L))
  expect_true(isTRUE(cv$init$dispersed))
  fa <- sf_fit(sim, control = ctl(rotate_absorbable = FALSE, dense_mass_beta = TRUE))
  expect_identical(dim(fa$convergence$divergence_info$U), c(40L, 2L, 3L))   # unrotated, same basis
  ff <- sf_fit(sim, control = ctl(fixed_sigma_b = c(0.3, 0.4, 0.4), fixed_sigma_b_grp = c(0.2, 0.5)))
  expect_equal(unique(round(unlist(ff$posterior_samples$sigma_b1_1), 12)), 0.2)
  fc <- sf_fit(sim, control = ctl(rotate_absorbable = FALSE, centered_re = TRUE))
  expect_true(all(is.finite(unlist(fc$estimates))))
  expect_error(sf_fit(sim, control = ctl(centered_re = TRUE)), "rotate_absorbable = FALSE")
  f0 <- sf_fit(sim, control = ctl(init_dispersion = 0))
  expect_false(isTRUE(f0$convergence$init$dispersed))
})

test_that("collapsed parameterization (proof of concept) runs and checks closure", {
  skip_if_no_backend()
  sim <- simulate_sf_os(n = 50, seed = 22)
  f <- sf_fit(sim, control = nl_ctrl(num_warmup = 2, num_samples = 2, re_structure = "diagonal",
                                     re_sd_by = list(var = "arm", effects = c("sld:ks", "sld:kg")),
                                     return_backend_data = TRUE))
  jmjax:::.get_backend()
  K <- reticulate::import("jmjax_backend._poc_collapsed")
  o <- K$fit_collapsed(f$backend_data, num_warmup = 30L, num_samples = 30L, num_chains = 1L, seed = 1L)
  expect_identical(dim(o$beta), c(30L, 5L))
  expect_lt(o$closure_residual, 1e-8)
  expect_identical(as.integer(unlist(o$k)), c(1L, 2L, 2L))   # bsld collapses its intercept only
  expect_true(all(is.finite(o$beta)))
})

test_that("a formula as the only functional_forms of nonlinear markers is refused, not ignored", {
  skip_if_no_backend()
  sim <- simulate_sf_os(n = 20, seed = 23)
  expect_error(jm_bayes(nl_marker(sld ~ sf), survival::Surv(time, event) ~ 1, sim$data_long,
                        sim$data_surv, id_var = "id", time_var = "time", baseline = "weibull",
                        functional_forms = ~ value(sld), control = nl_ctrl()),
               "character vector")
})

test_that("ODE inputs: per-subject rows reach u, and a model that ignores them is unchanged", {
  # Found by the cookbook (recipe 11): with inputs, the parameter count was
  # overwritten while building u, and the fit stopped in jm_fit_multi.
  skip_if_no_ode()
  be <- jmjax:::.get_backend()
  f <- tempfile(fileext = ".py")
  writeLines(c("import jax.numpy as jnp",
               "def rhs(t, y, theta, u):",
               "    return (theta[1] - theta[2] * jnp.exp(-theta[3] * t)) * y + 0.0 * jnp.sum(u)",
               "def y0(theta, u):",
               "    return jnp.atleast_1d(theta[0])"), f)
  sim <- simulate_claret_os(n = 20, seed = 24)
  inp <- data.frame(id = c(1, 1, 2, 5), start = c(0, 1, 0, 0.5), rate = c(1, -0.5, 2, 1))
  pn <- c("bsld", "kg", "kd", "lambda")
  bd_u <- bd_of(nl_marker(sld ~ ode, params = list(kd = ~ arm), ode_file = f, param_names = pn,
                          inputs = inp), sim)
  bd_0 <- bd_of(nl_marker(sld ~ ode, params = list(kd = ~ arm), ode_file = f, param_names = pn), sim)
  u <- bd_u$nl_data[[1]]$u
  expect_identical(dim(u), c(20L, 2L, 3L))                 # 20 subjects, max 2 rows, 1 + 2 columns
  expect_equal(u[1, , ], rbind(c(1, 0, 1), c(1, 1, -0.5)))
  expect_equal(u[3, , ], matrix(0, 2, 3))                   # no rows: zero padding
  p0 <- ode_base(20, Q = 4L, beta = c(log(60), log(0.4), log(1.5), 0.3, 0))
  expect_equal(be$multi_model$evaluate_backend(bd_u, p0),
               be$multi_model$evaluate_backend(bd_0, p0), tolerance = 1e-10)
})

test_that("a chain whose step size collapsed in warm-up is restarted from a healthy one", {
  skip_if_no_backend()
  jmjax:::.get_backend()
  res <- reticulate::py_run_string('
import jax, numpy as np, numpyro, numpyro.distributions as dist
from numpyro.infer import MCMC, NUTS
from jmjax_backend.multi_model import _rescue_stuck_chains
def _m():
    numpyro.sample("x", dist.Normal(0.0, 1.0).expand([3]))
_mc = MCMC(NUTS(_m), num_warmup=50, num_samples=20, num_chains=2, progress_bar=False)
_mc.warmup(jax.random.PRNGKey(0))
_st = _mc.post_warmup_state
_st = _st._replace(adapt_state=_st.adapt_state._replace(
    step_size=_st.adapt_state.step_size.at[1].set(1e-300)))
_mc.post_warmup_state = _st
rescue_out = _rescue_stuck_chains(_mc, 2)
_new = _mc.post_warmup_state
rescue_ok = bool(rescue_out is not None and rescue_out[0]["chain"] == 2
    and float(_new.adapt_state.step_size[1]) == float(_new.adapt_state.step_size[0])
    and np.allclose(np.asarray(_new.z["x"][1]), np.asarray(_new.z["x"][0]))
    and not np.array_equal(np.asarray(_new.rng_key[1]), np.asarray(_new.rng_key[0])))
_mc.run(_new.rng_key)
_x = np.asarray(_mc.get_samples(group_by_chain=True)["x"])
rescue_runs = bool(np.all(np.isfinite(_x)) and not np.allclose(_x[0], _x[1]))
healthy_out = _rescue_stuck_chains(_mc, 2)
', convert = TRUE)
  expect_true(res$rescue_ok)
  expect_true(res$rescue_runs)            # the restarted chain samples, on its own stream
  expect_null(res$healthy_out)            # nothing to rescue when both chains are healthy
})

test_that("a stalled chain is restarted when off the bulk, but kept when it may be a second mode", {
  skip_if_no_backend()
  jmjax:::.get_backend()
  res <- reticulate::py_run_string('
import jax, jax.numpy as jnp, numpy as np, numpyro, numpyro.distributions as dist
from numpyro.infer import MCMC, NUTS
from numpyro.infer.util import potential_energy as _pe
from jmjax_backend.multi_model import _sample_with_rescue
def _stall(mc, model, x):
    # chain 2 moved to x with a collapsed step size; its potential energy and
    # gradient recomputed there, as in a real end-of-warm-up state
    st = mc.post_warmup_state
    v, g = jax.value_and_grad(lambda zz: _pe(model, (), {}, zz))({"x": jnp.asarray(x)})
    mc.post_warmup_state = st._replace(
        z={"x": st.z["x"].at[1].set(x)},
        z_grad={"x": st.z_grad["x"].at[1].set(g["x"])},
        potential_energy=st.potential_energy.at[1].set(v),
        adapt_state=st.adapt_state._replace(step_size=st.adapt_state.step_size.at[1].set(1e-300)))
# (a) unimodal: stalled 10 SDs out, far less dense than any draw -> restarted
def _m1():
    numpyro.sample("x", dist.Normal(0.0, 1.0).expand([3]))
_a = MCMC(NUTS(_m1), num_warmup=100, num_samples=200, num_chains=2, progress_bar=False)
_a.warmup(jax.random.PRNGKey(1))
_stall(_a, _m1, jnp.full(3, 10.0))
ra = _sample_with_rescue(_a, 2, _m1, {})[0]
_xa = np.asarray(_a.get_samples(group_by_chain=True)["x"])
a_ok = bool(ra["restarted"] and not ra["suspect_mode"] and ra["density_rank"] == 1.0
            and ra["max_abs_z"] > 5 and np.abs(_xa[1]).max() < 6)
# (b) two modes at -6 and +6: both chains adapted at -6, chain 2 stalled at +6,
#     far but as dense as the bulk -> not restarted, its draws stay at +6
def _m2():
    x = numpyro.sample("x", dist.Normal(0.0, 10.0))
    numpyro.factor("mix", jnp.logaddexp(dist.Normal(-6.0, 0.5).log_prob(x),
                                        dist.Normal(6.0, 0.5).log_prob(x)))
_b = MCMC(NUTS(_m2), num_warmup=100, num_samples=50, num_chains=2, progress_bar=False)
_b.warmup(jax.random.PRNGKey(2), init_params={"x": jnp.array([-6.0, -6.0])})
_stall(_b, _m2, 6.0)
rb = _sample_with_rescue(_b, 2, _m2, {})[0]
_xb = np.asarray(_b.get_samples(group_by_chain=True)["x"])
a_info = {k: ra.get(k) for k in ("density_rank", "max_abs_z", "restarted", "suspect_mode")}
b_info = {k: rb.get(k) for k in ("density_rank", "max_abs_z", "restarted", "suspect_mode")}
b_info["x2_range"] = [float(_xb[1].min()), float(_xb[1].max())]
b_info["x1_max"] = float(_xb[0].max())
b_ok = bool(rb["suspect_mode"] and not rb["restarted"] and rb["density_rank"] < 0.5
            and np.allclose(_xb[1], 6.0) and _xb[0].max() < 0)
', convert = TRUE)
  expect_true(res$a_ok, label = paste(names(res$a_info), unlist(res$a_info), collapse = " "))
  expect_true(res$b_ok, label = paste(names(res$b_info), unlist(res$b_info), collapse = " "))
  w <- character()
  withCallingHandlers(
    jmjax:::.jmjax_rescue_warning(list(res$ra, res$rb)),
    warning = function(cnd) { w <<- c(w, conditionMessage(cnd)); invokeRestart("muffleWarning") })
  expect_length(w, 2L)
  expect_match(w[1], "was restarted from chain 1")
  expect_match(w[2], "possibly a separate mode, so it was NOT restarted")
})
