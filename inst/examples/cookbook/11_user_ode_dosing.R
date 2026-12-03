# ==============================================================================
# 11  Your own ODE, with per-subject dosing inputs
#
# A Python file defines rhs(t, y, theta, u) and y0(theta, u) (JAX code);
# theta holds the natural parameters in the order of param_names, and u the
# subject's rows of `inputs` (a first column of ones, then your numeric
# columns, zero-padded to a common number of rows). Here: logistic tumor
# growth with an Emax drug effect,
#   dT/dt = kg T (1 - T/K) - emax E(t) T,   E = C / (EC50 + C),
# where the exposure C(t) follows a continuous infusion that reaches steady
# state with rate KE: each input row (start, rate change) adds
# rate * (1 - exp(-KE (t - start))) from its start on. Arm 1 starts at twice
# the dose; half the subjects have their dose halved at a random time.
# Data simulated in R with a fine Runge-Kutta grid. Runtime: 5-10 min.
#
# Keep the exposure smooth: pulsed doses (many discontinuities in the
# right-hand side) force tiny solver steps at every dose and make each
# gradient far more expensive.
# ==============================================================================
library(jmjax)
h <- system.file("examples", "cookbook", "_helpers.R", package = "jmjax")
if (!nzchar(h)) h <- file.path("inst", "examples", "cookbook", "_helpers.R")   # source tree
source(h)

K <- 150; EC50 <- 1; KE <- 12                       # mm; concentration units; per year
ode_file <- tempfile(fileext = ".py")
writeLines(c(
  "import jax.numpy as jnp",
  sprintf("K, EC50, KE = %g, %g, %g", K, EC50, KE),
  "def conc(t, u):",
  "    # u rows: [1 (a real row; padding rows are 0), start time, rate change]",
  "    tau = t - u[:, 1]",
  "    on = (u[:, 0] > 0) & (tau > 0)",
  "    tau = jnp.where(on, tau, 0.0)",
  "    return jnp.sum(jnp.where(on, u[:, 2] * (1.0 - jnp.exp(-KE * tau)), 0.0))",
  "def rhs(t, y, theta, u):",
  "    C = conc(t, u)",
  "    return jnp.atleast_1d(theta[1] * y[0] * (1.0 - y[0] / K)",
  "                          - theta[2] * C / (EC50 + C) * y[0])",
  "def y0(theta, u):",
  "    return jnp.atleast_1d(theta[0])"), ode_file)
cat(readLines(ode_file), sep = "\n")

# ---- simulate ------------------------------------------------------------------
set.seed(11)
n <- 60; max_time <- 2
arm <- rbinom(n, 1, 0.5)
reduce <- rbinom(n, 1, 0.5) == 1
t_red <- runif(n, 0.5, 1.5)
inputs <- do.call(rbind, lapply(seq_len(n), function(i) rbind(
  data.frame(id = i, start = 0, rate = 1 + arm[i]),
  if (reduce[i]) data.frame(id = i, start = t_red[i], rate = -(1 + arm[i]) / 2))))
beta <- c(log(60), log(0.8), log(1.5))              # log bsld, log kg, log emax
b <- matrix(rnorm(n * 3), n) %*% diag(c(0.3, 0.3, 0.3))
th <- exp(sweep(b, 2, beta, "+"))
rows <- split(inputs[, c("start", "rate")], factor(inputs$id, levels = seq_len(n)))
conc_r <- function(t, i) { r <- rows[[i]]; tau <- t - r$start
  sum((r$rate * (1 - exp(-KE * pmax(tau, 0))))[tau > 0]) }
dt <- 1 / 1000; grid <- seq(0, max_time, by = dt)
f <- function(t, T, i) { C <- conc_r(t, i); th[i, 2] * T * (1 - T / K) - th[i, 3] * C / (EC50 + C) * T }
traj <- t(vapply(seq_len(n), function(i) {
  T <- numeric(length(grid)); T[1] <- th[i, 1]
  for (k in seq_along(grid)[-1]) { t0 <- grid[k - 1]; y <- T[k - 1]
    k1 <- f(t0, y, i); k2 <- f(t0 + dt / 2, y + dt / 2 * k1, i)
    k3 <- f(t0 + dt / 2, y + dt / 2 * k2, i); k4 <- f(t0 + dt, y + dt * k3, i)
    T[k] <- y + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4) }
  T }, numeric(length(grid))))
mfun <- function(i, t) stats::approx(grid, traj[i, ], pmin(t, max_time), rule = 2)$y
ev <- sim_event_times(n, function(i, t) log(1.3) + 0.3 * log(t) - 1.2 - 0.6 * log(60) +
                        0.6 * log(mfun(i, t)), max_time, cens_from = 0.8)
dl <- do.call(rbind, lapply(seq_len(n), function(i) {
  t <- seq(0, ev$time[i], by = 6 / 52); m <- mfun(i, t)
  data.frame(id = i, time = t, sld = m + rnorm(length(t), 0, 0.1 * m)) }))
ds <- data.frame(id = seq_len(n), time = ev$time, event = ev$event, arm = arm)
cat(sprintf("%d subjects, %.0f%% events, %.1f scans each; %d input rows\n", n,
            100 * mean(ds$event), nrow(dl) / n, nrow(inputs)))

# ---- fit -------------------------------------------------------------------------
section("Fit the user ODE")
m <- nl_marker(sld ~ ode, ode_file = ode_file, param_names = c("bsld", "kg", "emax"),
               inputs = inputs)
print(m)
fit <- jm_bayes(m, survival::Surv(time, event) ~ 1, dl, ds, id_var = "id", time_var = "time",
                baseline = "weibull", functional_forms = "log_value",
                chains = 2, warmup = 200, samples = 200, seed = 11,
                control = list(re_structure = "diagonal"))
compare(fit, c(beta_sld_bsld_0 = beta[1], beta_sld_kg_0 = beta[2], beta_sld_emax_0 = beta[3],
               sigma_e_sld = 0.1, alpha_sld_log_value = 0.6))
cat("solver failures at the saved draws:", unlist(fit$convergence$ode_failures_at_draws), "\n")
cat(sprintf("%.0f s; %.1f leapfrog steps per draw\n", fit$convergence$sampling_time_sec,
            fit$convergence$mean_num_steps))
look_at("the dose enters only through u (inputs); parameters default to the exp transform")
str(fit$convergence$nl_param_corr)
look_at("kg~emax: growth and kill trade off (the net rate is better identified than either),")
look_at("so their estimates tend to move together, as here")
look_at("a one-state model like this is 'evaluated numerically' rather than having no closed")
look_at("form (logistic-Emax is a Bernoulli equation); couple a second state for one that has none")
