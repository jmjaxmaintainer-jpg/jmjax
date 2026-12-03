# ==============================================================================
# 10  ODE markers: the built-in models
#
# Trajectories defined by an ODE, solved with diffrax for every subject at
# each log-density evaluation (observation times, event time and quadrature
# nodes in one solve). Needs the diffrax pins of jmjax_setup().
#   * claret: dy/dt = kg y - kd exp(-lambda t) y (Claret tumor growth inhibition)
#   * sf_ode: Stein-Fojo written as an ODE - the same model as sf, to check
#     the solver and measure its cost
#   * cumhaz = "ode": the cumulative hazard as an extra ODE state
# Runtime: 6-10 min (each ODE fit solves every subject's ODE at every
# gradient; recipe 07's closed-form fit takes seconds).
# ==============================================================================
library(jmjax)
h <- system.file("examples", "cookbook", "_helpers.R", package = "jmjax")
if (!nzchar(h)) h <- file.path("inst", "examples", "cookbook", "_helpers.R")   # source tree
source(h)
section("Claret model, random effects on bsld, kg, kd; lambda without a random effect")
sim <- sim_claret_os(n = 60, seed = 10)
fit <- jm_bayes(nl_marker(sld ~ claret, params = list(kd = ~ arm), random = c("bsld", "kg", "kd")),
                survival::Surv(time, event) ~ arm, sim$data_long, sim$data_surv,
                id_var = "id", time_var = "time", baseline = "weibull",
                functional_forms = "log_value", chains = 2, warmup = 200, samples = 200, seed = 10,
                control = list(re_structure = "diagonal"))
compare(fit, sim$truth)
cat("solver failures at the saved draws:", unlist(fit$convergence$ode_failures_at_draws), "\n")
look_at("the trajectory parameters are well determined; with 60 subjects the survival side")
look_at("(alpha, shape, log_lambda0) is not: wide intervals there are expected, not a solver issue")

section("sf (closed form) against sf_ode (the same model through the solver)")
s2 <- sim_tumor_os(n = 60, seed = 11)
run <- function(kind, ...) jm_bayes(nl_marker(stats::as.formula(paste("sld ~", kind)),
    params = list(ks = ~ arm, kg = ~ arm)), survival::Surv(time, event) ~ arm,
  s2$data_long, s2$data_surv, id_var = "id", time_var = "time", baseline = "weibull",
  functional_forms = "log_value", chains = 2, warmup = 200, samples = 200, seed = 11,
  control = list(re_structure = "diagonal", ...))
f_cf <- run("sf"); f_od <- run("sf_ode")
e1 <- unlist(coef(f_cf)); e2 <- unlist(coef(f_od))
print(round(cbind(closed_form = e1, ode = e2[names(e1)]), 3)[grep("^beta|^alpha|^sigma_e", names(e1)), ])
cat(sprintf("seconds: closed form %.1f, ODE %.1f\n", f_cf$convergence$sampling_time_sec,
            f_od$convergence$sampling_time_sec))
look_at("the same posterior up to Monte Carlo error; the ratio of the times is the price of the solver")

section("Solver settings and the cumulative hazard as an ODE state")
f_ch <- run("sf_ode", cumhaz = "ode")
e3 <- unlist(coef(f_ch))
print(round(cbind(quadrature = e2, ode_state = e3[names(e2)]), 3)[grep("^alpha|^shape|^log_lambda", names(e2)), ])
look_at("cumhaz = 'ode' needs one ODE marker and a Weibull baseline; quadrature stays the default")
cat("  other controls: ode_rtol / ode_atol (defaults 1e-6 / 1e-8), ode_solver = 'kvaerno5'\n",
    "  (stiff systems), ode_max_steps (default 4096)\n", sep = "")
