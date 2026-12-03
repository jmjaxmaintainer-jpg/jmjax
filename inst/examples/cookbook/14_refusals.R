# ==============================================================================
# 14  What jmjax refuses, and the messages it gives
#
# Each call below is expected to stop with an explanation (none fits a
# model to completion). Runtime: well under a minute.
# ==============================================================================
library(jmjax)
h <- system.file("examples", "cookbook", "_helpers.R", package = "jmjax")
if (!nzchar(h)) h <- file.path("inst", "examples", "cookbook", "_helpers.R")   # source tree
source(h)
sim <- sim_tumor_os(n = 30, seed = 14)
lin <- sim_linear(n = 30, seed = 14)
expect_refusal <- function(label, expr) {
  msg <- tryCatch({ force(expr); NA_character_ }, error = function(e) conditionMessage(e))
  cat(sprintf("\n* %s\n  %s\n", label, if (is.na(msg)) "!! NOT refused" else msg))
}
quick <- list(num_warmup = 5, num_samples = 5, num_chains = 1, init = "median")

expect_refusal("jm_mle() with a nonlinear marker",
  jm_mle(nl_marker(sld ~ sf), survival::Surv(time, event) ~ 1, sim$data_long, sim$data_surv,
         id_var = "id", time_var = "time"))
expect_refusal("jm_mle() with three random effects",
  jm_mle(y ~ time + I(time^2), survival::Surv(time, event) ~ 1, lin$data_long, lin$data_surv,
         id_var = "id", time_var = "time", random_formula = ~ time + I(time^2)))
expect_refusal("a time-varying covariate in a nonlinear marker's parameter model", {
  dl <- sim$data_long; dl$dose <- dl$time > 1
  jm_bayes(nl_marker(sld ~ sf, params = list(kg = ~ dose)), survival::Surv(time, event) ~ 1,
           dl, sim$data_surv[, c("id", "time", "event")], id_var = "id", time_var = "time",
           baseline = "weibull", control = quick) })
expect_refusal("time to growth with exponential decay",
  jm_bayes(nl_marker(sld ~ expdecay), survival::Surv(time, event) ~ 1, sim$data_long, sim$data_surv,
           id_var = "id", time_var = "time", baseline = "weibull", functional_forms = "ttg",
           control = quick))
expect_refusal("a formula as a nonlinear marker's functional_forms",
  jm_bayes(nl_marker(sld ~ sf), survival::Surv(time, event) ~ 1, sim$data_long, sim$data_surv,
           id_var = "id", time_var = "time", baseline = "weibull",
           functional_forms = ~ value(sld), control = quick))
expect_refusal("negative times for a nonlinear marker", {
  dl <- sim$data_long; dl$time <- dl$time - 0.1
  jm_bayes(nl_marker(sld ~ sf), survival::Surv(time, event) ~ 1, dl, sim$data_surv,
           id_var = "id", time_var = "time", baseline = "weibull", control = quick) })
expect_refusal("predict() on a fit with a nonlinear marker", {
  f <- jm_bayes(nl_marker(sld ~ sf), survival::Surv(time, event) ~ 1, sim$data_long,
                sim$data_surv, id_var = "id", time_var = "time", baseline = "weibull",
                control = quick)
  predict(f) })
expect_refusal("an unknown trajectory", nl_marker(sld ~ gompertz))
expect_refusal("a user ODE without its file", nl_marker(sld ~ ode, param_names = c("a", "b")))
look_at("every line should show a message, none '!! NOT refused'")
