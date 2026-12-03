# ==============================================================================
# 07  A nonlinear marker: Stein-Fojo tumor size with overall survival
#
# nl_marker() describes a trajectory that is nonlinear in a few subject
# parameters, each linear in covariates (and a random effect) on its model
# scale: here log bsld, log ks, log kg with arm effects on ks and kg. The
# hazard is linked to log m(t). Compared against the simulation truth.
# Runtime: 1-2 min.
# ==============================================================================
library(jmjax)
h <- system.file("examples", "cookbook", "_helpers.R", package = "jmjax")
if (!nzchar(h)) h <- file.path("inst", "examples", "cookbook", "_helpers.R")   # source tree
source(h)
sim <- sim_tumor_os(n = 250, seed = 7)
m <- nl_marker(sld ~ sf, params = list(ks = ~ arm, kg = ~ arm), error = "proportional")
print(m)

fit <- jm_bayes(m, survival::Surv(time, event) ~ arm, sim$data_long, sim$data_surv,
                id_var = "id", time_var = "time", baseline = "weibull",
                functional_forms = "log_value", chains = 2, warmup = 400, samples = 400,
                seed = 7, control = list(re_structure = "diagonal"))
section("Estimates against the truth")
compare(fit, sim$truth)
look_at("|z| mostly below 2; beta_sld_ks_1 / kg_1 are the arm effects on log ks / log kg")
section("Diagnostics specific to nonlinear markers")
str(fit$convergence$nl_param_corr)
look_at("ks~kg: the posterior correlation of each subject's log ks and log kg (the s-g ridge)")
str(fit$convergence$init[c("used", "dispersed", "neg_log_density")])
look_at("chains start dispersed around the posterior mode (Laplace draws)")
str(fit$convergence$orthogonalize$rotation[c("construction", "k")])
look_at("parameter-level construction, k = 2: span{1, arm}")
