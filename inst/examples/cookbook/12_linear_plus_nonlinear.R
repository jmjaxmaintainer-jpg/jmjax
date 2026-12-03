# ==============================================================================
# 12  A linear and a nonlinear marker in one model
#
# Tumor size (Stein-Fojo) and a lab value (linear mixed model) share one
# survival model, with their random effects correlated across markers.
# The rotation uses one basis: the union of the lab marker's (time-grid)
# construction and the tumor marker's parameter-level one. Runtime: 2-3 min.
# ==============================================================================
library(jmjax)
h <- system.file("examples", "cookbook", "_helpers.R", package = "jmjax")
if (!nzchar(h)) h <- file.path("inst", "examples", "cookbook", "_helpers.R")   # source tree
source(h)
sim <- sim_tumor_os(n = 120, seed = 12)
set.seed(12)
age <- rnorm(nrow(sim$data_surv)); sim$data_surv$age <- age
lab <- sim$data_long[sim$data_long$time <= 1.5, c("id", "time")]
u <- rnorm(nrow(sim$data_surv), 0, 0.5)
lab$y <- 1 + 0.5 * lab$time + 0.3 * age[lab$id] + u[lab$id] + rnorm(nrow(lab), 0, 0.3)
lab$age <- age[lab$id]

fit <- jm_bayes(list(sld = nl_marker(sld ~ sf, params = list(ks = ~ arm, kg = ~ arm)),
                     lab = y ~ time + age),
                survival::Surv(time, event) ~ arm,
                data_long = list(sld = sim$data_long, lab = lab), data_surv = sim$data_surv,
                id_var = "id", time_var = "time", baseline = "weibull",
                random_formula = list(lab = ~ 1),
                functional_forms = list(sld = "log_value", lab = ~ value(y)),
                chains = 2, warmup = 500, samples = 750, seed = 12)
print(summary(fit))
str(fit$convergence$orthogonalize$rotation[c("construction", "k")])
look_at("construction 'joint_multi_marker+parameter_level'; k = 3 = dim span{1, arm, age}")
look_at("alpha_lab near 0 (the lab value does not affect survival in this simulation)")
look_at("the cross-marker correlations mix slowest (lowest ESS): for real use run longer chains")
print(round(VarCorr(fit)$corr, 2))
