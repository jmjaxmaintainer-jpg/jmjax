# ==============================================================================
# 08  Nonlinear markers: trajectories, error models, associations
#
# The same data fitted with other trajectories (generalized Stein-Fojo,
# exponential decay), other observation models, and other links to the
# hazard. Short chains: these are to see the options run and what they
# report, not for inference. Runtime: 4-6 min.
# ==============================================================================
library(jmjax)
h <- system.file("examples", "cookbook", "_helpers.R", package = "jmjax")
if (!nzchar(h)) h <- file.path("inst", "examples", "cookbook", "_helpers.R")   # source tree
source(h)
sim <- sim_tumor_os(n = 120, seed = 8, model = "gsf")
fit_nl <- function(marker, forms = "value", ...) jm_bayes(marker, survival::Surv(time, event) ~ arm,
  sim$data_long, sim$data_surv, id_var = "id", time_var = "time", baseline = "weibull",
  functional_forms = forms, chains = 2, warmup = 250, samples = 250, seed = 8,
  control = list(re_structure = "diagonal", ...))
alpha_rows <- function(f) { e <- unlist(coef(f)); round(e[grep("^alpha|^sigma_e|^sigma_p", names(e))], 3) }

section("Trajectories: gsf (true here), sf, expdecay")
f_gsf <- fit_nl(nl_marker(sld ~ gsf, params = list(ks = ~ arm, kg = ~ arm)), "log_value")
compare(f_gsf, sim$truth)
look_at("phi on the logit scale (beta_sld_phi_0; truth qlogis(0.3) = -0.85)")
f_sf <- fit_nl(nl_marker(sld ~ sf, params = list(ks = ~ arm, kg = ~ arm)), "log_value")
f_ed <- fit_nl(nl_marker(sld ~ expdecay, params = list(ks = ~ arm)), "log_value")
print(rbind(gsf = alpha_rows(f_gsf), sf = alpha_rows(f_sf), expdecay = alpha_rows(f_ed)))
look_at("misspecified trajectories (expdecay cannot regrow) inflate the residual SD")

section("Observation models: proportional (default), additive, combined, log")
for (err in c("additive", "combined", "log")) {
  f <- fit_nl(nl_marker(sld ~ gsf, params = list(ks = ~ arm, kg = ~ arm), error = err), "log_value")
  cat(err, ": "); print(alpha_rows(f))
}
look_at("combined adds sigma_p_sld (proportional part) to sigma_e_sld (additive part)")

section("Associations: value, log_value + slope, time to growth, a parameter")
f_a <- fit_nl(nl_marker(sld ~ gsf, params = list(ks = ~ arm, kg = ~ arm)), c("log_value", "slope"))
print(alpha_rows(f_a))
f_t <- fit_nl(nl_marker(sld ~ gsf, params = list(ks = ~ arm, kg = ~ arm)), "ttg")
print(alpha_rows(f_t))
f_k <- fit_nl(nl_marker(sld ~ gsf, params = list(ks = ~ arm, kg = ~ arm)), c("log_value", "kg"))
print(alpha_rows(f_k))
look_at("each form adds alpha_sld_<form>; a parameter name (kg) links log kg itself, time-constant")

section("Random effects on a subset of the parameters, other transforms")
f_r <- fit_nl(nl_marker(sld ~ gsf, params = list(ks = ~ arm, kg = ~ arm),
                        random = c("bsld", "kg")), "log_value")
print(f_r$convergence$orthogonalize$rotation[c("k")])
look_at("no random effect on ks or phi: their covariates are not absorbable")
