# ==============================================================================
# 06  The absorbable rotation: on, off, centred
#
# jm_bayes() rotates the random effects so the ridge between the fixed
# effects and the subject means becomes an explicit block (the model and
# posterior are unchanged; only mixing changes). This recipe fits the same
# two-marker data three ways and compares the smallest fixed-effect ESS per
# second. Runtime: 3-4 min.
# ==============================================================================
library(jmjax)
h <- system.file("examples", "cookbook", "_helpers.R", package = "jmjax")
if (!nzchar(h)) h <- file.path("inst", "examples", "cookbook", "_helpers.R")   # source tree
source(h)
sim <- sim_two_markers(n = 200, seed = 6)
fit_with <- function(ctl) jm_bayes(list(y1 = y ~ time + age, y2 = y ~ time),
  survival::Surv(time, event) ~ 1, sim$data_long, sim$data_surv, id_var = "id",
  time_var = "time", marker_var = "marker", random_formula = ~ time, baseline = "weibull",
  chains = 2, warmup = 500, samples = 1000, seed = 6, control = ctl)

fits <- list(rotated = fit_with(list()),
             unrotated = fit_with(list(rotate_absorbable = FALSE)),
             centred = fit_with(list(center_absorbable = TRUE)))
section("Smallest ESS/s: fixed effects, associations; wall time")
print(round(t(sapply(fits, function(f) c(beta_ESS_s = ess_per_sec(f, "^beta_"),
                                         alpha_ESS_s = ess_per_sec(f, "^alpha_"),
                                         seconds = f$convergence$sampling_time_sec))), 2))
look_at("the rotated fits mix the fixed effects several times better; the estimates agree:")
print(round(sapply(fits, function(f) unlist(coef(f))[grep("^beta_", names(coef(f)))]), 3))
section("What was rotated")
str(fits$rotated$convergence$orthogonalize$rotation[c("construction", "k", "dense_block_size")])
look_at("k = the dimension of the absorbable subspace (here span{1, age} for y1 plus span{1} for y2)")
