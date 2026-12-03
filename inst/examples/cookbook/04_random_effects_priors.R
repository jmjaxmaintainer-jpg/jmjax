# ==============================================================================
# 04  More random effects, spline bases, and priors
#
# jm_bayes() takes any number of random effects through random_formula
# (jm_mle() at most two). Shows a random quadratic (q = 3), a natural-spline
# random trajectory, and overriding the priors. Runtime: 2-3 min.
# ==============================================================================
library(jmjax)
h <- system.file("examples", "cookbook", "_helpers.R", package = "jmjax")
if (!nzchar(h)) h <- file.path("inst", "examples", "cookbook", "_helpers.R")   # source tree
source(h)
sim <- sim_linear(n = 200, seed = 4, quadratic = TRUE)

section("Random intercept, slope and quadratic (q = 3)")
f3 <- jm_bayes(y ~ time + I(time^2) + age, survival::Surv(time, event) ~ trt,
               sim$data_long, sim$data_surv, id_var = "id", time_var = "time",
               baseline = "weibull", random_formula = ~ time + I(time^2),
               chains = 2, warmup = 400, samples = 400, seed = 4)
print(VarCorr(f3))
cat("truth SDs:", sim$truth$sd_b, " corr(intercept, slope):", sim$truth$corr01, "\n")
look_at("three SDs named after the random_formula columns, a 3 x 3 correlation (LKJ prior)")
print(f3$convergence$orthogonalize$rotation[c("applied", "k")])

section("A natural-spline random trajectory")
fns <- jm_bayes(y ~ splines::ns(time, 2) + age, survival::Surv(time, event) ~ trt,
                sim$data_long, sim$data_surv, id_var = "id", time_var = "time",
                baseline = "weibull", random_formula = ~ splines::ns(time, 2),
                chains = 2, warmup = 300, samples = 300, seed = 4)
print(VarCorr(fns))
look_at("the spline knots are chosen on the longitudinal data and reused at the event times")

section("Overriding the fixed-effect prior (here deliberately tight, to see it act)")
fp <- jm_bayes(y ~ time, survival::Surv(time, event) ~ trt, sim$data_long, sim$data_surv,
               id_var = "id", time_var = "time", baseline = "weibull",
               random_formula = ~ time, chains = 2, warmup = 300, samples = 300, seed = 4,
               control = list(beta_prior_mean = c(2, 0.3), beta_prior_sd = c(0.01, 0.01)))
ep <- unlist(coef(fp)); print(ep[grep("^beta", names(ep))])
look_at("the intercept pulled to the prior mean 2 (truth 1): user priors win over the")
look_at("empirical-Bayes defaults; control$prior_set = 'legacy' gives jmjax's older priors")
