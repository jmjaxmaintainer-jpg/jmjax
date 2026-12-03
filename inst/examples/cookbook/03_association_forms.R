# ==============================================================================
# 03  Association structures: value, delta, area, area_avg
#
# Simulated data with a known value association (alpha = 0.5). The hazard
# can also depend on delta(y) = m(t) - m(0), the cumulative area(y) or its
# time average area_avg(y) (JMbayes2's area()). Each term adds its own
# alpha_<form>. Runtime: about 1 min.
# ==============================================================================
library(jmjax)
h <- system.file("examples", "cookbook", "_helpers.R", package = "jmjax")
if (!nzchar(h)) h <- file.path("inst", "examples", "cookbook", "_helpers.R")   # source tree
source(h)
sim <- sim_linear(n = 250, seed = 3)
str(sim$truth)

section("MLE (Weibull): value + delta")
f1 <- jm_mle(y ~ time, survival::Surv(time, event) ~ 1, sim$data_long, sim$data_surv,
             id_var = "id", time_var = "time", baseline = "weibull",
             random_effects = "intercept_slope", random_formula = ~ time,
             functional_forms = ~ value(y) + delta(y))
e1 <- unlist(coef(f1)); print(e1[grep("^alpha", names(e1))])
look_at("alpha_value near 0.5 and alpha_delta near 0 (the truth has no delta term)")

section("Bayes (Weibull): value + area_avg, with a survival covariate")
f2 <- jm_bayes(y ~ time + age, survival::Surv(time, event) ~ trt, sim$data_long, sim$data_surv,
               id_var = "id", time_var = "time", baseline = "weibull",
               random_formula = ~ time, functional_forms = ~ value(y) + area_avg(y),
               chains = 2, warmup = 400, samples = 400, seed = 3)
print(summary(f2))
look_at("alpha_value near 0.5, alpha_area_avg near 0, the trt effect near -0.4")

section("Notes")
cat("  * area(y) is the raw integral from 0 to t; area_avg(y) = area(y) / t.\n",
    " * With a spline baseline and a random intercept only, delta(y) is not identifiable\n",
    "   (it is a deterministic function of t); jmjax stops with an explanation.\n", sep = "")
