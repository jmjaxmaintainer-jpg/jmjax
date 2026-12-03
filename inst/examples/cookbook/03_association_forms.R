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
sim <- sim_linear(n = 400, seed = 3)
str(sim$truth)

section("MLE (Weibull): value + delta")
f1 <- jm_mle(y ~ time, survival::Surv(time, event) ~ 1, sim$data_long, sim$data_surv,
             id_var = "id", time_var = "time", baseline = "weibull",
             random_effects = "intercept_slope", random_formula = ~ time,
             functional_forms = ~ value(y) + delta(y))
a1 <- grep("^alpha", names(coef(f1)), value = TRUE)
print(round(cbind(estimate = coef(f1)[a1], se = unlist(f1$se[a1])), 3))
look_at("alpha_value near 0.5 and alpha_delta near 0 (the truth has no delta term), within ~2 SE")

section("Bayes (Weibull): value + area_avg, with a survival covariate")
f2 <- jm_bayes(y ~ time + age, survival::Surv(time, event) ~ trt, sim$data_long, sim$data_surv,
               id_var = "id", time_var = "time", baseline = "weibull",
               random_formula = ~ time, functional_forms = ~ value(y) + area_avg(y),
               chains = 2, warmup = 400, samples = 400, seed = 3)
print(summary(f2))
ps <- f2$posterior_samples
if (all(c("alpha_value", "alpha_area_avg") %in% names(ps)))
  cat(sprintf("posterior correlation of alpha_value and alpha_area_avg: %.2f\n",
              stats::cor(unlist(ps$alpha_value), unlist(ps$alpha_area_avg))))
look_at("with linear trajectories m(t) and its running average move together, so the two")
look_at("alphas are strongly negatively correlated and only their combination is well")
look_at("determined: the truth (0.5, 0) can sit at the edge of each interval. gamma_0 (trt) near -0.4")

section("Notes")
cat("  * area(y) is the raw integral from 0 to t; area_avg(y) = area(y) / t.\n",
    " * With a spline baseline and a random intercept only, delta(y) is not identifiable\n",
    "   (it is a deterministic function of t); jmjax stops with an explanation.\n", sep = "")
