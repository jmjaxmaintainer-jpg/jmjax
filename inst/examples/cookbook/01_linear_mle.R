# ==============================================================================
# 01  One linear marker, maximum likelihood (jm_mle)
#
# The classic joint model on the pbc2 data (package JM): log serum bilirubin
# with a random intercept and slope, a Weibull or spline baseline hazard,
# the drug as a survival covariate. Fast (seconds), gives AIC/BIC, but no
# subject-level random effects (use jm_bayes() for those, recipe 02).
# Runtime: about 30 s.
# ==============================================================================
library(jmjax)
h <- system.file("examples", "cookbook", "_helpers.R", package = "jmjax")
if (!nzchar(h)) h <- file.path("inst", "examples", "cookbook", "_helpers.R")   # source tree
source(h)
need_pkg("JM")
data("pbc2", "pbc2.id", package = "JM")
pbc2$log_bili <- log(pbc2$serBilir)

section("Weibull baseline, random intercept and slope")
fit_w <- jm_mle(log_bili ~ year, survival::Surv(years, status2) ~ drug,
                data_long = pbc2, data_surv = pbc2.id, id_var = "id", time_var = "year",
                baseline = "weibull", random_effects = "intercept_slope",
                random_formula = ~ year)
print(fit_w)
print(confint(fit_w))
cat("AIC", AIC(fit_w), " BIC", BIC(fit_w), "\n")
look_at("alpha (association of the current log bilirubin with the hazard), about 1.2-1.3 in JM")

section("Spline baseline (B-spline on the log hazard), random intercept")
fit_s <- jm_mle(log_bili ~ year, survival::Surv(years, status2) ~ drug,
                data_long = pbc2, data_surv = pbc2.id, id_var = "id", time_var = "year",
                baseline = "spline", random_effects = "intercept",
                control = list(n_interior_knots = 5, knot_placement = "quantile"))
print(summary(fit_s))
look_at("the spline coefficients W0, W1, ... replace log_lambda0 and shape")
section("Weibull against spline, like for like (random intercept in both)")
fit_w1 <- jm_mle(log_bili ~ year, survival::Surv(years, status2) ~ drug,
                 data_long = pbc2, data_surv = pbc2.id, id_var = "id", time_var = "year",
                 baseline = "weibull", random_effects = "intercept")
print(c(weibull = AIC(fit_w1), spline = AIC(fit_s)))
look_at("compare AICs only between fits with the same random effects: the random slope")
look_at("(fit_w) changes the longitudinal likelihood far more than the baseline does")

section("Try next")
cat("  * baseline = 'spline' with knot_placement = 'equal' (JMbayes2's scheme)\n",
    " * control = list(em_warm_start = TRUE) for a short EM phase before BFGS\n",
    " * vcov(fit_w), coef(fit_w), nobs(fit_w)\n", sep = "")
