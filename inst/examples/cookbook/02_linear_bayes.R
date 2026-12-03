# ==============================================================================
# 02  One linear marker, Bayesian (jm_bayes): summaries, random effects,
#     predictions
#
# The pbc2 model of recipe 01 by NUTS. Shows summary() with R-hat and ESS,
# VarCorr(), ranef(), and subject-level predictions of the marker and of
# conditional survival. Runtime: 1-2 min.
# ==============================================================================
library(jmjax)
h <- system.file("examples", "cookbook", "_helpers.R", package = "jmjax")
if (!nzchar(h)) h <- file.path("inst", "examples", "cookbook", "_helpers.R")   # source tree
source(h)
need_pkg("JM")
data("pbc2", "pbc2.id", package = "JM")
pbc2$log_bili <- log(pbc2$serBilir)

section("Spline baseline (default), random intercept and slope")
fit <- jm_bayes(log_bili ~ year, survival::Surv(years, status2) ~ drug,
                data_long = pbc2, data_surv = pbc2.id, id_var = "id", time_var = "year",
                random_effects = "intercept_slope", random_formula = ~ year,
                chains = 2, warmup = 500, samples = 500, seed = 1)
print(summary(fit))
look_at("R-hat near 1 and ESS in the hundreds for every row; alpha close to recipe 01's")
print(VarCorr(fit))
print(head(ranef(fit)))

section("Predictions for one subject censored before year 8")
id_c <- pbc2.id$id[pbc2.id$status2 == 0 & pbc2.id$years < 8][1]
nd <- pbc2[pbc2$id == id_c, ]
traj <- predict(fit, newdata = nd, process = "longitudinal")
print(head(traj)); print(tail(traj, 3))
surv <- predict(fit, newdata = nd, process = "event", times = seq(max(nd$years), 10, by = 0.5))
print(surv)
look_at("trajectory = posterior mean of the marker (no measurement error) with 95%% intervals;")
look_at("event = P(T > u | T > follow-up), starting at 1 and falling with u")

section("The same model with a Weibull baseline")
fit_w <- jm_bayes(log_bili ~ year, survival::Surv(years, status2) ~ drug,
                  data_long = pbc2, data_surv = pbc2.id, id_var = "id", time_var = "year",
                  baseline = "weibull", random_effects = "intercept_slope",
                  random_formula = ~ year, chains = 2, warmup = 500, samples = 500, seed = 1)
alpha_of <- function(f) { e <- unlist(coef(f)); e[grep("^alpha", names(e))] }
print(round(rbind(spline = alpha_of(fit), weibull = alpha_of(fit_w)), 3))

section("Try next")
cat("  * control = list(spline_prior = 'penalized') (JMbayes2's random-walk prior)\n",
    " * predict(fit, process = 'event', return_draws = TRUE) for per-draw curves\n",
    " * plot traj$estimate against traj$time with the observed nd$log_bili\n", sep = "")
