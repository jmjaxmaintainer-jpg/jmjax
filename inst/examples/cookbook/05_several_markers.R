# ==============================================================================
# 05  Several longitudinal markers
#
# Two markers observed at different times, with random effects correlated
# across markers, each with its own fixed effects, residual SD and
# association. Data as one long frame with a marker column, or as a named
# list of frames (the same fit). Multi-marker predict(). Runtime: 2-3 min.
# ==============================================================================
library(jmjax)
h <- system.file("examples", "cookbook", "_helpers.R", package = "jmjax")
if (!nzchar(h)) h <- file.path("inst", "examples", "cookbook", "_helpers.R")   # source tree
source(h)
sim <- sim_two_markers(n = 200, seed = 5)

section("Two markers, full random-effects covariance (default)")
fit <- jm_bayes(list(y1 = y ~ time + age, y2 = y ~ time), survival::Surv(time, event) ~ 1,
                data_long = sim$data_long, data_surv = sim$data_surv,
                id_var = "id", time_var = "time", marker_var = "marker",
                random_formula = ~ time, baseline = "weibull",
                chains = 2, warmup = 400, samples = 400, seed = 5)
print(summary(fit))
print(VarCorr(fit))
cat("truth alpha:", sim$truth$alpha, " truth SDs:", sim$truth$sd_b, "\n")
look_at("alpha_y1 near 0.5, alpha_y2 near -0.4; the 4 x 4 correlation includes cross-marker terms")

section("The same data as a named list; markers independent (block-diagonal covariance)")
fit_b <- jm_bayes(list(y1 = y ~ time + age, y2 = y ~ time), survival::Surv(time, event) ~ 1,
                  data_long = sim$data_list, data_surv = sim$data_surv,
                  id_var = "id", time_var = "time",
                  random_formula = list(y1 = ~ time, y2 = ~ time), baseline = "weibull",
                  chains = 2, warmup = 400, samples = 400, seed = 5,
                  control = list(re_structure = "block"))
print(round(VarCorr(fit_b)$corr, 2))
look_at("cross-marker correlations fixed at 0 under re_structure = 'block'")

section("Predictions: one subject's y2 trajectory, and survival")
nd <- sim$data_long[sim$data_long$id == sim$data_surv$id[sim$data_surv$event == 0][1], ]
print(head(predict(fit, newdata = nd, process = "longitudinal", markers = "y2")))
print(head(predict(fit, newdata = nd, process = "event")))
look_at("the trajectory rows carry a 'marker' column; event predictions use every marker's alpha")
