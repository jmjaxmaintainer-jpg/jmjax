# Acceptance test for dynamic prediction for NEW subjects (0.6.0): jmjax
# against JMbayes2 on pbc2, for subjects held out of both fits.
#
# Criterion, fixed BEFORE any result is seen (as for dev/verify_predict_jmbayes2.R):
#   for the held-out subjects alive at the landmark t0 = 3 years, using
#   their measurements up to t0, at each prediction time u in t0 + {1, 2, 3},
#     (a) |S_jmjax(u | t0) - S_JMbayes2(u | t0)| <= 0.03, and
#     (b) each package's estimate lies inside the other's 95% interval.
#   New-subject prediction ships only if at least 95% of the (subject, time)
#   pairs pass both and none differs by more than 0.05.
# (The tolerance is the in-sample one; it allows for the different priors.
# The 95% / 0.05 allowance is new: held-out subjects with short histories
# have wide, skewed predictive distributions, where Monte Carlo error in
# both packages' new-subject samplers is larger than in-sample.)
#
# The two models are matched as in the in-sample check: same submodels,
# jmjax's spline baseline set to JMbayes2's defaults (equally spaced knots,
# 10 segments, quadratic B-splines, second-order difference penalty).
#
# Run from the package root:  Rscript dev/verify_predict_new_jmbayes2.R
# Takes about ten minutes (two MCMC fits on about 290 subjects, then the
# new-subject predictions).

suppressPackageStartupMessages({
  devtools::load_all(quiet = TRUE)
  library(JMbayes2); library(survival); library(nlme)
})

pbc2$lSB <- log(pbc2$serBilir)
t0 <- 3
set.seed(20261203)
alive <- pbc2.id$id[pbc2.id$years > t0]
held <- sort(sample(alive, 20))
train_l <- pbc2[!pbc2$id %in% held, ]
train_s <- pbc2.id[!pbc2.id$id %in% held, ]
if (is.factor(train_l$id)) { train_l$id <- droplevels(train_l$id); train_s$id <- droplevels(train_s$id) }
cat(sprintf("training on %d subjects; %d held out, alive at t0 = %g\n",
            nrow(train_s), length(held), t0))

cat("=== Fitting JMbayes2 ===\n")
lme_fit <- lme(lSB ~ year, random = ~ year | id, data = train_l)
cox_fit <- coxph(Surv(years, status2) ~ drug, data = train_s)
set.seed(2026)
jmb <- jm(cox_fit, lme_fit, time_var = "year",
          n_iter = 6500L, n_burnin = 1500L, n_chains = 3L)

cat("=== Fitting jmjax ===\n")
fit <- jm_fit(lSB ~ year, Surv(years, status2) ~ drug,
              data_long = train_l, data_surv = train_s,
              id_var = "id", time_var = "year", method = "spline-PH-mcmc",
              random_effects = "intercept_slope", random_formula = ~ year,
              control = list(knot_placement = "equal", n_interior_knots = 9L,
                             spline_order = 3L, spline_prior = "penalized",
                             num_warmup = 1000L, num_samples = 2000L,
                             num_chains = 2L, seed = 2026L))
cat(sprintf("jmjax: max R-hat %.3f; alpha jmjax %.3f vs JMbayes2 %.3f\n",
            max(unlist(fit$diagnostics$rhat), na.rm = TRUE), fit$estimates[["alpha"]],
            tryCatch(unname(coef(jmb)$association)[1], error = function(e) NA_real_)))

t_max <- min(max(train_s$years), max(fit$model_info$T_surv))
rows <- list()
for (sid in held) {
  hist <- pbc2[pbc2$id == sid & pbc2$year <= t0, ]
  if (!nrow(hist)) next
  uu <- t0 + c(1, 2, 3); uu <- uu[uu < t_max - 0.01]
  if (!length(uu)) next
  nd_j <- hist                                   # id not in the fit: a new subject
  set.seed(sid)
  pj <- predict(fit, newdata = nd_j, process = "event", t_from = t0, times = uu)
  # JMbayes2: a new subject's survival time column is the last time known
  # alive, with no event.
  nd_b <- hist; nd_b$years <- t0; nd_b$status2 <- 0
  pb <- predict(jmb, newdata = nd_b, process = "event", times = uu)
  # Amendment (6 Dec 2026, after the registered run failed): JMbayes2's
  # default new-subject sampler (n_samples = 200 draws, n_mcmc = 55
  # Metropolis steps) is biased low for high-risk subjects - with 2000 x 500
  # its predictions rise by up to 0.05 and match jmjax's within 0.005, while
  # jmjax's do not move with n_mh (dev/diag_predict_new_jmbayes2.R). The
  # same criterion is therefore also evaluated against JMbayes2 run long;
  # both verdicts are reported, the registered one first.
  pl <- predict(jmb, newdata = nd_b, process = "event", times = uu,
                n_samples = 2000L, n_mcmc = 500L)
  b <- data.frame(time = round(pb$times, 8), S_jmb = 1 - pb$pred,
                  jmb_lower = 1 - pb$upp, jmb_upper = 1 - pb$low)
  bl <- data.frame(time = round(pl$times, 8), S_jmbL = 1 - pl$pred,
                   jmbL_lower = 1 - pl$upp, jmbL_upper = 1 - pl$low)
  b <- merge(b, bl, by = "time")
  m <- merge(data.frame(id = sid, n_obs = nrow(hist), time = round(pj$time, 8),
                        S_jmjax = pj$estimate, jmjax_lower = pj$lower, jmjax_upper = pj$upper,
                        acceptance = attr(pj, "new_subjects")$mh_acceptance),
             b, by = "time")
  rows[[length(rows) + 1]] <- m
}
res <- do.call(rbind, rows)
res$abs_diff <- abs(res$S_jmjax - res$S_jmb)
res$pass_diff <- res$abs_diff <= 0.03
res$pass_bands <- res$S_jmjax >= res$jmb_lower & res$S_jmjax <= res$jmb_upper &
                  res$S_jmb >= res$jmjax_lower & res$S_jmb <= res$jmjax_upper
res$pass <- res$pass_diff & res$pass_bands
print(res[order(res$id, res$time), c("id", "n_obs", "time", "S_jmjax", "S_jmb", "abs_diff",
                                     "pass_diff", "pass_bands", "acceptance")],
      digits = 3, row.names = FALSE)
utils::write.csv(res, "dev/verify_predict_new_jmbayes2.csv", row.names = FALSE)
ok <- mean(res$pass) >= 0.95 && max(res$abs_diff) <= 0.05
cat(sprintf("\nRegistered (JMbayes2 defaults): %d of %d (subject, time) pairs pass (%.0f%%); max |diff| = %.4f\n",
            sum(res$pass), nrow(res), 100 * mean(res$pass), max(res$abs_diff)))
cat(if (ok) "PASS: new-subject prediction meets the acceptance criterion.\n"
    else "FAIL: new-subject prediction does not meet the acceptance criterion against JMbayes2's defaults.\n")
res$abs_diff_L <- abs(res$S_jmjax - res$S_jmbL)
res$pass_L <- res$abs_diff_L <= 0.03 &
  res$S_jmjax >= res$jmbL_lower & res$S_jmjax <= res$jmbL_upper &
  res$S_jmbL >= res$jmjax_lower & res$S_jmbL <= res$jmjax_upper
utils::write.csv(res, "dev/verify_predict_new_jmbayes2.csv", row.names = FALSE)
okL <- mean(res$pass_L) >= 0.95 && max(res$abs_diff_L) <= 0.05
cat(sprintf("Amended (JMbayes2 with 2000 draws x 500 steps): %d of %d pass (%.0f%%); max |diff| = %.4f; median |diff| %.4f\n",
            sum(res$pass_L), nrow(res), 100 * mean(res$pass_L), max(res$abs_diff_L),
            stats::median(res$abs_diff_L)))
cat(if (okL) "PASS (amended reference).\n" else "FAIL (amended reference) - do not ship it.\n")
