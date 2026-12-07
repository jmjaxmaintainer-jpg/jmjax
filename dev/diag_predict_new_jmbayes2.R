# Why did dev/verify_predict_new_jmbayes2.R fail (56 of 60 pairs, max |diff|
# 0.058, all from subjects 138 and 161)? Refits both packages exactly as the
# acceptance script did (same data, seeds and settings) and, for the failing
# subjects and two that passed, predicts with:
#   jmjax     n_mh = 200 (the default) and 1000, two seeds each
#   JMbayes2  its defaults (n_samples = 200 posterior draws, n_mcmc = 55
#             Metropolis steps per draw) and n_samples = 2000, n_mcmc = 500,
#             two seeds each
# If JMbayes2 with more draws moves towards jmjax (or jmjax moves with more
# steps), Monte Carlo error explains the failure; if neither moves, the
# difference is in the models (priors) or in one sampler, and needs more work.
# The acceptance verdict stands as registered either way; this is diagnosis.
#
#   Rscript dev/diag_predict_new_jmbayes2.R      (about 15 minutes)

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

lme_fit <- lme(lSB ~ year, random = ~ year | id, data = train_l)
cox_fit <- coxph(Surv(years, status2) ~ drug, data = train_s)
set.seed(2026)
jmb <- jm(cox_fit, lme_fit, time_var = "year", n_iter = 6500L, n_burnin = 1500L, n_chains = 3L)
fit <- jm_fit(lSB ~ year, Surv(years, status2) ~ drug,
              data_long = train_l, data_surv = train_s,
              id_var = "id", time_var = "year", method = "spline-PH-mcmc",
              random_effects = "intercept_slope", random_formula = ~ year,
              control = list(knot_placement = "equal", n_interior_knots = 9L,
                             spline_order = 3L, spline_prior = "penalized",
                             num_warmup = 1000L, num_samples = 2000L,
                             num_chains = 2L, seed = 2026L))

uu <- t0 + c(1, 2, 3)
out <- list()
for (sid in intersect(c(138, 161, 51, 148), held)) {
  hist <- pbc2[pbc2$id == sid & pbc2$year <= t0, ]
  nd_b <- hist; nd_b$years <- t0; nd_b$status2 <- 0
  for (cfg in list(list(n_mh = 200L, seed = 1L), list(n_mh = 200L, seed = 2L),
                   list(n_mh = 1000L, seed = 1L), list(n_mh = 1000L, seed = 2L))) {
    set.seed(cfg$seed)
    p <- predict(fit, newdata = hist, process = "event", t_from = t0, times = uu, n_mh = cfg$n_mh)
    out[[length(out) + 1L]] <- data.frame(id = sid, package = "jmjax",
      setting = sprintf("n_mh %d, seed %d", cfg$n_mh, cfg$seed), time = p$time, S = p$estimate,
      lower = p$lower, upper = p$upper)
  }
  for (cfg in list(list(ns = 200L, nm = 55L, seed = 123L), list(ns = 200L, nm = 55L, seed = 7L),
                   list(ns = 2000L, nm = 500L, seed = 123L), list(ns = 2000L, nm = 500L, seed = 7L))) {
    p <- predict(jmb, newdata = nd_b, process = "event", times = uu,
                 n_samples = cfg$ns, n_mcmc = cfg$nm, seed = cfg$seed)
    keep <- p$times %in% uu
    out[[length(out) + 1L]] <- data.frame(id = sid, package = "JMbayes2",
      setting = sprintf("n_samples %d, n_mcmc %d, seed %d", cfg$ns, cfg$nm, cfg$seed),
      time = p$times[keep], S = 1 - p$pred[keep], lower = 1 - p$upp[keep], upper = 1 - p$low[keep])
  }
}
res <- do.call(rbind, out)
res <- res[order(res$id, res$time, res$package, res$setting), ]
print(res, digits = 3, row.names = FALSE)
utils::write.csv(res, "dev/diag_predict_new_jmbayes2.csv", row.names = FALSE)
