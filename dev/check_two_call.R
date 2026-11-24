# ==============================================================================
# dev/check_two_call.R - does the two-call accounting (control$count_warmup_steps:
# warm-up, then sampling, as two calls) leave the sampler unchanged?
# Fits one replicate of the M2 benchmark twice with the same seed - the single
# run and the two-call run - and compares the adapted step sizes, the inverse
# mass matrices and the draws. Expected: identical (same RNG stream); if not
# identical, they must at least agree within MCSE.
#
#   JMJAX_NUM_DEVICES=4 Rscript dev/check_two_call.R 2>&1 | tee ../jmjax_results/m2_check_two_call.txt
# ==============================================================================
Sys.setenv(BM_PART = "none", BM_NO_TABLES = "1", BM_OUTDIR = tempfile("m2chk"))
source("dev/bench_m2_jmpost.R")
cf <- Sys.getenv("CHK_DESIGN", "sf_n200_w12"); r <- as.integer(Sys.getenv("CHK_REP", "1"))
d <- parse_design(cf)
s <- simulate_design(d, seed = 100000L + 1000L * match(cf, ALL_DESIGNS, 0L) + r)
fit2 <- function(arm, two) {
  ctl <- list(num_warmup = 2000L, num_samples = 4000L, num_chains = CHAINS, seed = r,
              progress_bar = FALSE, re_structure = "diagonal", return_b_draws = FALSE,
              re_sd_by = list(var = "arm", effects = c("sld:ks", "sld:kg")),
              count_warmup_steps = two, return_adapt_state = TRUE)
  if (arm == "A") ctl$rotate_absorbable <- FALSE
  jm_bayes(nl_marker(sld ~ sf, params = list(ks = ~ arm, kg = ~ arm), error = "proportional"),
           survival::Surv(time, event) ~ cov_cat + cov_cont, s$ld, s$os, id_var = "id",
           time_var = "time", baseline = "weibull", functional_forms = "value", control = ctl)
}
for (arm in c("R", "A")) {
  f1 <- fit2(arm, FALSE); f2 <- fit2(arm, TRUE)
  a1 <- f1$convergence$adapt_state; a2 <- f2$convergence$adapt_state
  cat(sprintf("\n==== %s replicate %d, arm %s: single run %.1fs, two calls %.1fs (warm-up gradients %s)\n",
              cf, r, arm, f1$convergence$sampling_time_sec, f2$convergence$sampling_time_sec,
              format(f2$convergence$n_grad_warmup)))
  cat(sprintf("  step size, max |diff|: %.3g  (single: %s)\n",
              max(abs(unlist(a1$step_size) - unlist(a2$step_size))),
              paste(signif(unlist(a1$step_size), 4), collapse = ", ")))
  for (nm in names(a1$inverse_mass_matrix)) {
    m1 <- as.numeric(unlist(a1$inverse_mass_matrix[[nm]])); m2 <- as.numeric(unlist(a2$inverse_mass_matrix[[nm]]))
    cat(sprintf("  inverse mass matrix [%s], max |diff| / max |entry|: %.3g\n", substr(nm, 1, 40),
                max(abs(m1 - m2)) / max(abs(m1))))
  }
  ps1 <- f1$posterior_samples; ps2 <- f2$posterior_samples
  nm <- grep("^(beta_sld_|sigma_b|sigma_e_|alpha_)", names(ps1), value = TRUE)
  dd <- vapply(nm, function(p) max(abs(as.numeric(unlist(ps1[[p]])) - as.numeric(unlist(ps2[[p]])))), numeric(1))
  cat(sprintf("  draws, max |diff| over %d parameters: %.3g %s\n", length(nm), max(dd),
              if (max(dd) == 0) "(identical)" else ""))
  if (max(dd) > 0) {
    z <- vapply(nm, function(p) {
      x1 <- as.numeric(unlist(ps1[[p]])); x2 <- as.numeric(unlist(ps2[[p]]))
      m1 <- matrix(x1, ncol = CHAINS); m2 <- matrix(x2, ncol = CHAINS)
      se <- sqrt(posterior::mcse_mean(m1)^2 + posterior::mcse_mean(m2)^2)
      (mean(x1) - mean(x2)) / se
    }, numeric(1))
    cat("  posterior means, difference / combined MCSE:\n"); print(round(z, 2))
  }
}
