# ==============================================================================
# dev/diag_m2_stuck.R - why did jmjax get a stuck chain on some replicates of
# dev/bench_m2_jmpost.R (sf_n200_w6 replicates 8, 11, 13)? Refits one
# replicate (same data, same settings, the rotated arm and the unrotated
# arm) and prints, per chain: divergences, mean leapfrog steps, adapted step
# size, and the chain's means and SDs of the population parameters; plus the
# MAP start the chains came from.
#
#   DIAG_DESIGN=sf_n200_w6 DIAG_REP=8 JMJAX_NUM_DEVICES=4 Rscript dev/diag_m2_stuck.R
# ==============================================================================
Sys.setenv(BM_PART = "none", BM_NO_TABLES = "1", BM_OUTDIR = tempfile("m2diag"))
source("dev/bench_m2_jmpost.R")
cf <- Sys.getenv("DIAG_DESIGN", "sf_n200_w6"); r <- as.integer(Sys.getenv("DIAG_REP", "8"))
d <- parse_design(cf)
s <- simulate_design(d, seed = 100000L + 1000L * match(cf, ALL_DESIGNS, 0L) + r)
cat(sprintf("\n%s replicate %d: %d subjects, %.0f%% events\n", cf, r, nrow(s$os), 100 * s$event_rate))
pr <- c("ks", "kg", if (d$model == "gsf") "phi")
for (arm in c("R", "A")) {
  ctl <- list(num_warmup = WARMUP, num_samples = SAMPLES, num_chains = CHAINS, seed = r,
              progress_bar = FALSE, re_structure = "diagonal", return_b_draws = FALSE,
              re_sd_by = list(var = "arm", effects = paste0("sld:", pr)))
  if (arm == "A") ctl$rotate_absorbable <- FALSE
  f <- jm_bayes(nl_marker(stats::as.formula(paste("sld ~", d$model)),
                          params = stats::setNames(rep(list(~ arm), length(pr)), pr),
                          error = "proportional"),
                survival::Surv(time, event) ~ cov_cat + cov_cont, s$ld, s$os, id_var = "id",
                time_var = "time", baseline = "weibull", functional_forms = "value", control = ctl)
  cv <- f$convergence
  ini <- cv$init
  cat(sprintf(paste0("\n==== arm %s: %.1fs, %s divergences; mode search: -log p %.2f at start, %.2f after ",
                     "%s descent steps, %.2f after %s L-BFGS iterations\n"),
              arm, cv$sampling_time_sec, format(cv$n_divergences),
              ini$neg_log_density_start %||% NA, ini$neg_log_density_after_descent %||% NA,
              format(ini$descent_iters), ini$neg_log_density %||% NA, format(ini$lbfgs_iters)))
  bc <- cv$by_chain
  print(data.frame(chain = seq_len(CHAINS), divergences = unlist(bc$n_divergences),
                   mean_steps = round(unlist(bc$mean_num_steps), 1),
                   step_size = signif(unlist(bc$step_size), 3)), row.names = FALSE)
  ps <- f$posterior_samples
  nm <- grep("^(beta_|sigma_b|sigma_e_|alpha_|log_lambda0$|shape$|gamma_)", names(ps), value = TRUE)
  tab <- t(vapply(nm, function(p) {
    v <- matrix(as.numeric(unlist(ps[[p]])), ncol = CHAINS)
    c(rbind(colMeans(v), apply(v, 2, stats::sd)))
  }, numeric(2 * CHAINS)))
  colnames(tab) <- as.vector(rbind(paste0("mean", 1:CHAINS), paste0("sd", 1:CHAINS)))
  print(signif(tab, 3))
}
