# ==============================================================================
# dev/diag_m2_rep10.R - the one jmjax failure of the interim M2 benchmark:
# sf_n200_w12 replicate 10, unrotated arm (one chain stuck at large SDs).
# Did the START or the WARM-UP cause it? Refits that replicate, unrotated,
# with the start the interim run used (init_dispersion = 0: all chains at the
# mode plus a 0.05 jitter, same seed) and with the new Laplace-dispersed
# starts, recording each chain's warm-up trace (potential energy, adapted
# step size, leapfrog steps, divergences). Prints, per chain, the trace at
# a few warm-up iterations and the chain's means of the arm-B SDs.
#
#   JMJAX_NUM_DEVICES=4 Rscript dev/diag_m2_rep10.R 2>&1 | tee ../jmjax_results/m2_diag_rep10.txt
# ==============================================================================
Sys.setenv(BM_PART = "none", BM_NO_TABLES = "1", BM_OUTDIR = tempfile("m2diag"))
source("dev/bench_m2_jmpost.R")
cf <- Sys.getenv("DIAG_DESIGN", "sf_n200_w12"); r <- as.integer(Sys.getenv("DIAG_REP", "10"))
arm <- Sys.getenv("DIAG_ARM", "A")
d <- parse_design(cf)
s <- simulate_design(d, seed = 100000L + 1000L * match(cf, ALL_DESIGNS, 0L) + r)
cat(sprintf("\n%s replicate %d, arm %s: %d subjects, %.0f%% events\n", cf, r, arm, nrow(s$os),
            100 * s$event_rate))
at <- c(1, 2, 5, 10, 25, 50, 75, 100, 150, 250, 500, 1000, 1500, 2000)
for (disp in c(0, 1)) {
  ctl <- list(num_warmup = 2000L, num_samples = 4000L, num_chains = CHAINS, seed = r,
              progress_bar = FALSE, re_structure = "diagonal", return_b_draws = FALSE,
              re_sd_by = list(var = "arm", effects = c("sld:ks", "sld:kg")),
              init_dispersion = disp, return_warmup_trace = TRUE)
  if (arm %in% c("A", "AD")) ctl$rotate_absorbable <- FALSE
  f <- jm_bayes(nl_marker(sld ~ sf, params = list(ks = ~ arm, kg = ~ arm), error = "proportional"),
                survival::Surv(time, event) ~ cov_cat + cov_cont, s$ld, s$os, id_var = "id",
                time_var = "time", baseline = "weibull", functional_forms = "value", control = ctl)
  cv <- f$convergence; tr <- cv$warmup_trace
  cat(sprintf("\n==== starts: %s | %.1fs | max R-hat %.3f | divergences: warm-up %s, sampling %s\n",
              if (disp == 0) "all at the mode + 0.05 jitter (interim protocol)" else "Laplace-dispersed",
              cv$sampling_time_sec, max(unlist(f$diagnostics$rhat), na.rm = TRUE),
              format(cv$n_div_warmup), format(cv$n_divergences)))
  if (!is.null(cv$init$laplace)) str(cv$init$laplace)
  pe <- as.matrix(tr$potential_energy); ss <- as.matrix(tr$step_size)
  ns <- as.matrix(tr$num_steps); dv <- as.matrix(tr$diverging)
  at2 <- at[at <= ncol(pe)]
  for (ch in seq_len(nrow(pe))) {
    cat(sprintf("\n chain %d: potential energy / step size / leapfrog steps at warm-up iteration\n", ch))
    print(data.frame(iter = at2, potential = round(pe[ch, at2], 1), step_size = signif(ss[ch, at2], 3),
                     steps = ns[ch, at2],
                     div_so_far = cumsum(as.logical(dv[ch, ]))[at2]), row.names = FALSE)
  }
  ps <- f$posterior_samples
  nm <- grep("^sigma_b|^beta_sld_k", names(ps), value = TRUE)
  tab <- t(vapply(nm, function(p) colMeans(matrix(as.numeric(unlist(ps[[p]])), ncol = CHAINS)),
                  numeric(CHAINS)))
  colnames(tab) <- paste0("chain", seq_len(CHAINS))
  cat("\n chain means (sampling):\n"); print(signif(tab, 3))
  bc <- cv$by_chain
  print(data.frame(chain = seq_len(CHAINS), divergences = unlist(bc$n_divergences),
                   mean_steps = round(unlist(bc$mean_num_steps), 1),
                   step_size = signif(unlist(bc$step_size), 3)), row.names = FALSE)
}
