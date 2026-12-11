# ==============================================================================
# dev/generality/info_gradient.R - the rotation against brms and rstanarm at
# their defaults along a gradient of per-subject information (simulated LMMs
# of dev/generality/sim_lmm.R: 4, 9, 17, 35 visits per subject, N = 100,
# 5 replicate datasets per design). Summarizes the fits of
#   dev/generality/mixed_models.py   NumPyro: U, R_diag, R   (via ess_posterior.R)
#   dev/generality/stan_rotation.R   Stan:    SU, SR         (Table 2's priors)
#   dev/jcgs_rev_baselines.R         brms, rstanarm at their defaults
# all on the same datasets and machine (4 chains in parallel, 1000 + 1000).
#
# Per design, median over replicates: ESS per 1000 gradients (warm-up +
# sampling) and per second of sampling (cost per gradient measured without
# compilation) for the intercept, the subject-constant treatment effect and
# the slowest population parameter; and paired ratios against brms.
#
#   Rscript dev/generality/info_gradient.R
# Inputs: GEN_RESULTS (NumPyro, default dev/generality/results_lmm_parallel.csv,
# after ess_posterior.R) and JR_OUTDIR (default
# ~/Documents/R/jmjax_results/jcgs_rev/info_gradient). Output: info_gradient.md there.
# ==============================================================================
RES <- Sys.getenv("GEN_RESULTS", "dev/generality/results_lmm_parallel.csv")
OUTNAME <- Sys.getenv("JR_TABLE", "info_gradient")
OUT <- Sys.getenv("JR_OUTDIR", path.expand("~/Documents/R/jmjax_results/jcgs_rev/info_gradient"))
visits_of <- function(ds) as.integer(sub("^lmm_v([0-9]+)_r.*$", "\\1", ds))
rep_of <- function(ds) as.integer(sub("^.*_r([0-9]+)$", "\\1", ds))

rows <- list()
# NumPyro: posterior's estimators computed in Python during the run (runs to
# convergence, GEN_CONVERGE=1), or by ess_posterior.R from saved draws.
P0 <- utils::read.csv(RES, stringsAsFactors = FALSE)
if ("ess_bulk" %in% names(P0)) {
  P <- P0
  P$n_draws <- P$chains * P$samples_per_chain
  P$grads_total <- P$grads + P$grads_warmup
  P$sec_sampling <- P$us_per_grad * P$grads_total / P$chains / 1e6
  P$rhat <- P$rhat_post
} else {
  P <- utils::read.csv(sub("\\.csv$", "_posterior.csv", RES), stringsAsFactors = FALSE)
  P$meets_bar <- NA; P$samples_per_chain <- P$n_draws / 4
}
for (key in split(seq_len(nrow(P)), paste(P$dataset, P$arm, P$seed))) {
  Y <- P[key, ]
  rows[[length(rows) + 1]] <- data.frame(dataset = Y$dataset[1], fit = paste("NumPyro", Y$arm[1]),
    us = Y$us_per_grad[1], sec_sampling = Y$sec_sampling[1], sec_wall = Y$sec[1],
    n_draws = Y$n_draws[1], grads = Y$grads_total[1],
    ess_int = Y$ess_bulk[Y$param == "intercept"], ess_trt = Y$ess_bulk[Y$param == "trt"],
    ess_min = min(Y$ess_bulk), max_rhat = max(Y$rhat), ndiv = Y$ndiv[1],
    meets_bar = as.logical(Y$meets_bar[1]), draws_per_chain = Y$samples_per_chain[1],
    stringsAsFactors = FALSE)
}
S <- utils::read.csv(file.path(OUT, "stan_rotation_fits.csv"), stringsAsFactors = FALSE)
rows[[length(rows) + 1]] <- data.frame(dataset = S$dataset, fit = paste("Stan", S$arm),
  us = S$us_per_grad, sec_sampling = S$us_per_grad * S$grads_total / 4 / 1e6,
  sec_wall = S$sec + S$sec_compile, n_draws = S$n_draws, grads = S$grads_total,
  ess_int = S$ess_intercept, ess_trt = S$ess_subject_constant, ess_min = S$min_ess_bulk,
  max_rhat = S$max_rhat, ndiv = S$n_div,
  meets_bar = if ("meets_bar" %in% names(S)) as.logical(S$meets_bar) else NA,
  draws_per_chain = S$n_draws / 4, stringsAsFactors = FALSE)
B <- utils::read.csv(file.path(OUT, "baselines_fits.csv"), stringsAsFactors = FALSE)
rows[[length(rows) + 1]] <- data.frame(dataset = B$dataset, fit = B$tool,
  us = B$us_per_grad, sec_sampling = B$us_per_grad * B$grads_total / 4 / 1e6,
  sec_wall = B$sec + B$sec_compile, n_draws = if ("n_draws" %in% names(B)) B$n_draws else 4000,
  grads = B$grads_total,
  ess_int = B$ess_intercept, ess_trt = B$ess_subject_constant, ess_min = B$min_ess_bulk,
  max_rhat = B$max_rhat, ndiv = B$n_div,
  meets_bar = if ("meets_bar" %in% names(B)) as.logical(B$meets_bar) else NA,
  draws_per_chain = (if ("n_draws" %in% names(B)) B$n_draws else 4000) / 4,
  stringsAsFactors = FALSE)
X <- do.call(rbind, rows)
X <- X[startsWith(X$dataset, "lmm"), ]
X$visits <- visits_of(X$dataset); X$rep <- rep_of(X$dataset)
utils::write.csv(X, file.path(OUT, paste0(OUTNAME, "_fits.csv")), row.names = FALSE)

med <- function(x) { x <- x[is.finite(x)]; if (length(x)) signif(stats::median(x), 3) else NA }
iqr <- function(x) { x <- x[is.finite(x)]; if (!length(x)) return("-")
  q <- signif(stats::quantile(x, c(0.25, 0.5, 0.75), names = FALSE), 3)
  sprintf("%s [%s, %s]", q[2], q[1], q[3]) }
FITS <- c("NumPyro U", "NumPyro R_diag", "NumPyro R", "Stan SU", "Stan SR", "brms", "rstanarm")
L <- c("# When does the rotation help against brms? Simulated LMMs, N = 100", "",
       "Median over 5 replicate datasets per design; ratios use every fit (the bar column says how",
       "many met R-hat < 1.01 and bulk and tail ESS > 400 within the doublings allowed). Gradients: warm-up + sampling. Per second:",
       "sampling time (cost per gradient without compilation x gradients); 'wall' includes",
       "compilation. Per-subject information n sigma_b0^2 / sigma_e^2 = 7.1 n.", "")
for (v in sort(unique(X$visits))) {
  L <- c(L, sprintf("## %d visits per subject (information %.0f)", v, 7.1 * v), "",
         "| fit | fits | meeting bar | draws per chain | us/grad | intercept per 1000 grad | trt per 1000 grad | min per 1000 grad | intercept ESS/s | trt ESS/s | min ESS/s | min ESS/s, wall | max R-hat | divergences |",
         "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
  for (f in FITS) {
    Y <- X[X$visits == v & X$fit == f, ]; if (!nrow(Y)) next
    L <- c(L, sprintf("| %s | %d | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %.3f | %d |", f, nrow(Y),
      if (all(is.na(Y$meets_bar))) "-" else as.character(sum(Y$meets_bar, na.rm = TRUE)),
      med(Y$draws_per_chain), med(Y$us), med(1000 * Y$ess_int / Y$grads), med(1000 * Y$ess_trt / Y$grads),
      med(1000 * Y$ess_min / Y$grads), med(Y$ess_int / Y$sec_sampling),
      med(Y$ess_trt / Y$sec_sampling), med(Y$ess_min / Y$sec_sampling),
      med(Y$ess_min / Y$sec_wall), max(Y$max_rhat), as.integer(sum(Y$ndiv))))
  }
  L <- c(L, "")
}
# paired by replicate dataset
pair <- function(num, den, what, per) {
  out <- character(0)
  for (v in sort(unique(X$visits))) {
    a <- X[X$visits == v & X$fit == num, ]; b <- X[X$visits == v & X$fit == den, ]
    m <- merge(a, b, by = "rep"); if (!nrow(m)) { out <- c(out, "-"); next }
    e <- function(s) m[[paste0(what, s)]] / (if (per == "grad") m[[paste0("grads", s)]] else m[[paste0("sec_sampling", s)]])
    out <- c(out, iqr(e(".x") / e(".y")))
  }
  out
}
vs <- sort(unique(X$visits))
L <- c(L, "## Paired ratios by replicate, median [IQR]", "",
       paste0("| ratio | quantity | per | ", paste(sprintf("%d visits", vs), collapse = " | "), " |"),
       paste0("|---|---|---|", paste(rep("---:", length(vs)), collapse = "|"), "|"))
for (pr in list(c("NumPyro R", "brms"), c("Stan SR", "brms"), c("Stan SR", "Stan SU"),
                c("NumPyro R", "NumPyro U"), c("Stan SU", "brms")))
  for (w in c("ess_int", "ess_trt", "ess_min")) for (per in c("grad", "s")) {
    L <- c(L, sprintf("| %s / %s | %s | %s | %s |", pr[1], pr[2],
                      c(ess_int = "intercept", ess_trt = "trt", ess_min = "slowest")[[w]],
                      if (per == "grad") "gradient" else "second",
                      paste(pair(pr[1], pr[2], w, per), collapse = " | ")))
  }
writeLines(L, file.path(OUT, paste0(OUTNAME, ".md"))); cat(L, sep = "\n")
