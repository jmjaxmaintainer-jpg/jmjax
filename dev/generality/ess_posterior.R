# ==============================================================================
# dev/generality/ess_posterior.R - Table 2 with the paper's one ESS estimator,
# and the practical baselines in the same table.
#
# Reads the draws written by dev/generality/mixed_models.py and computes
# posterior::ess_bulk, ess_tail and rhat per parameter. Reported for the
# intercept, the subject-constant coefficient (male; trt) and the minimum over
# all population parameters:
#   ESS per draw;
#   ESS per 1000 gradients (leapfrog steps of warm-up and sampling);
#   ESS per second of sampling = ESS per gradient / cost per gradient, with the
#     cost measured without compilation (NumPyro: us_per_grad from two fits
#     that differ only in extra draws; Stan: its elapsed time over its
#     gradients, per chain);
#   ESS per second of the whole first fit, compilation included (JAX's for
#     NumPyro, brms's added for brms; rstanarm is precompiled).
# brms and rstanarm come from dev/jcgs_rev_baselines.R, and the rotation in Stan
# from dev/generality/stan_rotation.R, if they have been run.
#
#   Rscript dev/generality/ess_posterior.R
# Output: <results>_posterior.csv (per fit and parameter), <results>_posterior.md
# ==============================================================================
`%||%` <- function(a, b) if (is.null(a)) b else a
if (!requireNamespace("posterior", quietly = TRUE)) stop("package 'posterior' is required", call. = FALSE)
RES <- Sys.getenv("GEN_RESULTS", "dev/generality/results_orthodont_toenail_ext_parallel.csv")
BASE <- file.path(Sys.getenv("JR_OUTDIR", path.expand("~/Documents/R/jmjax_results/jcgs_rev")),
                  "baselines_fits.csv")
SC <- c(orthodont = "male", toenail = "trt")
sc_of <- function(ds) if (startsWith(ds, "lmm")) "trt" else SC[[ds]]

fits <- utils::read.csv(RES, stringsAsFactors = FALSE)
need <- c("grads_warmup", "us_per_grad", "chains")
if (!all(need %in% names(fits)))
  stop(RES, " predates the per-gradient cost measurement: rerun dev/generality/mixed_models.py",
       call. = FALSE)
per_fit <- unique(fits[, c("dataset", "seed", "arm", "sec", "grads", "ndiv", "sec_compile", need)])
out <- NULL
for (ds in unique(fits$dataset)) {
  D <- utils::read.csv(sub("\\.csv$", paste0("_draws_", ds, ".csv"), RES),
                       stringsAsFactors = FALSE, check.names = FALSE)
  pars <- setdiff(names(D), c("dataset", "seed", "arm", "chain", "iter"))
  for (key in split(seq_len(nrow(D)), paste(D$seed, D$arm))) {
    X <- D[key, ]
    nc <- length(unique(X$chain)); n <- nrow(X) / nc
    for (p in pars) {
      m <- matrix(X[[p]][order(X$chain, X$iter)], nrow = n, ncol = nc)
      out <- rbind(out, data.frame(dataset = ds, seed = X$seed[1], arm = X$arm[1], param = p,
        mean = mean(m), sd = stats::sd(as.numeric(m)), ess_bulk = posterior::ess_bulk(m),
        ess_tail = posterior::ess_tail(m), rhat = posterior::rhat(m), n_draws = n * nc,
        stringsAsFactors = FALSE))
    }
  }
}
out <- merge(out, per_fit, by = c("dataset", "seed", "arm"))
out$grads_total <- out$grads + out$grads_warmup
out$sec_sampling <- out$us_per_grad * out$grads_total / out$chains / 1e6
out$ess_per_draw <- out$ess_bulk / out$n_draws
out$ess_per_kgrad <- 1000 * out$ess_bulk / out$grads_total
out$ess_per_sec <- out$ess_bulk / out$sec_sampling
out$ess_per_sec_wall <- out$ess_bulk / out$sec
utils::write.csv(out, sub("\\.csv$", "_posterior.csv", RES), row.names = FALSE)

mi <- function(x) { x <- x[is.finite(x)]; if (!length(x)) return("-")
  q <- signif(stats::quantile(x, c(0.25, 0.5, 0.75), names = FALSE), 3)
  sprintf("%s [%s, %s]", q[2], q[1], q[3]) }
# One row per fit: us, sec_sampling, sec_wall, n_draws, grads_total, ess_int, ess_sc, ess_min,
# min_param, max_rhat, ndiv
line <- function(lab, F) sprintf(
  "| %s | %d | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %.3f | %d |",
  lab, nrow(F), mi(F$us), mi(F$sec_sampling), mi(F$sec_wall),
  mi(F$ess_int / F$n_draws), mi(F$ess_min / F$n_draws),
  mi(1000 * F$ess_int / F$grads_total), mi(1000 * F$ess_min / F$grads_total),
  mi(F$ess_int / F$sec_sampling), mi(F$ess_sc / F$sec_sampling), mi(F$ess_min / F$sec_sampling),
  mi(F$ess_min / F$sec_wall), paste(unique(F$min_param), collapse = ", "), max(F$max_rhat),
  as.integer(sum(F$ndiv)))
L <- c("# Table 2 with posterior::ess_bulk, and the practical baselines", "",
       "Median [IQR] over seeds; 4 chains in parallel, 1000 warm-up + 1000 draws. Gradients: leapfrog",
       "steps of warm-up and sampling. us/grad: wall-clock microseconds per gradient of one chain,",
       "compilation excluded. Sampling sec = us/grad x gradients per chain. Wall sec: the whole first",
       "fit, compilation included (brms: its compilation added).", "",
       "| fit | fits | us/grad | sampling sec | wall sec | intercept ESS/draw | min ESS/draw | intercept per 1000 grad | min per 1000 grad | intercept ESS/s | subject-constant ESS/s | min ESS/s | min ESS/s, wall | parameter with min | max R-hat | divergences |",
       "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|")
Bf <- if (file.exists(BASE)) utils::read.csv(BASE, stringsAsFactors = FALSE) else NULL
SR_FILE <- file.path(dirname(BASE), "stan_rotation_fits.csv")
Sf <- if (file.exists(SR_FILE)) utils::read.csv(SR_FILE, stringsAsFactors = FALSE) else NULL
for (ds in unique(out$dataset)) {
  L <- c(L, sprintf("| **%s** | | | | | | | | | | | | | | | |", ds))
  for (a in unique(out$arm[out$dataset == ds])) {
    X <- out[out$dataset == ds & out$arm == a, ]
    F <- do.call(rbind, lapply(split(X, X$seed), function(Y) data.frame(
      us = Y$us_per_grad[1], sec_sampling = Y$sec_sampling[1], sec_wall = Y$sec[1],
      n_draws = Y$n_draws[1], grads_total = Y$grads_total[1],
      ess_int = Y$ess_bulk[Y$param == "intercept"], ess_sc = Y$ess_bulk[Y$param == sc_of(ds)],
      ess_min = min(Y$ess_bulk), min_param = Y$param[which.min(Y$ess_bulk)],
      max_rhat = max(Y$rhat), ndiv = Y$ndiv[1], stringsAsFactors = FALSE)))
    L <- c(L, line(paste("NumPyro", a), F))
  }
  if (!is.null(Sf)) for (a in unique(Sf$arm)) {
    Y <- Sf[Sf$dataset == ds & Sf$arm == a, ]; if (!nrow(Y)) next
    F <- data.frame(us = Y$us_per_grad, sec_sampling = Y$us_per_grad * Y$grads_total / 4 / 1e6,
                    sec_wall = Y$sec + Y$sec_compile, n_draws = Y$n_draws, grads_total = Y$grads_total,
                    ess_int = Y$ess_intercept, ess_sc = Y$ess_subject_constant,
                    ess_min = Y$min_ess_bulk, min_param = Y$min_param, max_rhat = Y$max_rhat,
                    ndiv = Y$n_div, stringsAsFactors = FALSE)
    L <- c(L, line(paste("Stan", a, "(Table 2 priors)"), F))
  }
  if (!is.null(Bf) && "grads_total" %in% names(Bf)) {
    for (tl in unique(Bf$tool)) {
      Y <- Bf[Bf$dataset == ds & Bf$tool == tl, ]; if (!nrow(Y)) next
      F <- data.frame(us = Y$us_per_grad, sec_sampling = Y$us_per_grad * Y$grads_total / 4 / 1e6,
                      sec_wall = Y$sec + Y$sec_compile, n_draws = if ("n_draws" %in% names(Y)) Y$n_draws else 4000, grads_total = Y$grads_total,
                      ess_int = Y$ess_intercept, ess_sc = Y$ess_subject_constant,
                      ess_min = Y$min_ess_bulk, min_param = Y$min_param, max_rhat = Y$max_rhat,
                      ndiv = Y$n_div, stringsAsFactors = FALSE)
      L <- c(L, line(paste(tl, "(defaults)"), F))
    }
  } else if (!is.null(Bf)) {
    L <- c(L, "| (brms / rstanarm: rerun dev/jcgs_rev_baselines.R to record gradients and cost) | | | | | | | | | | | | | | | |")
  }
}
writeLines(L, sub("\\.csv$", "_posterior.md", RES)); cat(L, sep = "\n")
