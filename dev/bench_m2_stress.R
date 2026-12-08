# ==============================================================================
# dev/bench_m2_stress.R - the small-SD stress test (paper chat, 23 Nov
# addendum, Sections 1-2): where do the rotated arm's divergences come from?
#
# DATA: jmpost's SF simulator (as dev/bench_m2_jmpost.R, own proportional
# error), n = 200, scans every 6 weeks, two arms, SDs by arm; the TRUE arm-B
# ks SD varies over ST_LEVELS (default 0.05, 0.1, 0.2, 0.3, 0.5), everything
# else at the M2 truth. ST_REPS (10) replicates per level.
#
# ARMS (all jmjax; the matched jmpost model with SDs by arm):
#   A   unrotated, non-centred                       reference
#   R   rotated (default)                            current method
#   C   rotated, center_absorbable = TRUE            ridge independent of L
#   K   collapsed parameterization (proof of concept, _poc_collapsed.py)
#   AF  A with every SD fixed at its true value      } if the divergences vanish,
#   RF  R with every SD fixed at its true value      } covariance estimation is involved
#   CE  every random effect centred (unrotated)      only at ST_CE_LEVELS (0.05, 0.3)
# PLUS one cell at the regime where the divergences were seen: scans every
# 12 weeks, truth 0.3, arms A, R, C, AF, RF, on the SAME datasets as the
# main benchmark's sf_n200_w12 replicates 1..ST_W12_REPS (10; 0 skips it).
# Follow-up arms (after the first run located the divergences in the upper
# tail of the small SD): A90, A95, R90, R95 = A or R with target acceptance
# 0.90 / 0.95 (NumPyro's default is 0.80), e.g.
#   ST_ARMS=R90,R95,A95 ST_LEVELS=0.05,0.1 ST_W12_ARMS=R90,R95,A95 Rscript dev/bench_m2_stress.R
# One run per fit, no doubling: 4 chains, ST_WARMUP (2000) warm-up and
# ST_SAMPLES (4000) draws per chain; the bar (R-hat < 1.01, bulk and tail
# ESS > 400 over the reported parameters that are sampled) is recorded, not
# enforced. Laplace-dispersed starts around the posterior mode (0.6.0 default).
#
# REPORTED per fit (stress_fits.csv): wall time, gradients (leapfrog steps)
# in warm-up and sampling, divergent draws (sampling) and divergent
# warm-up transitions, adapted step size per chain, tree depth, smallest
# bulk ESS per block, ESS/s and ESS per gradient; per parameter
# (stress.csv): posterior median, 90% interval, mean, SD, ESS, R-hat;
# per fit (draws/*.rds): the draws (thinned by 4, every divergent draw
# kept) with the divergence flag, chain, leapfrog steps and, for the jmjax
# arms, U = Q' b_std on the group-blocked absorbable basis.
#
# USAGE (resumable):
#   JMJAX_NUM_DEVICES=4 Rscript dev/bench_m2_stress.R 2>&1 | tee -a ../jmjax_results/m2_stress.log
#   ST_LEVELS=0.05 ST_REPS=1 ST_W12_REPS=0 ST_SAMPLES=500 ST_WARMUP=500 ST_OUTDIR=/tmp/st_smoke \
#     Rscript dev/bench_m2_stress.R                                   # quick look
# ==============================================================================
`%||%` <- function(a, b) if (is.null(a)) b else a
.envl <- function(nm, d) { v <- Sys.getenv(nm, ""); if (nzchar(v)) strsplit(v, ",", fixed = TRUE)[[1]] else d }
.envi <- function(nm, d) { v <- suppressWarnings(as.integer(Sys.getenv(nm, ""))); if (is.na(v)) d else v }
for (p in c("jmjax", "jmpost", "posterior")) if (!requireNamespace(p, quietly = TRUE))
  stop("package '", p, "' is required", call. = FALSE)
suppressPackageStartupMessages({ library(jmjax); library(jmpost) })

LEVELS  <- as.numeric(.envl("ST_LEVELS", c("0.05", "0.1", "0.2", "0.3", "0.5")))
CE_LEVELS <- as.numeric(.envl("ST_CE_LEVELS", c("0.05", "0.3")))
REPS    <- .envi("ST_REPS", 10L)
W12_REPS <- .envi("ST_W12_REPS", 10L)
W12_ARMS <- .envl("ST_W12_ARMS", c("A", "R", "C", "AF", "RF"))
ARMS    <- .envl("ST_ARMS", c("A", "R", "C", "K", "AF", "RF", "CE"))
WARMUP  <- .envi("ST_WARMUP", 2000L); SAMPLES <- .envi("ST_SAMPLES", 4000L); CHAINS <- 4L
OUTDIR  <- Sys.getenv("ST_OUTDIR", path.expand("~/Documents/R/jmjax_results/m2_stress"))
dir.create(file.path(OUTDIR, "draws"), showWarnings = FALSE, recursive = TRUE)
CSV <- file.path(OUTDIR, "stress.csv"); FITS <- file.path(OUTDIR, "stress_fits.csv")
RESC <- file.path(OUTDIR, "stress_rescues.csv")
RHAT_MAX <- 1.01; ESS_MIN <- 400

TRUTH <- list(mu_b = log(60), mu_s = log(c(0.6, 0.4)), mu_g = log(c(0.25, 0.35)),
              omega_b = 0.2, omega_sA = 0.2, omega_g = c(0.2, 0.3), sigma = 0.1,
              link = 0.02, lambda = 0.1, gamma = 1.2, beta_cont = 0.2,
              beta_cat = c(A = 0, B = -0.4, C = 0.2))
truth_of <- function(lev) c(beta_mu_bsld = TRUTH$mu_b, beta_mu_ks_A = TRUTH$mu_s[1],
  beta_mu_kg_A = TRUTH$mu_g[1], beta_mu_ks_B = TRUTH$mu_s[2], beta_mu_kg_B = TRUTH$mu_g[2],
  contrast_ks = diff(TRUTH$mu_s), contrast_kg = diff(TRUTH$mu_g), alpha_link = TRUTH$link,
  `D[omega_bsld]` = TRUTH$omega_b, `D[omega_ks_A]` = TRUTH$omega_sA,
  `D[omega_kg_A]` = TRUTH$omega_g[1], `D[omega_ks_B]` = lev, `D[omega_kg_B]` = TRUTH$omega_g[2],
  sigma_e_sld = TRUTH$sigma)
block_of <- function(p) ifelse(grepl("^beta_|^contrast_", p), "beta",
                        ifelse(grepl("^alpha", p), "alpha", ifelse(grepl("^D\\[", p), "D", "other")))

# jmpost's simulator with a negligible residual SD, our proportional error
# (jmpost 0.0.1.9000's scaled_variance simulator gives every row one SD).
simulate <- function(lev, seed, n = 200, weeks = 6) {
  set.seed(seed)
  lm <- SimLongitudinalSteinFojo(times = seq(0, 3, by = weeks / 52), sigma = 1e-10,
    mu_s = TRUTH$mu_s, mu_g = TRUTH$mu_g, mu_b = TRUTH$mu_b, omega_b = TRUTH$omega_b,
    omega_s = c(TRUTH$omega_sA, lev), omega_g = TRUTH$omega_g,
    link_identity = TRUTH$link, scaled_variance = FALSE)
  sv <- SimSurvivalWeibullPH(lambda = TRUTH$lambda, gamma = TRUTH$gamma, time_max = 3,
                             time_step = 1 / 365, lambda_censor = 1 / 9000,
                             beta_cont = TRUTH$beta_cont, beta_cat = TRUTH$beta_cat)
  sim <- SimJointData(design = list(SimGroup(n / 2, "Arm-A", "Study-X"),
                                    SimGroup(n / 2, "Arm-B", "Study-X")),
                      longitudinal = lm, survival = sv, .silent = TRUE)
  os <- as.data.frame(sim@survival); ld <- as.data.frame(sim@longitudinal)
  ld <- ld[ld$observed, c("subject", "arm", "study", "time", "sld")]
  ld$sld <- stats::rnorm(nrow(ld), ld$sld, TRUTH$sigma * ld$sld)
  os$id <- match(os$subject, os$subject); ld$id <- match(ld$subject, os$subject)
  list(os = os, ld = ld, event_rate = mean(os$event), n_scans = nrow(ld) / nrow(os))
}

pr <- c("ks", "kg")
jx_fit <- function(s, arm, seed, lev, warmup = WARMUP, samples = SAMPLES, bd = FALSE) {
  ctl <- list(num_warmup = warmup, num_samples = samples, num_chains = CHAINS, seed = seed,
              progress_bar = FALSE, re_structure = "diagonal", return_b_draws = FALSE,
              re_sd_by = list(var = "arm", effects = paste0("sld:", pr)),
              count_warmup_steps = TRUE, return_divergence_info = TRUE,
              return_backend_data = bd)
  # The arms of the first run use the settings of that run explicitly
  # (target acceptance 0.8, no chain rescue), so reruns reproduce them under
  # the later defaults. Follow-up arms: A90 / A95 / R90 / R95 = A or R at
  # target acceptance 0.90 / 0.95; N / AN = rotated / unrotated with the
  # defaults of the installed version (N2, AN2: target 0.9; N3, AN3: 0.95;
  # stuck chains restarted in both; N4, AN4: 0.95, and a stalled chain that
  # may be a second mode is not restarted - see stress_rescues.csv).
  if (grepl("^A?N[0-9]*$", arm)) {          # N, N2, ...: rotated; AN, AN2, ...: unrotated
    arm <- if (startsWith(arm, "N")) "R" else "A"
  } else {
    ctl$rescue_stuck_chains <- FALSE
    ctl$target_accept_prob <- 0.8
    if (grepl("^[AR](90|95)$", arm)) {
      ctl$target_accept_prob <- as.numeric(substring(arm, 2)) / 100
      arm <- substr(arm, 1, 1)
    }
  }
  if (arm %in% c("A", "AF", "CE")) ctl$rotate_absorbable <- FALSE
  if (arm == "C") ctl$center_absorbable <- TRUE
  if (arm == "CE") ctl$centered_re <- TRUE
  if (arm %in% c("AF", "RF")) {
    ctl$fixed_sigma_b <- c(TRUTH$omega_b, TRUTH$omega_sA, TRUTH$omega_g[1])
    ctl$fixed_sigma_b_grp <- c(lev, TRUTH$omega_g[2])           # group 2 (Arm-B): ks, kg
  }
  suppressMessages(jm_bayes(
    nl_marker(sld ~ sf, params = list(ks = ~ arm, kg = ~ arm), error = "proportional"),
    survival::Surv(time, event) ~ cov_cat + cov_cont, s$ld, s$os, id_var = "id",
    time_var = "time", baseline = "weibull", functional_forms = "value", control = ctl))
}
draws_matrix <- function(beta, bnames, sb, sbg, gcols, alpha, se) {
  b <- function(nm) beta[, match(nm, bnames)]
  ksA <- b("beta_sld_ks_0"); kgA <- b("beta_sld_kg_0")
  ksB <- ksA + b("beta_sld_ks_1"); kgB <- kgA + b("beta_sld_kg_1")
  g <- function(col) sbg[, match(col, gcols)]
  cbind(beta_mu_bsld = b("beta_sld_bsld_0"), beta_mu_ks_A = ksA, beta_mu_kg_A = kgA,
        beta_mu_ks_B = ksB, beta_mu_kg_B = kgB, contrast_ks = ksB - ksA, contrast_kg = kgB - kgA,
        alpha_link = alpha, `D[omega_bsld]` = sb[, 1], `D[omega_ks_A]` = sb[, 2],
        `D[omega_kg_A]` = sb[, 3], `D[omega_ks_B]` = g(1), `D[omega_kg_B]` = g(2),
        sigma_e_sld = se)
}
from_jx <- function(f) {
  ps <- f$posterior_samples; v <- function(nm) as.numeric(unlist(ps[[nm]]))
  nm <- names(ps)
  bnames <- grep("^beta_sld_", nm, value = TRUE)
  beta <- sapply(bnames, v)
  sb <- cbind(v("sigma_b0"), v("sigma_b1"), v("sigma_b2"))
  gB <- grep("^sigma_b[0-9]+_", nm, value = TRUE)
  gcols <- as.integer(sub("^sigma_b([0-9]+)_.*$", "\\1", gB))
  sbg <- sapply(gB, v)
  M <- draws_matrix(beta, bnames, sb, sbg, gcols, v("alpha_sld"), v("sigma_e_sld"))
  cv <- f$convergence; di <- cv$divergence_info
  list(M = M, sec = cv$sampling_time_sec, n_grad_warmup = cv$n_grad_warmup,
       n_grad_sampling = cv$n_grad_sampling, n_div_warmup = cv$n_div_warmup,
       diverging = as.logical(di$diverging), num_steps = as.integer(di$num_steps),
       chain = as.integer(di$chain), U = di$U,
       step_size = unlist(cv$by_chain$step_size), k = cv$orthogonalize$rotation$k %||% NA,
       center = isTRUE(cv$orthogonalize$rotation$center_absorbable),
       n_rescued = length(cv$rescued_chains), rescued = cv$rescued_chains,
       dispersed = isTRUE(cv$init$dispersed))
}
COLL <- NULL
from_K <- function(bd, seed) {
  if (is.null(COLL)) COLL <<- reticulate::import("jmjax_backend._poc_collapsed")
  t0 <- proc.time()[["elapsed"]]
  o <- COLL$fit_collapsed(bd, num_warmup = WARMUP, num_samples = SAMPLES,
                          num_chains = CHAINS, seed = as.integer(seed))
  bnames <- as.character(unlist(bd$beta_names))
  gcols <- as.integer(unlist(bd$re_group_cols))
  sbg <- as.matrix(o$sigma_b_grp)
  M <- draws_matrix(as.matrix(o$beta), bnames, as.matrix(o$sigma_b), sbg, gcols,
                    as.numeric(as.matrix(o$alpha)[, 1]), as.numeric(as.matrix(o$sigma_e)[, 1]))
  list(M = M, sec = o$sampling_time_sec, n_grad_warmup = o$n_grad_warmup,
       n_grad_sampling = o$n_grad_sampling, n_div_warmup = o$n_div_warmup,
       diverging = as.logical(o$diverging), num_steps = as.integer(o$num_steps),
       chain = rep(seq_len(CHAINS), each = SAMPLES), U = NULL,
       step_size = unlist(o$step_size), k = paste(unlist(o$k), collapse = "+"), center = NA,
       dispersed = isTRUE(o$init$dispersed),
       closure = o$closure_residual)
}

per_col <- function(M, fun) vapply(seq_len(ncol(M)), function(j)
  suppressWarnings(fun(matrix(M[, j], nrow = SAMPLES, ncol = CHAINS))), numeric(1))

done <- if (file.exists(FITS)) utils::read.csv(FITS, stringsAsFactors = FALSE) else NULL
have <- function(lev, r, a, wk) !is.null(done) &&
  any(abs(done$level - lev) < 1e-12 & done$rep == r & done$arm == a & done$weeks == wk)

record <- function(o, lev, r, arm, s, wk) {
  M <- o$M; tr <- truth_of(lev)[colnames(M)]
  fixed <- apply(M, 2, function(x) stats::sd(x) < 1e-12)
  eb <- per_col(M, posterior::ess_bulk); et <- per_col(M, posterior::ess_tail)
  rh <- per_col(M, posterior::rhat)
  eb[fixed] <- et[fixed] <- rh[fixed] <- NA
  qs <- apply(M, 2, stats::quantile, probs = c(0.05, 0.5, 0.95), names = FALSE)
  rows <- data.frame(weeks = wk, level = lev, rep = r, arm = arm, param = colnames(M), block = block_of(colnames(M)),
                     truth = as.numeric(tr), median = qs[2, ], q05 = qs[1, ], q95 = qs[3, ],
                     mean = colMeans(M), sd = apply(M, 2, stats::sd),
                     ess_bulk = eb, ess_tail = et, rhat = rh)
  utils::write.table(rows, CSV, sep = ",", row.names = FALSE, col.names = !file.exists(CSV),
                     append = file.exists(CSV))
  use <- !fixed & colnames(M) != "contrast_ks" & colnames(M) != "contrast_kg"
  meets <- all(is.finite(rh[use])) && max(rh[use]) < RHAT_MAX && min(eb[use]) > ESS_MIN &&
    min(et[use]) > ESS_MIN
  ng <- (o$n_grad_warmup %||% NA) + (o$n_grad_sampling %||% NA)
  mb <- function(bl) { x <- eb[block_of(colnames(M)) == bl & !fixed & !grepl("^contrast", colnames(M))]
                       if (length(x)) min(x) else NA_real_ }
  depth <- ceiling(log2(o$num_steps + 1))
  fr <- data.frame(weeks = wk, level = lev, rep = r, arm = arm, meets_bar = meets, sec = o$sec,
                   n_grad_warmup = o$n_grad_warmup %||% NA, n_grad_sampling = o$n_grad_sampling %||% NA,
                   n_div = sum(o$diverging), div_pct = 100 * mean(o$diverging),
                   n_div_warmup = o$n_div_warmup %||% NA,
                   step_size_mean = mean(o$step_size), step_size_min = min(o$step_size),
                   depth_mean = mean(depth), depth_max = max(depth), steps_mean = mean(o$num_steps),
                   max_rhat = max(rh[use], na.rm = TRUE),
                   ess_beta = mb("beta"), ess_alpha = mb("alpha"), ess_D = mb("D"),
                   ess_s_beta = mb("beta") / o$sec, ess_s_alpha = mb("alpha") / o$sec,
                   ess_s_D = mb("D") / o$sec,
                   ess_grad_beta = mb("beta") / ng, ess_grad_alpha = mb("alpha") / ng,
                   ess_grad_D = mb("D") / ng, grad_per_s = ng / o$sec,
                   k = as.character(o$k %||% NA), dispersed = o$dispersed, event_rate = s$event_rate,
                   n_scans = s$n_scans)
  utils::write.table(fr, FITS, sep = ",", row.names = FALSE, col.names = !file.exists(FITS),
                     append = file.exists(FITS))
  keep <- o$diverging | (seq_len(nrow(M)) %% 4L == 0L)
  saveRDS(list(M = M[keep, , drop = FALSE], diverging = o$diverging[keep], chain = o$chain[keep],
               num_steps = o$num_steps[keep],
               U = if (is.null(o$U)) NULL else o$U[keep, , , drop = FALSE],
               weeks = wk, level = lev, rep = r, arm = arm, n_rescued = o$n_rescued),
          file.path(OUTDIR, "draws", sprintf("w%02d_lev%.2f_rep%02d_%s.rds", wk, lev, r, arm)),
          compress = "xz")
  cat(sprintf("   w%d lev %.2f rep %2d %-3s %s | %6.1fs | grad %8.0f | div %5d (%.2f%%) warm-div %4s | eps %.3g | depth %.1f | ESS/grad x1e3 beta %.2f alpha %.2f D %s | R-hat %.4f\n",
              wk, lev, r, arm, if (meets) "bar met" else "bar NOT", o$sec, ng, fr$n_div, fr$div_pct,
              format(fr$n_div_warmup), fr$step_size_mean, fr$depth_mean, 1e3 * fr$ess_grad_beta,
              1e3 * fr$ess_grad_alpha, if (is.na(fr$ess_grad_D)) "-" else sprintf("%.2f", 1e3 * fr$ess_grad_D),
              fr$max_rhat))
  if (isTRUE((o$n_rescued %||% 0) > 0)) cat(sprintf("      (%d stuck chain(s) restarted after warm-up)\n", o$n_rescued))
  for (rc in o$rescued) {
    hp <- unlist(rc$healthy_potential_energy) %||% rep(NA_real_, 3)
    rr <- data.frame(weeks = wk, level = lev, rep = r, arm = arm, chain = rc$chain,
                     step_ratio = rc$step_size / rc$source_step_size,
                     potential_energy = rc$potential_energy,
                     healthy_pe_min = hp[1], healthy_pe_median = hp[2], healthy_pe_max = hp[3],
                     density_rank = rc$density_rank %||% NA, max_abs_z = rc$max_abs_z %||% NA,
                     max_abs_z_site = rc$max_abs_z_site %||% NA,
                     suspect_mode = isTRUE(rc$suspect_mode), restarted = isTRUE(rc$restarted),
                     location_error = rc$location_error %||% NA)
    utils::write.table(rr, RESC, sep = ",", row.names = FALSE, col.names = !file.exists(RESC),
                       append = file.exists(RESC))
    cat(sprintf("      chain %d: step ratio %.2g, %.1f SDs out on %s, density rank %.3f -> %s\n",
                rc$chain, rr$step_ratio, rr$max_abs_z, rr$max_abs_z_site, rr$density_rank,
                if (isTRUE(rc$restarted)) "restarted" else "KEPT (possible second mode)"))
  }
}

cells <- c(lapply(seq_along(LEVELS), function(li) list(lev = LEVELS[li], wk = 6L, reps = REPS,
                                                     seed0 = 300000L + 1000L * li, arms = ARMS)),
           # seed0 = the main benchmark's sf_n200_w12 seeds (100000 + 1000 * 2 + r):
           # the very datasets on which the rotated arm diverged (replicates 1, 3, 5, 8, 17)
           if (W12_REPS > 0) list(list(lev = 0.3, wk = 12L, reps = W12_REPS, seed0 = 102000L,
                                       arms = W12_ARMS)))
for (cell in cells) {
  lev <- cell$lev; wk <- cell$wk
  for (r in seq_len(cell$reps)) {
    arms <- cell$arms[!(cell$arms == "CE" & !any(abs(CE_LEVELS - lev) < 1e-12))]
    todo <- arms[!vapply(arms, function(a) have(lev, r, a, wk), logical(1))]
    if (!length(todo)) next
    s <- simulate(lev, seed = cell$seed0 + r, weeks = wk)
    cat(sprintf("\n== scans every %d weeks, arm-B ks SD %.2f, rep %d: %d subjects, %.0f%% events, %.1f scans per subject\n",
                wk, lev, r, nrow(s$os), 100 * s$event_rate, s$n_scans))
    bd <- NULL
    for (a in todo) {
      o <- tryCatch({
        if (a == "K") {
          if (is.null(bd)) bd <- jx_fit(s, "A", r, lev, warmup = 5L, samples = 5L, bd = TRUE)$backend_data
          from_K(bd, r)
        } else {
          f <- jx_fit(s, a, r, lev, bd = (a == "A"))
          if (a == "A") bd <- f$backend_data
          if ((a %in% c("R", "C", "RF", "R90", "R95") || grepl("^N[0-9]*$", a)) &&
              !isTRUE(f$convergence$orthogonalize$rotation$applied))
            stop("rotation not applied")
          if (a == "C" && !isTRUE(f$convergence$orthogonalize$rotation$center_absorbable))
            stop("center_absorbable not applied")
          from_jx(f)
        }
      }, error = function(e) { cat("   lev", lev, "rep", r, a, "FAILED:", conditionMessage(e), "\n"); NULL })
      if (!is.null(o)) record(o, lev, r, a, s, wk)
    }
  }
}
cat("\ndone\n")
