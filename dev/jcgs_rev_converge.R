# ==============================================================================
# dev/jcgs_rev_converge.R - runs to convergence for the JCGS revision
# (JCGS-26-952, AE points 2, 4 and 5). Single-marker joint model of the
# paper: dev/sim_joint.R data, y ~ time + age + sex, random intercept and
# slope, penalized-spline baseline hazard, Surv(time, event) ~ trt, value
# association.
#
# PROTOCOL (as for jmjax 0.5.1, dev/bench_m1_common.R): 4 chains in parallel
# (JMJAX_NUM_DEVICES >= 4); 2000 warm-up and 4000 draws per chain, doubled
# (same seed, same warm-up length) up to BM_MAX_DOUBLINGS = 2 times until
# every reported parameter - beta, alpha, gamma, the random-effects
# covariance D and sigma_e - has rank-normalized split R-hat < 1.01 and bulk
# and tail ESS > 400 (posterior::rhat, ess_bulk, ess_tail on the raw draws,
# chains kept apart). The attempt that meets it is reported; runs that never
# do are kept (meets_bar = FALSE) and left out of the ESS tables.
# Wall time: warm-up + sampling, JAX compilation INCLUDED; compilation is
# also estimated per fit (a 5 + 5 run of the same model and data).
# Gradients: leapfrog steps of warm-up and sampling (control$count_warmup_steps).
#
# PARTS (JR_PART, comma-separated; default all three):
#   core    AE 5. The paper's 10 core designs (about 9 or 17 visits x
#           rho 0 / 0.3 / 0.6 / 0.9 at N = 300; N = 150, 600 at 9 visits and
#           rho 0.3), arms A and R, 10 seeds. Table 1 from converged runs.
#   alpha   AE 4. Arm AD (unrotated, dense mass block on beta only) on the
#           9-visit core designs with rho 0, 0.3 and 0.9 (A and R come from
#           the core part), and A, R, AD on the 9-visit stress design
#           (N = 100, rho 0.95). JR_ALPHA_RHO06=1 adds rho 0.6.
#   swept   AE 2. The four 35-visit stress cells (N 50 / 100 x rho 0.3 / 0.95)
#           with arms A, R and S (the swept variant with its exact
#           correction) in the single-marker implementation, and MA, MR, MC
#           in the multi-marker implementation with one marker, which is
#           where partial centering (control$center_absorbable) exists.
#           Compare within an implementation: S against R and A, MC
#           against MR and MA.
#
# ARMS
#   A    unrotated                        rotate_absorbable = FALSE
#   R    rotated (the default)            rotate_absorbable + dense_mass_generator_beta
#   AD   unrotated, dense block on beta   rotate_absorbable = FALSE, dense_mass_beta
#   S    swept + rotation, beta reported through its exact correction
#        (beta_corrected)                 orthogonalize_b + orthogonalize_rotate_all
#   MA, MR, MC  A, R and R with the absorbable block centred (W = U L'),
#        fitted by the multi-marker code with one marker
#        (jmjax:::.jm_fit_multi; its priors differ slightly from the
#        single-marker code's, so compare within an implementation only)
#
# DATA. sim_joint(n, seed = 9000 + s, k_extra = 2, rho, sigma_e = 0.3,
# sigma_b1 = 0.3, visit_gap): the paper's generator and seeds, so seeds 1-3
# are the datasets of the submitted Tables 1 and S1. MCMC seed s.
#
# OUTPUT (JR_OUTDIR, default ~/Documents/R/jmjax_results/jcgs_rev):
#   hardware.txt, fits.csv (one row per fit: time, gradients, step size,
#   tree depth, divergences, min ESS per block), params.csv (one row per fit
#   x parameter), tables.md
#
# USAGE (resumable: rerun the same command after an interruption):
#   JMJAX_NUM_DEVICES=4 caffeinate -i Rscript dev/jcgs_rev_converge.R
#   JR_PART=core JR_SEEDS=1 JR_DESIGNS=base_se0.3_rho0.30_n300 BM_WARMUP=200 \
#     BM_SAMPLES=200 BM_MAX_DOUBLINGS=0 JR_ARMS=A,R,AD,S,MA,MR,MC \
#     JR_OUTDIR=/tmp/jr_smoke Rscript dev/jcgs_rev_converge.R   # smoke test
#   JR_TABLES_ONLY=1 Rscript dev/jcgs_rev_converge.R            # tables from the CSVs
# ==============================================================================

local({
  a <- grep("^--file=", commandArgs(FALSE), value = TRUE)
  here <- if (length(a)) dirname(normalizePath(sub("^--file=", "", a[1]))) else "dev"
  source(file.path(here, "bench_m1_common.R"), local = globalenv())
  source(file.path(here, "sim_joint.R"), local = globalenv())
})

PARTS   <- .envl("JR_PART", c("core", "alpha", "swept"))
NSEED   <- .envi("JR_SEEDS", 10L)
ONLY_D  <- .envl("JR_DESIGNS", character(0))      # restrict to these design labels
ONLY_A  <- .envl("JR_ARMS", character(0))         # restrict to these arms
OUTDIR  <- Sys.getenv("JR_OUTDIR", path.expand("~/Documents/R/jmjax_results/jcgs_rev"))
dir.create(OUTDIR, showWarnings = FALSE, recursive = TRUE)
FITS <- file.path(OUTDIR, "fits.csv"); PARS <- file.path(OUTDIR, "params.csv")

VISIT_GAP <- c(base = 1.0, dense = 0.5, vdense = 0.25)
COVS  <- c("age", "sex")
LFORM <- y ~ time + age + sex
SFORM <- survival::Surv(time, event) ~ trt

design <- function(visits, rho, n) data.frame(visits = visits, rho = rho, n = as.integer(n),
  label = sprintf("%s_se0.3_rho%.2f_n%d", visits, rho, as.integer(n)), stringsAsFactors = FALSE)
CORE <- rbind(design(rep(c("base", "dense"), each = 4), rep(c(0, 0.3, 0.6, 0.9), 2), 300),
              design("base", 0.3, c(150, 600)))
ALPHA_CORE <- design("base", c(0, 0.3, 0.9, if (nzchar(Sys.getenv("JR_ALPHA_RHO06"))) 0.6), 300)
ALPHA_STRESS <- design("base", 0.95, 100)
SWEPT <- design("vdense", rep(c(0.3, 0.95), each = 2), rep(c(50, 100), 2))

jobs <- NULL
addj <- function(part, D, arms) for (i in seq_len(nrow(D))) for (s in seq_len(NSEED))
  jobs <<- rbind(jobs, data.frame(part = part, D[i, ], seed = s, arm = arms,
                                  stringsAsFactors = FALSE, row.names = NULL))
if ("core" %in% PARTS)  addj("core", CORE, c("A", "R"))
if ("alpha" %in% PARTS) { addj("alpha", ALPHA_CORE, "AD"); addj("alpha", ALPHA_STRESS, c("A", "R", "AD")) }
if ("swept" %in% PARTS) addj("swept", SWEPT, c("A", "R", "S", "MA", "MR", "MC"))
if (length(ONLY_D)) jobs <- jobs[jobs$label %in% ONLY_D, , drop = FALSE]
if (length(ONLY_A)) jobs <- jobs[jobs$arm %in% ONLY_A, , drop = FALSE]

# ---- fitting -------------------------------------------------------------------
arm_control <- function(arm, seed, warmup, samples) {
  ctl <- list(n_interior_knots = 5, spline_prior = "penalized", dense_mass_spline = TRUE,
              rw2_implementation = "vectorized", num_warmup = warmup, num_samples = samples,
              num_chains = CHAINS, seed = seed, progress_bar = FALSE,
              count_warmup_steps = TRUE, return_b_draws = FALSE)
  switch(arm,
    A = , MA = { ctl$rotate_absorbable <- FALSE },
    R = , MR = { ctl$rotate_absorbable <- TRUE; ctl$dense_mass_generator_beta <- TRUE },
    MC = { ctl$rotate_absorbable <- TRUE; ctl$dense_mass_generator_beta <- TRUE
           ctl$center_absorbable <- TRUE },
    AD = { ctl$rotate_absorbable <- FALSE; ctl$dense_mass_beta <- TRUE },
    S  = { ctl$orthogonalize_b <- TRUE; ctl$orthogonalize_rotate_all <- TRUE },
    stop("unknown arm ", arm, call. = FALSE))
  ctl
}
is_multi <- function(arm) startsWith(arm, "M")

simulate <- function(d, seed) sim_joint(n = d$n, seed = 9000L + seed, k_extra = 2L, rho = d$rho,
                                        sigma_e = 0.3, sigma_b1 = 0.3,
                                        visit_gap = VISIT_GAP[[d$visits]])
fit_arm <- function(sim, arm, seed, warmup, samples) {
  ctl <- arm_control(arm, seed, warmup, samples)
  suppressMessages(if (is_multi(arm)) {
    jmjax:::.jm_fit_multi(list(y = LFORM), SFORM, sim$data_long, sim$data_surv, "id", "time",
                          "spline-PH-mcmc", list(y = ~ time), NULL, NULL, ctl)
  } else {
    jm_fit(long_formula = LFORM, surv_formula = SFORM, data_long = sim$data_long,
           data_surv = sim$data_surv, id_var = "id", time_var = "time",
           method = "spline-PH-mcmc", random_effects = "intercept_slope",
           random_formula = ~ time, control = ctl)
  })
}
mat <- function(v) {                     # draws x k
  if (is.null(v)) return(NULL)
  if (is.list(v)) { k <- length(unlist(v[[1]]))
    return(matrix(vapply(v, function(z) as.numeric(unlist(z)), numeric(k)), ncol = k, byrow = TRUE)) }
  m <- as.matrix(v); storage.mode(m) <- "double"; m
}
dmat <- function(s0, s1, r) cbind(`D[1, 1]` = s0^2, `D[2, 1]` = s0 * s1 * r, `D[2, 2]` = s1^2)

# The reported parameters, with the same names in both implementations.
draws_of <- function(f, arm, sim) {
  ps <- f$posterior_samples
  if (is_multi(arm)) {
    v <- function(nm) as.numeric(unlist(ps[[nm]]))
    bm <- f$model_info$beta_map
    B <- sapply(bm$name, v); colnames(B) <- paste0("beta_", bm$term)
    G <- grep("^gamma_[0-9]+$", names(ps), value = TRUE)
    G <- if (length(G)) { x <- sapply(G, v); colnames(x) <- "gamma_trt"; x } else NULL
    M <- cbind(B, alpha = v(f$model_info$alpha_names[1]), G,
               dmat(v("sigma_b0"), v("sigma_b1"), v("rho_0_1")),
               sigma_e = v(f$model_info$sigma_e_names[1]))
  } else {
    B <- mat(if (arm == "S") ps[["beta_corrected"]] else ps[["beta"]])
    if (is.null(B)) stop("arm ", arm, ": no reportable beta in the fit", call. = FALSE)
    colnames(B) <- paste0("beta_", colnames(stats::model.matrix(LFORM, sim$data_long)))
    sb <- mat(ps[["sigma_b"]])
    G <- mat(ps[["gamma"]]); if (!is.null(G)) colnames(G) <- "gamma_trt"
    M <- cbind(B, alpha = mat(ps[["alpha"]])[, 1], G,
               dmat(sb[, 1], sb[, 2], mat(ps[["rho"]])[, 1]), sigma_e = mat(ps[["sigma_e"]])[, 1])
  }
  colnames(M) <- sub("^beta_\\(Intercept\\)$", "beta_intercept", colnames(M))
  M
}
check_arm <- function(f, arm) {
  rot <- f$convergence$orthogonalize$rotation
  if (arm %in% c("R", "MR", "MC") && !isTRUE(rot$applied))
    stop("arm ", arm, ": rotation not applied", call. = FALSE)
  if (arm %in% c("A", "AD", "MA") && isTRUE(rot$applied))
    stop("arm ", arm, ": rotation applied in an unrotated arm", call. = FALSE)
  if (arm == "MC" && !isTRUE(rot$center_absorbable))
    stop("arm MC: center_absorbable not applied", call. = FALSE)
}

run_fit <- function(sim, arm, seed) {
  for (att in 0:MAX_DBL) {
    f <- fit_arm(sim, arm, seed, WARMUP, SAMPLES * 2^att)
    check_arm(f, arm)
    M <- draws_of(f, arm, sim)
    obj <- list(draws = M, chains = CHAINS, n_per_chain = SAMPLES * 2^att)
    dg <- diag_draws(obj)
    cv <- f$convergence; bc <- cv$by_chain
    out <- list(M = M, dg = dg, attempt = att, meets = meets_bar(dg),
                sec = as.numeric(cv$sampling_time_sec %||% NA),
                n_grad_warmup = as.numeric(cv$n_grad_warmup %||% NA),
                n_grad_sampling = as.numeric(cv$n_grad_sampling %||% NA),
                n_div = as.numeric(cv$n_divergences %||% NA),
                n_div_warmup = as.numeric(cv$n_div_warmup %||% NA),
                step = as.numeric(unlist(bc$step_size)),
                steps = as.numeric(unlist(bc$mean_num_steps)),
                depth = as.numeric(unlist(bc$mean_tree_depth)),
                n_rescued = length(cv$rescued_chains))
    rm(f)
    if (out$meets) break
  }
  out
}
compile_sec <- function(sim, arm) {
  f <- suppressWarnings(fit_arm(sim, arm, 1L, 5L, 5L))
  as.numeric(f$convergence$sampling_time_sec)
}

block_of_par <- function(p) ifelse(p == "beta_intercept", "intercept",
                            ifelse(p == "beta_time", "time",
                            ifelse(grepl("^beta_", p), "covariates",
                            ifelse(p == "alpha", "alpha",
                            ifelse(p == "gamma_trt", "gamma",
                            ifelse(grepl("^D\\[", p), "Sigma",
                            ifelse(p == "sigma_e", "sigma_e", "other")))))))
BLOCKS <- c("intercept", "time", "covariates", "alpha", "gamma", "Sigma", "sigma_e")

FIT_COLS <- c("part", "design", "visits", "rho", "n", "seed", "arm", "attempt", "meets_bar",
              "draws_per_chain", "chains", "sec", "sec_compile", "n_grad_warmup", "n_grad_sampling",
              "n_div", "n_div_warmup", "step_size_mean", "step_size_min", "step_size_max",
              "mean_steps", "mean_tree_depth", "n_rescued", "mean_visits", "max_rhat",
              "min_ess_tail", paste0("ess_", BLOCKS), "ess_all")
PAR_COLS <- c("part", "design", "seed", "arm", "attempt", "param", "block", "est", "sd",
              "q025", "q975", "ess_bulk", "ess_tail", "rhat")

done_keys <- function() {
  if (!file.exists(FITS)) return(character(0))
  d <- utils::read.csv(FITS, stringsAsFactors = FALSE)
  if (!identical(names(d), FIT_COLS)) stop(FITS, " has a different column layout; move it aside",
                                           call. = FALSE)
  paste(d$design, d$seed, d$arm)
}
append_csv <- function(x, file) utils::write.table(x, file, sep = ",", row.names = FALSE,
  col.names = !file.exists(file), append = file.exists(file))

# ---- run -----------------------------------------------------------------------------
if (!nzchar(Sys.getenv("JR_TABLES_ONLY"))) {
  write_hardware(OUTDIR)
  cat(sprintf("precision:        %s\n", jmjax:::.backend_precision()),
      file = file.path(OUTDIR, "hardware.txt"), append = TRUE)
  cat(sprintf("JCGS revision runs: %d fits (parts %s) -> %s\n", nrow(jobs),
              paste(PARTS, collapse = ", "), OUTDIR))
  have <- done_keys()
  sim_cache <- list(); comp_cache <- list()
  for (r in seq_len(nrow(jobs))) {
    j <- jobs[r, ]
    if (paste(j$label, j$seed, j$arm) %in% have) next
    key <- paste(j$label, j$seed)
    if (is.null(sim_cache[[key]])) sim_cache <- setNames(list(simulate(j, j$seed)), key)
    sim <- sim_cache[[key]]
    ck <- paste(j$label, j$arm)
    if (is.null(comp_cache[[ck]])) comp_cache[[ck]] <- tryCatch(compile_sec(sim, j$arm),
                                                                error = function(e) NA_real_)
    o <- tryCatch(run_fit(sim, j$arm, j$seed), error = function(e) {
      msg <- conditionMessage(e)
      if (grepl("not applied|applied in an unrotated", msg)) stop(msg, call. = FALSE)
      cat(sprintf("  [%s seed %d %s] FAILED: %s\n", j$label, j$seed, j$arm, msg)); NULL })
    if (is.null(o)) next
    bl <- block_of_par(colnames(o$M))
    eb <- vapply(BLOCKS, function(b) if (any(bl == b)) min(o$dg$ess_bulk[bl == b]) else NA_real_,
                 numeric(1))
    fr <- data.frame(part = j$part, design = j$label, visits = j$visits, rho = j$rho, n = j$n,
                     seed = j$seed, arm = j$arm, attempt = o$attempt, meets_bar = o$meets,
                     draws_per_chain = SAMPLES * 2^o$attempt, chains = CHAINS, sec = o$sec,
                     sec_compile = comp_cache[[ck]], n_grad_warmup = o$n_grad_warmup,
                     n_grad_sampling = o$n_grad_sampling, n_div = o$n_div,
                     n_div_warmup = o$n_div_warmup, step_size_mean = mean(o$step),
                     step_size_min = min(o$step), step_size_max = max(o$step),
                     mean_steps = mean(o$steps), mean_tree_depth = mean(o$depth),
                     n_rescued = o$n_rescued, mean_visits = mean(table(sim$data_long$id)),
                     max_rhat = max(o$dg$rhat), min_ess_tail = min(o$dg$ess_tail),
                     t(setNames(eb, paste0("ess_", BLOCKS))), ess_all = min(o$dg$ess_bulk),
                     stringsAsFactors = FALSE, check.names = FALSE)
    qs <- apply(o$M, 2, stats::quantile, probs = c(0.025, 0.975), names = FALSE)
    pr <- data.frame(part = j$part, design = j$label, seed = j$seed, arm = j$arm,
                     attempt = o$attempt, param = colnames(o$M), block = bl,
                     est = colMeans(o$M), sd = apply(o$M, 2, stats::sd), q025 = qs[1, ],
                     q975 = qs[2, ], ess_bulk = o$dg$ess_bulk, ess_tail = o$dg$ess_tail,
                     rhat = o$dg$rhat, stringsAsFactors = FALSE, row.names = NULL)
    append_csv(fr[, FIT_COLS], FITS); append_csv(pr[, PAR_COLS], PARS)
    cat(sprintf("  [%3d/%d] %-6s %-24s seed %2d %-3s %s x%d | %6.1fs | ESS/s int %7.1f time %7.1f alpha %6.1f all %6.1f | eps %.3g depth %.1f | div %d\n",
                r, nrow(jobs), j$part, j$label, j$seed, j$arm,
                if (o$meets) "bar met" else "bar NOT", 2^o$attempt, o$sec,
                eb[["intercept"]] / o$sec, eb[["time"]] / o$sec, eb[["alpha"]] / o$sec,
                min(o$dg$ess_bulk) / o$sec, mean(o$step), mean(o$depth), as.integer(o$n_div)))
  }
}

# ---- tables ----------------------------------------------------------------------------
if (!file.exists(FITS)) stop("no results in ", FITS, call. = FALSE)
FT <- utils::read.csv(FITS, stringsAsFactors = FALSE)
FT$grad <- FT$n_grad_warmup + FT$n_grad_sampling
FT$draws <- FT$draws_per_chain * FT$chains
ok <- FT[FT$meets_bar, ]
paired <- function(X, num, den, v, part = NULL) {
  a <- X[X$arm == num, ]; b <- X[X$arm == den, ]
  m <- merge(a, b, by = c("design", "seed"))
  m <- m[is.finite(m[[paste0(v, ".x")]]) & is.finite(m[[paste0(v, ".y")]]), ]
  list(n = nrow(m), r = m[[paste0(v, ".x")]] / m[[paste0(v, ".y")]])
}
# For the paired tables a fit of either arm must meet the bar; arms A and R of
# the alpha part's core designs come from the core part.
L <- c("# JCGS revision: runs to convergence", "",
       "Median [IQR] over seeds. ESS = posterior::ess_bulk, smallest over the block's parameters;",
       "per second of wall time (warm-up + sampling, compilation included); per gradient = per",
       "leapfrog step of warm-up and sampling. Only fits meeting the bar (every reported parameter",
       "R-hat < 1.01, bulk and tail ESS > 400) enter ESS columns; paired ratios need both fits.", "")
fmt <- function(x) mi(x)
per_s <- function(X, b) X[[paste0("ess_", b)]] / X$sec

if (any(FT$part == "core")) {
  # Table 1 of the paper: ESS per gradient (warm-up included) leads - the
  # method; per second (method and engine) is the secondary column.
  # Ratios: median [IQR] of the per-seed ratios R/A (the paper's convention).
  C <- ok[ok$part == "core", ]; Fc <- FT[FT$part == "core", ]
  per_g <- function(X, b) 1000 * X[[paste0("ess_", b)]] / X$grad
  rr <- function(X, b, f) { p <- paired(transform(X, v = f(X, b)), "R", "A", "v"); fmt(p$r) }
  L <- c(L, "## Core grid (AE 5): ESS per 1000 gradients, arms A and R", "",
         "| design | mean visits | fits meeting bar A / R | draws/chain A | intercept A | intercept R | R/A | time A | time R | R/A | alpha R/A | Sigma R/A | min over all R/A | per second: intercept R/A | time R/A | min over all R/A |",
         "|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
  for (d in unique(Fc$design)) {
    X <- C[C$design == d, ]; Y <- Fc[Fc$design == d, ]
    L <- c(L, sprintf("| %s | %.1f | %d / %d | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |",
      d, mean(Y$mean_visits), sum(Y$meets_bar & Y$arm == "A"), sum(Y$meets_bar & Y$arm == "R"),
      paste(sort(unique(X$draws_per_chain[X$arm == "A"])), collapse = "/"),
      fmt(per_g(X[X$arm == "A", ], "intercept")), fmt(per_g(X[X$arm == "R", ], "intercept")),
      rr(X, "intercept", per_g),
      fmt(per_g(X[X$arm == "A", ], "time")), fmt(per_g(X[X$arm == "R", ], "time")), rr(X, "time", per_g),
      rr(X, "alpha", per_g), rr(X, "Sigma", per_g), rr(X, "all", per_g),
      rr(X, "intercept", per_s), rr(X, "time", per_s), rr(X, "all", per_s)))
  }
  allr <- function(b, f) { p <- paired(transform(C, v = f(C, b)), "R", "A", "v")
    sprintf("%.2f [%.2f, %.2f] (median [IQR] over %d pairs; range %.2f-%.2f)",
            stats::median(p$r), stats::quantile(p$r, 0.25), stats::quantile(p$r, 0.75), p$n,
            min(p$r), max(p$r)) }
  L <- c(L, "", sprintf("All core designs, R/A per gradient: intercept %s; time %s; alpha %s; min over all %s.",
                        allr("intercept", per_g), allr("time", per_g), allr("alpha", per_g), allr("all", per_g)),
         sprintf("Per second: intercept %s; time %s; alpha %s; min over all %s.",
                 allr("intercept", per_s), allr("time", per_s), allr("alpha", per_s), allr("all", per_s)), "")
}

if (any(FT$part %in% c("core", "alpha"))) {
  X <- ok[ok$design %in% unique(FT$design[FT$part == "alpha"]), ]
  if (nrow(X)) {
    X$alpha_per_draw <- X$ess_alpha / X$draws; X$alpha_per_kgrad <- 1000 * X$ess_alpha / X$grad
    X$alpha_per_s <- X$ess_alpha / X$sec
    L <- c(L, "## Why alpha can lose (AE 4): adaptation against geometry", "",
           "Step size: adapted, mean over chains. Steps: mean leapfrog steps per draw (sampling).",
           "Per draw / per 1000 gradients: alpha's bulk ESS (gradients of warm-up and sampling).", "",
           "| design | arm | fits | step size | steps per draw | tree depth | alpha ESS per draw | alpha ESS per 1000 grad | alpha ESS/s |",
           "|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for (d in unique(X$design)) for (a in c("A", "R", "AD")) {
      Y <- X[X$design == d & X$arm == a, ]; if (!nrow(Y)) next
      L <- c(L, sprintf("| %s | %s | %d | %s | %s | %s | %s | %s | %s |", d, a, nrow(Y),
        fmt(Y$step_size_mean), fmt(Y$mean_steps), fmt(Y$mean_tree_depth),
        fmt(Y$alpha_per_draw), fmt(Y$alpha_per_kgrad), fmt(Y$alpha_per_s)))
    }
    L <- c(L, "", "Paired ratios against A, median [IQR]:", "",
           "| design | ratio | pairs | step size | steps per draw | alpha ESS per draw | alpha ESS per grad | alpha ESS/s |",
           "|---|---|---:|---:|---:|---:|---:|---:|")
    for (d in unique(X$design)) for (a in c("R", "AD")) {
      Y <- X[X$design == d, ]
      p <- lapply(c("step_size_mean", "mean_steps", "alpha_per_draw", "alpha_per_kgrad", "alpha_per_s"),
                  function(v) paired(Y, a, "A", v))
      if (!p[[1]]$n) next
      L <- c(L, sprintf("| %s | %s/A | %d | %s | %s | %s | %s | %s |", d, a, p[[1]]$n,
                        fmt(p[[1]]$r), fmt(p[[2]]$r), fmt(p[[3]]$r), fmt(p[[4]]$r), fmt(p[[5]]$r)))
    }
    L <- c(L, "")
  }
}

if (any(FT$part == "swept")) {
  X <- ok[ok$part == "swept", ]; Fs <- FT[FT$part == "swept", ]
  X$us_per_grad <- 1e6 * X$sec / X$grad
  L <- c(L, "## Partial centering against the swept variant (AE 2)", "",
         "Single-marker code: A, R, S (swept, exact correction). Multi-marker code with one marker:",
         "MA, MR, MC (centred absorbable block). beta = smallest over intercept and time slope.", "",
         "| design | arm | fits meeting bar | divergent draws (fits with any) | us per gradient | beta ESS/s | beta ESS per 1000 grad | alpha ESS/s | alpha per 1000 grad | Sigma ESS/s | Sigma per 1000 grad |",
         "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
  X$beta_ess <- pmin(X$ess_intercept, X$ess_time)
  for (d in unique(Fs$design)) for (a in c("A", "R", "S", "MA", "MR", "MC")) {
    Y <- X[X$design == d & X$arm == a, ]; Z <- Fs[Fs$design == d & Fs$arm == a, ]
    if (!nrow(Z)) next
    L <- c(L, sprintf("| %s | %s | %d / %d | %d (%d) | %s | %s | %s | %s | %s | %s | %s |", d, a,
      nrow(Y), nrow(Z), as.integer(sum(Z$n_div, na.rm = TRUE)), sum(Z$n_div > 0, na.rm = TRUE),
      fmt(Y$us_per_grad), fmt(Y$beta_ess / Y$sec), fmt(1000 * Y$beta_ess / Y$grad),
      fmt(Y$ess_alpha / Y$sec), fmt(1000 * Y$ess_alpha / Y$grad),
      fmt(Y$ess_Sigma / Y$sec), fmt(1000 * Y$ess_Sigma / Y$grad)))
  }
  X$beta_s <- X$beta_ess / X$sec; X$alpha_s <- X$ess_alpha / X$sec; X$Sigma_s <- X$ess_Sigma / X$sec
  L <- c(L, "", "Paired ESS/s ratios within an implementation, median [IQR]:", "",
         "| design | ratio | pairs | beta | alpha | Sigma |", "|---|---|---:|---:|---:|---:|")
  for (d in unique(X$design)) for (pr in list(c("R", "A"), c("S", "R"), c("S", "A"),
                                              c("MR", "MA"), c("MC", "MR"), c("MC", "MA"))) {
    Y <- X[X$design == d, ]
    p <- lapply(c("beta_s", "alpha_s", "Sigma_s"), function(v) paired(Y, pr[1], pr[2], v))
    if (!p[[1]]$n) next
    L <- c(L, sprintf("| %s | %s/%s | %d | %s | %s | %s |", d, pr[1], pr[2], p[[1]]$n,
                      fmt(p[[1]]$r), fmt(p[[2]]$r), fmt(p[[3]]$r)))
  }
  L <- c(L, "")
}
writeLines(L, file.path(OUTDIR, "tables.md")); cat(L, sep = "\n")
