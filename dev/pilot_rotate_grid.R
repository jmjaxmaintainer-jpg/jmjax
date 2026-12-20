# ==============================================================================
# dev/pilot_rotate_grid.R - test the predictions of vignette Section 4.10
#
# WHAT THIS IS. Section 4.10 of vignette("jmjax-reparameterization") proves
# the rotation exact and, from a closed-form model (dev/theory_rotation_toy.py),
# predicts WHEN and roughly HOW MUCH it helps. This script checks those
# predictions with real NUTS fits of the full joint model, sampled variance
# components and survival submodel included - exactly what the closed-form
# check leaves out.
#
# ARMS (all with the penalized-spline baseline hazard used by every pilot):
#   A         default fit (reference; reports beta itself)
#   D         orthogonalize_b0
#   D_rot     D + orthogonalize_b0_rotate   (intercept-only, random completion)
#   D_rotall  D + orthogonalize_rotate_all  (every column, Householder)
#   E         orthogonalize_b
#   E_rot0    E + orthogonalize_b0_rotate
#   E_rotall  E + orthogonalize_rotate_all
#   E_rotall_dense  E_rotall + dense_mass_generator (dense block on b_gen_U)
#   A_rotdense  NO sweep: rotate_absorbable + dense_mass_generator_beta
#             (dense block on beta and b_gen_U). Reports the ordinary beta,
#             like A. In the closed-form check it matched or beat
#             sweep + rotation; this arm tests whether that survives sampled
#             variance components, which is what decides whether the sweep
#             (and beta_corrected) is needed at all.
#
# GRID. Cells vary what Section 4.10 says the gain depends on:
#   visits   - sim_joint's visit_gap: "base" = 1.0 (up to 11 visits, the
#              pilots' design), "dense" = 0.5 (up to 21), "sparse" = 2.0
#   sigma_e  - 0.3 (pilots) or 0.8 (noisier: less per-subject information)
#   rho      - generating intercept-slope correlation, 0 / 0.3 / 0.6 / 0.9
#   n        - 300, plus 150 and 600 in the N-invariance cells
# Default ("core") grid: visits in {base, dense} x sigma_e = 0.3 x all four
# rho at n = 300, plus n in {150, 600} at base / 0.3 / rho = 0.3 - 10 cells.
# ROT_GRID=full adds sparse visits and sigma_e = 0.8 (24 cells + 2).
# ROT_GRID=stress: 6 cells aimed at the rotation's predicted weak spots -
# very dense follow-up ("vdense", visit_gap 0.25, up to 41 visits) with
# n = 50 or 100, and rho = 0.95. Use a separate ROT_OUT.
#
# PREDICTIONS BEING TESTED (Section 4.10, under its table):
#   P1  beta_corrected[intercept]: D_rot and D_rotall >> D. D_rot's gain is
#       reduced at intermediate rho with dense visits; D_rotall's is not.
#   P2  beta_corrected[time] under orthogonalize_b: E_rot0 ~ E except at
#       large rho; E_rotall >> E at every rho.
#   P3  gains roughly independent of n.
#   P4  gains smaller with sparse visits / sigma_e = 0.8 (less per-subject
#       information), never below ~1x.
#   Not predicted by the theory, recorded here: wall time and mean
#   leapfrog steps per iteration (fit$convergence$mean_num_steps).
#
# USAGE (resumable; appends one row per fit x quantity to ROT_OUT):
#   Rscript dev/pilot_rotate_grid.R                          # core grid, 2 seeds
#   ROT_SEEDS=4 ROT_GRID=full caffeinate -i Rscript dev/pilot_rotate_grid.R
#   ROT_ARMS=D,D_rot,D_rotall Rscript dev/pilot_rotate_grid.R
# Rough cost at n = 300: ~15-25 s per fit; core grid, 9 arms, 2 seeds is
# 180 fits, roughly 1-1.5 h. Dense-visit and n = 600 cells cost more.
# A quick first look: ROT_ARMS=A,D,D_rotall,E,E_rotall,A_rotdense ROT_SEEDS=1
#
# ROT_GRID=q1: RANDOM INTERCEPT ONLY (q = 1). Data simulated with no random
# slope (sigma_b1 = 0) and fitted with random_effects = "intercept". Arms A
# (unrotated) and A_rotdense (the default) only - the sweep arms need q >= 2.
# 7 cells: visits {base, dense, vdense} x n {100, 300} at sigma_e = 0.3,
# plus base / sigma_e = 0.8 / n = 300. Also records the subject-constant
# covariate `age`, which the rotation should help like the intercept; the
# time slope has no absorbable direction at q = 1 and should stay near 1x.
#   ROT_GRID=q1 ROT_SEEDS=3 ROT_OUT=dev/pilot_rotate_q1.csv \
#     caffeinate -i Rscript dev/pilot_rotate_grid.R      # 42 fits, ~20-30 min
# ==============================================================================

# JCGS REVISION (jmjax 0.6.0). ESS and R-hat are posterior's (ess_bulk,
# ess_tail, rhat on the raw draws, chains kept apart) - the paper's one
# estimator - instead of NumPyro's. Every fit also records its gradients
# (leapfrog steps of warm-up and sampling, control$count_warmup_steps), the
# adapted step size and the mean tree depth, so efficiency is reported per
# gradient (the method) as well as per second (the method and the engine).
# The result files have new columns; write them to a new ROT_OUT.
suppressPackageStartupMessages(library(jmjax))
if (!requireNamespace("posterior", quietly = TRUE))
  stop("package 'posterior' is required (install.packages('posterior'))", call. = FALSE)
`%||%` <- function(a, b) if (is.null(a)) b else a

.self <- sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE))
.gen <- if (length(.self)) file.path(dirname(.self[1]), "sim_joint.R") else "dev/sim_joint.R"
if (!file.exists(.gen)) .gen <- "dev/sim_joint.R"
if (!file.exists(.gen)) stop("cannot find sim_joint.R next to this script", call. = FALSE)
source(.gen)
source(file.path(dirname(.gen), "jcgs_diag.R"))

.envi <- function(nm, d) {
  v <- suppressWarnings(as.integer(Sys.getenv(nm, "")))
  if (length(v) == 1L && is.finite(v) && v > 0) v else d
}
.envc <- function(nm, d) {
  v <- Sys.getenv(nm, "")
  if (nzchar(v)) strsplit(v, ",", fixed = TRUE)[[1]] else d
}

SEEDS   <- .envi("ROT_SEEDS", 2L)
WARMUP  <- .envi("ROT_WARMUP", 500L)
SAMPLES <- .envi("ROT_SAMPLES", 1000L)
CHAINS  <- .envi("ROT_CHAINS", 2L)
K_EXTRA <- .envi("ROT_K_EXTRA", 2L)
stopifnot(K_EXTRA <= 3L)   # COVS below names only age/sex/trt
GRID    <- Sys.getenv("ROT_GRID", "core")
Q1      <- identical(GRID, "q1")
OUT     <- Sys.getenv("ROT_OUT", "dev/pilot_rotate_grid.csv")
ARMS    <- .envc("ROT_ARMS", if (Q1) c("A", "A_rotdense") else
                   c("A", "D", "D_rot", "D_rotall", "E", "E_rot0",
                     "E_rotall", "E_rotall_dense", "A_rotdense"))
if (Q1 && !all(ARMS %in% c("A", "A_rotdense")))
  stop("ROT_GRID=q1 supports arms A and A_rotdense only (the sweep needs q >= 2)",
       call. = FALSE)

VISIT_GAP <- c(sparse = 2.0, base = 1.0, dense = 0.5, vdense = 0.25)

if (Q1) {
  cells <- rbind(
    expand.grid(visits = c("base", "dense", "vdense"), sigma_e = 0.3, rho = 0,
                n = c(100L, 300L), stringsAsFactors = FALSE),
    data.frame(visits = "base", sigma_e = 0.8, rho = 0, n = 300L,
               stringsAsFactors = FALSE))
} else if (identical(GRID, "stress")) {
  # The two regimes vignette Section 5.2 says are hardest for the no-sweep
  # rotation: few subjects each carrying a lot of information (the fixed
  # dense block cannot follow the ridge's sigma_b-dependence, residual
  # ~ sqrt(information / N)), and strongly correlated random effects (the
  # ridge also moves with rho, which that argument does not cover).
  cells <- rbind(
    expand.grid(visits = "vdense", sigma_e = 0.3, rho = c(0.3, 0.95),
                n = c(50L, 100L), stringsAsFactors = FALSE),
    data.frame(visits = c("base", "dense"), sigma_e = 0.3, rho = 0.95,
               n = c(100L, 300L), stringsAsFactors = FALSE))
} else {
  cells <- if (identical(GRID, "full")) {
    expand.grid(visits = c("sparse", "base", "dense"), sigma_e = c(0.3, 0.8),
                rho = c(0, 0.3, 0.6, 0.9), n = 300L, stringsAsFactors = FALSE)
  } else {
    expand.grid(visits = c("base", "dense"), sigma_e = 0.3,
                rho = c(0, 0.3, 0.6, 0.9), n = 300L, stringsAsFactors = FALSE)
  }
  cells <- rbind(cells, data.frame(visits = "base", sigma_e = 0.3, rho = 0.3,
                                   n = c(150L, 600L), stringsAsFactors = FALSE))
}
# Two decimals for rho in the stress grid (0.95); one elsewhere, so the
# labels in existing core/full result files still match on resume.
cells$cell <- sprintf(if (identical(GRID, "stress")) "%s_se%.1f_rho%.2f_n%d"
                      else "%s_se%.1f_rho%.1f_n%d",
                      cells$visits, cells$sigma_e, cells$rho, cells$n)
# ROT_CELLS=<first k> keeps only the first k cells (smoke runs)
if (nzchar(Sys.getenv("ROT_CELLS")))
  cells <- utils::head(cells, as.integer(Sys.getenv("ROT_CELLS")))

COVS  <- c("age", "sex", "trt")[seq_len(K_EXTRA)]
LFORM <- stats::as.formula(paste("y ~ time +", paste(COVS, collapse = " + ")))

# draws x k matrix from a list-of-draws site. matrix(byrow = TRUE) rather
# than t(vapply(...)): for a scalar site (k = 1, e.g. alpha) vapply returns
# a plain vector and t() would give a 1 x draws matrix.
as_draws <- function(v) {
  if (is.null(v)) return(NULL)
  if (is.list(v)) {
    k <- length(unlist(v[[1]]))
    return(matrix(vapply(v, function(z) as.numeric(unlist(z)), numeric(k)),
                  ncol = k, byrow = TRUE))
  }
  m <- as.matrix(v); storage.mode(m) <- "double"; m
}
# posterior's diagnostics per column of a draws x k matrix whose rows are
# chain-major (chain 1's draws, then chain 2's, ...), as jm_fit returns them.
site_diag <- function(M, nc) {
  n <- nrow(M) / nc
  per <- function(f) vapply(seq_len(ncol(M)), function(j)
    suppressWarnings(f(matrix(M[, j], nrow = n, ncol = nc))), numeric(1))
  list(ess = per(posterior::ess_bulk), ess_tail = per(posterior::ess_tail),
       rhat = per(posterior::rhat))
}

arm_control <- function(arm, seed) {
  ctl <- list(n_interior_knots = 5, spline_prior = "penalized",
              rw2_implementation = "vectorized", dense_mass_spline = TRUE,
              num_warmup = WARMUP, num_samples = SAMPLES, num_chains = CHAINS,
              seed = seed, progress_bar = FALSE, count_warmup_steps = TRUE)
  if (startsWith(arm, "D")) ctl$orthogonalize_b0 <- TRUE
  if (startsWith(arm, "E")) ctl$orthogonalize_b  <- TRUE
  if (arm %in% c("D_rot", "E_rot0"))     ctl$orthogonalize_b0_rotate  <- TRUE
  if (arm %in% c("D_rotall", "E_rotall", "E_rotall_dense"))
    ctl$orthogonalize_rotate_all <- TRUE
  if (arm == "E_rotall_dense") ctl$dense_mass_generator <- TRUE
  if (arm == "A_rotdense") { ctl$rotate_absorbable <- TRUE
                             ctl$dense_mass_generator_beta <- TRUE }
  # A is the UNROTATED fit. The rotation became the default after this
  # study, so A must opt out explicitly to stay the same arm.
  if (arm == "A") ctl$rotate_absorbable <- FALSE
  ctl
}

EXPECTED_COLS <- c("cell", "visits", "sigma_e", "rho", "n", "seed", "arm",
                   "quantity", "est", "sd", "ess", "rhat", "ess_per_sec",
                   "sec", "mean_num_steps", "n_divergences", "max_rhat_all",
                   "mean_visits", "ess_tail", "grads", "ess_per_kgrad",
                   "step_size", "tree_depth")

fit_one <- function(cl, arm, seed) {
  sim <- sim_joint(n = cl$n, seed = 9000L + seed, k_extra = K_EXTRA,
                   rho = cl$rho, sigma_e = cl$sigma_e,
                   sigma_b1 = if (Q1) 0 else 0.3,
                   visit_gap = VISIT_GAP[[cl$visits]])
  f <- jm_fit(
    long_formula = LFORM,
    surv_formula = survival::Surv(time, event) ~ trt,
    data_long = sim$data_long, data_surv = sim$data_surv,
    id_var = "id", time_var = "time",
    method = "spline-PH-mcmc",
    random_effects = if (Q1) "intercept" else "intercept_slope",
    random_formula = if (Q1) ~ 1 else ~ time, control = arm_control(arm, seed))

  cv   <- f$convergence
  secs <- as.numeric(cv$sampling_time_sec %||% NA_real_)
  mns  <- as.numeric(cv$mean_num_steps %||% NA_real_)
  ndiv <- as.numeric(cv$n_divergences %||% NA_real_)
  grads <- as.numeric(cv$n_grad_warmup %||% NA_real_) + as.numeric(cv$n_grad_sampling %||% NA_real_)
  step <- mean(as.numeric(unlist(cv$by_chain$step_size)))
  depth <- mean(as.numeric(unlist(cv$by_chain$mean_tree_depth)))
  # max R-hat over every population parameter, posterior's estimator
  mrh  <- jcgs_fit_diag(f, CHAINS)$max_rhat_all
  if (grepl("rot", arm)) {
    rot <- cv$orthogonalize$rotation
    if (is.null(rot) || !isTRUE(rot$applied))
      stop("arm ", arm, ": rotation not applied - is the installed backend current?",
           call. = FALSE)
  }
  mv <- mean(table(sim$data_long$id))

  Xd <- stats::model.matrix(LFORM, sim$data_long)
  i0 <- match("(Intercept)", colnames(Xd)); it <- match("time", colnames(Xd))
  ia <- match("age", colnames(Xd))
  ps <- f$posterior_samples
  # A and A_rotdense (no sweep) report beta itself; every other arm
  # reports beta_corrected.
  M <- if (startsWith(arm, "A")) as_draws(ps[["beta"]]) else as_draws(ps[["beta_corrected"]])
  if (is.null(M)) stop("arm ", arm, " returned no reportable beta", call. = FALSE)
  d <- site_diag(M[, c(i0, it, if (Q1) ia), drop = FALSE], CHAINS)
  AL <- as_draws(ps[["alpha"]])
  da <- site_diag(AL, CHAINS)

  mk <- function(q, x, ess, rhat, ess_tail) data.frame(
    cell = cl$cell, visits = cl$visits, sigma_e = cl$sigma_e, rho = cl$rho,
    n = cl$n, seed = seed, arm = arm, quantity = q,
    est = mean(x), sd = stats::sd(x), ess = ess, rhat = rhat,
    ess_per_sec = ess / secs, sec = secs, mean_num_steps = mns,
    n_divergences = ndiv, max_rhat_all = mrh, mean_visits = mv,
    ess_tail = ess_tail, grads = grads, ess_per_kgrad = 1000 * ess / grads,
    step_size = step, tree_depth = depth, stringsAsFactors = FALSE)
  out <- rbind(mk("intercept", M[, i0], d$ess[1], d$rhat[1], d$ess_tail[1]),
               mk("time",      M[, it], d$ess[2], d$rhat[2], d$ess_tail[2]),
               mk("alpha",     AL[, 1], da$ess[1], da$rhat[1], da$ess_tail[1]))
  if (Q1) out <- rbind(out, mk("age", M[, ia], d$ess[3], d$rhat[3], d$ess_tail[3]))
  out
}

# ---- resume -----------------------------------------------------------------
done <- if (file.exists(OUT)) utils::read.csv(OUT, stringsAsFactors = FALSE) else NULL
if (!is.null(done) && !identical(names(done), EXPECTED_COLS))
  stop(OUT, " exists with a different column layout; set ROT_OUT to a new file",
       call. = FALSE)
is_done <- function(cell, arm, seed) !is.null(done) &&
  any(done$cell == cell & done$arm == arm & done$seed == seed)

# arm varies fastest, so a partial run still has every arm for the cells
# it reached - ratios need matched arms, not a complete grid.
jobs <- expand.grid(arm = ARMS, seed = seq_len(SEEDS), i = seq_len(nrow(cells)),
                    stringsAsFactors = FALSE)
# ROT_SUMMARY_ONLY=1: fit nothing; summarise every arm already in ROT_OUT
# (e.g. the D arms, run on seed 1 only, together with A).
SUMMARY_ONLY <- nzchar(Sys.getenv("ROT_SUMMARY_ONLY"))
if (SUMMARY_ONLY) jobs <- jobs[0, , drop = FALSE]
cat(sprintf("rotation grid: %d cells x %d arms x %d seeds = %d fits (%s grid) -> %s\n",
            nrow(cells), length(ARMS), SEEDS, nrow(jobs), GRID, OUT))
for (r in seq_len(nrow(jobs))) {
  cl <- cells[jobs$i[r], ]; a <- jobs$arm[r]; s <- jobs$seed[r]
  if (is_done(cl$cell, a, s)) next
  t0 <- Sys.time()
  rows <- tryCatch(fit_one(cl, a, s), error = function(e) {
    msg <- conditionMessage(e)
    if (grepl("not applied|installed backend", msg)) stop(msg, call. = FALSE)
    cat(sprintf("  [%s %s seed %d] FAILED: %s\n", cl$cell, a, s, msg)); NULL })
  if (is.null(rows)) next
  utils::write.table(rows[, EXPECTED_COLS], OUT, sep = ",", row.names = FALSE,
                     col.names = !file.exists(OUT), append = file.exists(OUT))
  cat(sprintf("  [%3d/%d] %-26s %-9s seed %d  %5.1fs  ESS per 1000 grad: int %6.2f time %6.2f | ess/s int %7.1f time %7.1f\n",
              r, nrow(jobs), cl$cell, a, s,
              as.numeric(difftime(Sys.time(), t0, units = "secs")),
              rows$ess_per_kgrad[1], rows$ess_per_kgrad[2],
              rows$ess_per_sec[1], rows$ess_per_sec[2]))
}

# ---- summary ----------------------------------------------------------------
if (!file.exists(OUT)) stop("no results in ", OUT, " - every fit failed?", call. = FALSE)
R <- utils::read.csv(OUT, stringsAsFactors = FALSE)
if (SUMMARY_ONLY) ARMS <- union(ARMS, unique(R$arm))
R <- R[R$arm %in% ARMS & R$cell %in% cells$cell, , drop = FALSE]
# PAIRED gate: a fit fails if its population R-hat OR the reported
# estimand's own R-hat exceeds 1.05; a failing fit removes that
# (cell, seed) for EVERY arm, so each ratio compares the same seeds.
# Dropping rows per arm would keep only A's well-mixed seeds and bias
# every "X/A" ratio.
R$fail <- is.na(R$max_rhat_all) | R$max_rhat_all > 1.05 | is.na(R$rhat) | R$rhat > 1.05
bad_fit <- unique(R[R$fail, c("cell", "seed", "arm")])
if (nrow(bad_fit)) {
  cat("\nR-hat gate (<= 1.05): failing fits per arm\n")
  print(table(bad_fit$arm))
  key <- paste(R$cell, R$seed)
  R <- R[!key %in% paste(bad_fit$cell, bad_fit$seed), , drop = FALSE]
  cat(sprintf("dropped %d (cell, seed) pairs from all arms\n",
              length(unique(paste(bad_fit$cell, bad_fit$seed)))))
}

if (!nrow(R)) {
  cat("\nNo (cell, seed) pair passed the R-hat gate - no ratios to summarise.\n")
  quit(save = "no", status = 0)
}

METRIC <- Sys.getenv("ROT_METRIC", "grad")      # summary ratios per gradient (default) or per second
R$eff <- if (identical(METRIC, "sec")) R$ess_per_sec else R$ess_per_kgrad
cat(sprintf("\nRatios below: ESS per %s; median over seeds of the paired per-seed ratio\n",
            if (identical(METRIC, "sec")) "second" else "gradient"))
agg <- stats::aggregate(cbind(eff, ess_per_sec, sec, mean_num_steps) ~ cell + arm + quantity,
                        data = R, FUN = function(x) mean(x, na.rm = TRUE),
                        na.action = stats::na.pass)
# The paper's convention: the median over seeds of the PAIRED per-seed ratio
# (same cell, same simulated data, same seed). Until 20 Dec 2026 this was the
# ratio of the arms' mean efficiencies, which the paper does not use.
ratio <- function(cell, q, num, den) {
  x <- R[R$cell == cell & R$quantity == q & R$arm == num, c("seed", "eff")]
  y <- R[R$cell == cell & R$quantity == q & R$arm == den, c("seed", "eff")]
  m <- merge(x, y, by = "seed")
  m <- m[is.finite(m$eff.x) & is.finite(m$eff.y) & m$eff.y > 0, , drop = FALSE]
  if (nrow(m)) stats::median(m$eff.x / m$eff.y) else NA_real_
}
show <- function(title, q, pairs) {
  cat("\n", title, "\n", sep = "")
  cat(sprintf("%-26s", "cell"), sprintf("%12s", names(pairs)), "\n", sep = "")
  for (cc in cells$cell) {
    v <- vapply(pairs, function(p) ratio(cc, q, p[1], p[2]), numeric(1))
    cat(sprintf("%-26s", cc), sprintf("%12s", ifelse(is.na(v), "-", sprintf("%.2fx", v))),
        "\n", sep = "")
  }
}
show("reported intercept (beta_corrected; beta for A and A_rotdense), efficiency ratios (P1, P3, P4)", "intercept",
     list("D/A" = c("D", "A"), "D_rot/D" = c("D_rot", "D"),
          "D_rotall/D" = c("D_rotall", "D"), "E_rotall/E" = c("E_rotall", "E"),
          "E_rall_d/E" = c("E_rotall_dense", "E"), "A_rotd/A" = c("A_rotdense", "A"),
          "A_rotd/E_ra" = c("A_rotdense", "E_rotall")))
show("reported time coefficient (beta_corrected; beta for A and A_rotdense), efficiency ratios (P2)", "time",
     list("E/A" = c("E", "A"), "E_rot0/E" = c("E_rot0", "E"),
          "E_rotall/E" = c("E_rotall", "E"), "E_rall_d/E" = c("E_rotall_dense", "E"),
          "A_rotd/A" = c("A_rotdense", "A"), "A_rotd/E_ra" = c("A_rotdense", "E_rotall")))
show("alpha (negative control: should stay near 1x)", "alpha",
     list("D_rotall/D" = c("D_rotall", "D"), "E_rotall/E" = c("E_rotall", "E"),
          "A_rotd/A" = c("A_rotdense", "A")))
if (Q1) show("q = 1: subject-constant covariate age (should gain like the intercept)", "age",
             list("A_rotd/A" = c("A_rotdense", "A")))

cat("\nCost: mean seconds and leapfrog steps per iteration (not predicted by the theory)\n")
cost <- agg[agg$quantity == "intercept", c("cell", "arm", "sec", "mean_num_steps")]
cost <- cost[order(cost$cell, match(cost$arm, ARMS)), ]
print(cost, row.names = FALSE, digits = 3)

cat("\nCorrectness: |mean(rotated) - mean(unrotated)| / sd, same cell and seed (should be small)\n")
for (pr in list(c("D_rot", "D"), c("D_rotall", "D"), c("E_rot0", "E"), c("E_rotall", "E"),
                c("E_rotall_dense", "E"), c("A_rotdense", "A"))) {
  x <- merge(R[R$arm == pr[1], c("cell", "seed", "quantity", "est", "sd")],
             R[R$arm == pr[2], c("cell", "seed", "quantity", "est", "sd")],
             by = c("cell", "seed", "quantity"))
  if (nrow(x)) cat(sprintf("  %-9s vs %-2s: median %.3f, max %.3f (%d pairs)\n", pr[1], pr[2],
                           stats::median(abs(x$est.x - x$est.y) / x$sd.y),
                           max(abs(x$est.x - x$est.y) / x$sd.y), nrow(x)))
}
