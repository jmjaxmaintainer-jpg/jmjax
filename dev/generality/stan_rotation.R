# ==============================================================================
# dev/generality/stan_rotation.R - the rotation inside Stan (JCGS revision,
# "practical baselines"). Table 2's two mixed models (Orthodont: Gaussian LMM,
# random intercept and age slope; toenail: logistic GLMM, random intercept)
# written once in Stan (dev/generality/mixed_rot.stan), with Table 2's priors,
# and sampled by rstan - the engine brms uses - unrotated and rotated:
#   SU        unrotated, diagonal metric (Stan's default)
#   SR        rotated, diagonal metric
#   SU_dense  unrotated, dense metric over every coordinate (metric = "dense_e")
#   SR_dense  rotated, dense metric over every coordinate
# Stan has no block-dense metric, so the paper's R arm (a dense block on
# beta and U only) has no exact counterpart; SR is Table 2's R_diag, and the
# dense arms bracket it. The rotation's basis comes from the same code as
# Table 2's (mixed_models.py: absorbable_basis, householder_reflectors).
#
# Same engine, same model, same priors: SR against SU isolates the method
# from the implementation. Next to them, in one table: brms and rstanarm at
# their defaults (dev/jcgs_rev_baselines.R) and Table 2's NumPyro fits:
# dev/generality/ess_posterior.R puts them all in one table.
#
# Protocol: 4 chains in parallel on 4 cores, 1000 warm-up + 1000 draws,
# adapt_delta 0.8 (as Table 2); posterior::ess_bulk on every population
# parameter; gradients = leapfrog steps of warm-up and sampling;
# time = Stan's elapsed time (slowest chain, warm-up + sampling), model
# compiled once and timed separately.
#
#   Rscript dev/generality/stan_rotation.R
#   GEN_SEEDS=1 GEN_ARMS=SU,SR Rscript dev/generality/stan_rotation.R      # quick look
# Output (JR_OUTDIR, default ~/Documents/R/jmjax_results/jcgs_rev):
#   stan_rotation_params.csv, stan_rotation_fits.csv, stan_rotation_tables.md
# ==============================================================================
`%||%` <- function(a, b) if (is.null(a)) b else a
.envl <- function(nm, d) { v <- Sys.getenv(nm, ""); if (nzchar(v)) strsplit(v, ",", fixed = TRUE)[[1]] else d }
NSEED  <- as.integer(Sys.getenv("GEN_SEEDS", "5"))
# Run length. Defaults: Table 2's (1000 + 1000, no doubling). JR_MAX_DOUBLINGS > 0
# applies the protocol of jmjax 0.5.1: double the draws (same seed and warm-up)
# until every population parameter has R-hat < 1.01 and bulk and tail ESS > 400.
WARMUP <- as.integer(Sys.getenv("JR_WARMUP", "1000"))
SAMPLES <- as.integer(Sys.getenv("JR_SAMPLES", "1000"))
MAX_DBL <- as.integer(Sys.getenv("JR_MAX_DOUBLINGS", "0"))
ARMS   <- .envl("GEN_ARMS", c("SU", "SR", "SU_dense", "SR_dense"))
DATA   <- .envl("GEN_DATA", c("orthodont", "toenail"))
OUTDIR <- Sys.getenv("JR_OUTDIR", path.expand("~/Documents/R/jmjax_results/jcgs_rev"))
dir.create(OUTDIR, showWarnings = FALSE, recursive = TRUE)
for (pk in c("rstan", "posterior", "reticulate"))
  if (!requireNamespace(pk, quietly = TRUE)) stop("package '", pk, "' is required", call. = FALSE)
here <- local({ a <- grep("^--file=", commandArgs(FALSE), value = TRUE)
  if (length(a)) dirname(normalizePath(sub("^--file=", "", a[1]))) else "dev/generality" })

# The basis code of Table 2, run in jmjax's Python environment (numpy only).
reticulate::use_virtualenv("r-jmjax", required = TRUE)
mm <- reticulate::import_from_path("mixed_models", path = here)

load_data <- function(name) {
  d <- utils::read.csv(file.path(here, paste0(name, ".csv")))
  sid <- as.integer(factor(d$id))
  if (startsWith(name, "lmm")) {        # dev/generality/sim_lmm.R
    X <- cbind(intercept = 1, time = d$time, trt = d$trt, `time:trt` = d$time * d$trt)
    Z <- cbind(1, d$time); sc <- "trt"; gaussian <- 1L
  } else if (name == "orthodont") {
    X <- cbind(intercept = 1, age = d$age_c, male = d$male, `age:male` = d$age_c * d$male)
    Z <- cbind(1, d$age_c); sc <- "male"; gaussian <- 1L
  } else {
    X <- cbind(intercept = 1, trt = d$trt, time = d$time, `trt:time` = d$trt * d$time)
    Z <- cbind(rep(1, nrow(d))); sc <- "trt"; gaussian <- 0L
  }
  N <- max(sid)
  bas <- mm$absorbable_basis(unname(X), unname(Z), sid - 1L, N)
  Q <- bas[[1]]; k <- as.integer(bas[[2]])
  Vr <- mm$householder_reflectors(Q)
  list(X = X, Z = Z, sid = sid, N = N, y = d$y, gaussian = gaussian, sc = sc,
       k = k, Vr = matrix(Vr, nrow = N))
}
stan_data <- function(D, rotated) list(
  n = nrow(D$X), N = D$N, p = ncol(D$X), q = ncol(D$Z), X = unname(D$X), Z = unname(D$Z),
  sid = D$sid, gaussian = D$gaussian, y = as.numeric(D$y),
  yb = if (D$gaussian == 1) rep(0L, nrow(D$X)) else as.integer(D$y),
  k = if (rotated) D$k else 0L,
  Vr = if (rotated) D$Vr else matrix(0, D$N, 0))

if (identical(DATA, "lmm"))      # every simulated dataset written by sim_lmm.R
  DATA <- local({
    f <- sub("\\.csv$", "", basename(Sys.glob(file.path(here, "lmm_v*_r*.csv"))))
    v <- as.integer(sub("^lmm_v([0-9]+)_r.*$", "\\1", f)); r <- as.integer(sub("^.*_r([0-9]+)$", "\\1", f))
    f[order(v, r)] })
tc <- system.time(sm <- rstan::stan_model(file.path(here, "mixed_rot.stan")))
sec_compile <- as.numeric(tc[["elapsed"]])
cat(sprintf("mixed_rot.stan compiled in %.1f s\n", sec_compile))

P <- NULL; Fi <- NULL
for (name in DATA) {
  D <- load_data(name)
  cat(sprintf("\n== %s: N = %d subjects, %d obs, q = %d; k = %d absorbable directions\n",
              name, D$N, nrow(D$X), ncol(D$Z), D$k))
  for (s in seq_len(NSEED)) for (arm in ARMS) {
    rot <- startsWith(arm, "SR"); dense <- endsWith(arm, "_dense")
    for (att in 0:MAX_DBL) {
      ns <- SAMPLES * 2^att
      fit <- suppressWarnings(rstan::sampling(sm, data = stan_data(D, rot), chains = 4, cores = 4,
               iter = WARMUP + ns, warmup = WARMUP, seed = s, refresh = 0,
               control = list(adapt_delta = 0.8, metric = if (dense) "dense_e" else "diag_e")))
      A <- posterior::as_draws_array(as.array(fit))
      keep <- c(sprintf("beta[%d]", seq_len(ncol(D$X))), sprintf("sigma_b[%d]", seq_len(ncol(D$Z))),
                if (ncol(D$Z) == 2) "Lc[2,1]", if (D$gaussian == 1) "sigma_e[1]")
      A <- posterior::subset_draws(A, variable = keep)
      posterior::variables(A) <- c(colnames(D$X), sprintf("sigma_b%d", seq_len(ncol(D$Z)) - 1L),
                                   if (ncol(D$Z) == 2) "rho", if (D$gaussian == 1) "sigma_e")
      sm_ <- as.data.frame(posterior::summarise_draws(A, "mean", "sd", "ess_bulk", "ess_tail", "rhat"))
      met <- all(is.finite(sm_$rhat)) && max(sm_$rhat) < 1.01 && min(sm_$ess_bulk) > 400 &&
        min(sm_$ess_tail) > 400
      if (met) break
    }
    sp <- rstan::get_sampler_params(fit, inc_warmup = FALSE)
    grads <- sum(vapply(sp, function(x) sum(x[, "n_leapfrog__"]), numeric(1)))
    ndiv <- sum(vapply(sp, function(x) sum(x[, "divergent__"]), numeric(1)))
    sec <- max(rowSums(rstan::get_elapsed_time(fit)))
    spw <- rstan::get_sampler_params(fit, inc_warmup = TRUE)
    gch <- vapply(spw, function(x) sum(x[, "n_leapfrog__"]), numeric(1))   # per chain, warm-up + sampling
    us <- stats::median(1e6 * rowSums(rstan::get_elapsed_time(fit)) / gch)
    P <- rbind(P, data.frame(dataset = name, seed = s, arm = arm, sm_, stringsAsFactors = FALSE))
    e <- function(v) sm_$ess_bulk[sm_$variable == v]
    Fi <- rbind(Fi, data.frame(dataset = name, seed = s, arm = arm, k = if (rot) D$k else 0L,
      sec = sec, sec_compile = sec_compile, grads = grads, grads_total = sum(gch),
      us_per_grad = us, n_draws = 4 * ns, n_div = ndiv, attempt = att, meets_bar = met,
      samples_per_chain = ns,
      step_size = mean(vapply(sp, function(x) x[1, "stepsize__"], numeric(1))),
      steps_per_draw = grads / (4 * ns), max_rhat = max(sm_$rhat),
      ess_intercept = e("intercept"), ess_subject_constant = e(D$sc),
      min_ess_bulk = min(sm_$ess_bulk), min_param = sm_$variable[which.min(sm_$ess_bulk)],
      stringsAsFactors = FALSE))
    cat(sprintf("   seed %d %-8s %5.2fs | steps/draw %5.1f | intercept ESS/draw %.3f per 1000 grad %5.1f | min ESS/draw %.3f (%s) | R-hat %.3f | div %d\n",
                s, arm, sec, grads / (4 * ns), e("intercept") / (4 * ns), 1000 * e("intercept") / grads,
                min(sm_$ess_bulk) / (4 * ns), Fi$min_param[nrow(Fi)], max(sm_$rhat), as.integer(ndiv)))
    if (MAX_DBL > 0) cat(sprintf("      %s with %d draws per chain\n", if (met) "bar met" else "bar NOT met", ns))
  }
}
utils::write.csv(P, file.path(OUTDIR, "stan_rotation_params.csv"), row.names = FALSE)
utils::write.csv(Fi, file.path(OUTDIR, "stan_rotation_fits.csv"), row.names = FALSE)

# ---- tables ----------------------------------------------------------------------
# The Stan arms here; dev/generality/ess_posterior.R puts them in one table with
# Table 2's NumPyro fits and brms / rstanarm at their defaults.
mi <- function(x) { x <- x[is.finite(x)]; if (!length(x)) return("-")
  q <- signif(stats::quantile(x, c(0.25, 0.5, 0.75), names = FALSE), 3)
  sprintf("%s [%s, %s]", q[2], q[1], q[3]) }
L <- c("# The rotation in Stan (rstan, Table 2's priors)", "",
       "Median [IQR] over seeds. Gradients: warm-up + sampling. Time: Stan's elapsed time (slowest chain).", "",
       "| dataset | arm | fits | us/grad | sec | intercept ESS/draw | intercept per 1000 grad | subject-constant per 1000 grad | min ESS/draw | min per 1000 grad | min ESS/s | max R-hat | divergences |",
       "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
for (name in unique(Fi$dataset)) for (a in ARMS) {
  X <- Fi[Fi$dataset == name & Fi$arm == a, ]; if (!nrow(X)) next
  L <- c(L, sprintf("| %s | %s | %d | %s | %s | %s | %s | %s | %s | %s | %s | %.3f | %d |", name, a,
    nrow(X), mi(X$us_per_grad), mi(X$sec), mi(X$ess_intercept / X$n_draws),
    mi(1000 * X$ess_intercept / X$grads_total), mi(1000 * X$ess_subject_constant / X$grads_total),
    mi(X$min_ess_bulk / X$n_draws), mi(1000 * X$min_ess_bulk / X$grads_total),
    mi(X$min_ess_bulk / X$sec), max(X$max_rhat), as.integer(sum(X$n_div))))
}
# Paired within Stan, by seed: the method alone
L <- c(L, "", "Paired ratios within Stan (same engine, model and priors), median [IQR] over seeds:", "",
       "| dataset | ratio | intercept per draw | intercept per grad | intercept per s | min per draw | min per grad | min per s |",
       "|---|---|---:|---:|---:|---:|---:|---:|")
for (name in unique(Fi$dataset)) for (pr in list(c("SR", "SU"), c("SR_dense", "SU_dense"), c("SR_dense", "SU"))) {
  a <- Fi[Fi$dataset == name & Fi$arm == pr[1], ]; b <- Fi[Fi$dataset == name & Fi$arm == pr[2], ]
  m <- merge(a, b, by = "seed"); if (!nrow(m)) next
  r <- function(num, den) mi(num / den)
  L <- c(L, sprintf("| %s | %s/%s | %s | %s | %s | %s | %s | %s |", name, pr[1], pr[2],
    r(m$ess_intercept.x, m$ess_intercept.y),
    r(m$ess_intercept.x / m$grads_total.x, m$ess_intercept.y / m$grads_total.y),
    r(m$ess_intercept.x / m$sec.x, m$ess_intercept.y / m$sec.y),
    r(m$min_ess_bulk.x, m$min_ess_bulk.y),
    r(m$min_ess_bulk.x / m$grads_total.x, m$min_ess_bulk.y / m$grads_total.y),
    r(m$min_ess_bulk.x / m$sec.x, m$min_ess_bulk.y / m$sec.y)))
}
writeLines(L, file.path(OUTDIR, "stan_rotation_tables.md")); cat(L, sep = "\n")
