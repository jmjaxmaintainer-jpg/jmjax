# ==============================================================================
# dev/bench_m2_jmpost.R - jmjax 0.6.0 against jmpost (Stan) on simulated
# tumor-growth / overall-survival data (Milestone 2, Phase C).
#
# DATA come from jmpost's own simulators (SimJointData with
# SimLongitudinalSteinFojo / SimLongitudinalGSF and SimSurvivalWeibullPH),
# so the data-generating process is jmpost's, not ours: two arms in one
# study, arm-specific means and SDs for the rate (and phi) parameters,
# independent log-normal random effects, proportional error
# (scaled_variance = TRUE), hazard linked to the current SLD (identity
# link), Weibull baseline with jmpost's covariates cov_cat and cov_cont.
# Scans at t = 0 and every 6 or 12 weeks up to 3 years; only scans before
# death or censoring are used. Time in years.
#
# THE SAME MODEL in both packages:
#   jmpost: LongitudinalSteinFojo / LongitudinalGSF(scaled_variance = TRUE),
#           SurvivalWeibullPH(), Link(linkIdentity()); centred = FALSE (its
#           default, non-centred) or TRUE.
#   jmjax:  nl_marker(sld ~ sf / gsf, params: ks, kg (, phi) ~ arm,
#           error = "proportional"), baseline = "weibull", value association,
#           Surv ~ cov_cat + cov_cont, re_structure = "diagonal",
#           re_sd_by = arm for ks, kg (, phi).
#   jmpost's arm cell means mu_ks[A], mu_ks[B] are jmjax's beta_ks_0 and
#   beta_ks_0 + beta_ks_1, a fixed linear map; ESS is computed on the cell
#   means for both. Priors are each package's defaults (not identical).
#
# ARMS: R jmjax rotated (default) | A jmjax unrotated | P jmpost default
#       (non-centred) | PC jmpost centred.
#
# PROTOCOL (as for jmjax 0.5.1, dev/bench_m1_common.R): 4 chains in parallel
# on 4 cores (jmjax: 4 JAX CPU devices; jmpost: parallel_chains = 4);
# 2000 warm-up and 4000 draws per chain, doubled (up to 4x) until every
# reported parameter (cell means = beta, link = alpha, omegas = D, sigma)
# has R-hat < 1.01 and bulk and tail ESS > 400; posterior::ess_bulk on raw
# draws; wall time per fit (jmjax: JIT compilation included and also
# estimated separately; jmpost: model$sample(), its one-time CmdStan
# compilation timed and reported separately).
#
# PARTS (BM_PART):
#   efficiency  BM_REPS (20) replicates of every design: model sf/gsf x
#               n 200/500 x scans every 6/12 weeks, all arms
#   coverage    100 replicates of sf, n = 200, 6-weekly scans, arm R
#               (replicates 1..20 shared with the efficiency part)
#   ode         sf through diffrax (sf_ode) against the closed form, arm R,
#               5 replicates of sf, n = 200, 6-weekly
#
# OUTPUT (BM_OUTDIR, default ~/Documents/R/jmjax_results/m2):
#   hardware.txt, m2.csv (one row per fit x parameter), m2_fits.csv (one row
#   per fit: time, divergences, s-g correlation, solver failures, ...),
#   m2_tables.md
#
# USAGE (resumable):
#   JMJAX_NUM_DEVICES=4 caffeinate -i Rscript dev/bench_m2_jmpost.R
#   BM_PART=efficiency BM_DESIGNS=sf_n200_w6 BM_REPS=1 BM_SAMPLES=500 BM_WARMUP=500 \
#     BM_MAX_DOUBLINGS=0 BM_OUTDIR=/tmp/m2_smoke Rscript dev/bench_m2_jmpost.R   # quick look
# ==============================================================================

local({
  a <- grep("^--file=", commandArgs(FALSE), value = TRUE)
  here <- if (length(a)) dirname(normalizePath(sub("^--file=", "", a[1]))) else "dev"
  source(file.path(here, "bench_m1_common.R"), local = globalenv())
})
for (p in c("jmpost", "cmdstanr", "posterior", "dplyr"))
  if (!requireNamespace(p, quietly = TRUE)) stop("package '", p, "' is required", call. = FALSE)
suppressPackageStartupMessages(library(jmpost))

PART    <- .envl("BM_PART", c("efficiency", "coverage", "ode"))
DESIGNS <- .envl("BM_DESIGNS", c("sf_n200_w6", "sf_n200_w12", "sf_n500_w6", "sf_n500_w12",
                                 "gsf_n200_w6", "gsf_n200_w12", "gsf_n500_w6", "gsf_n500_w12"))
ARMS    <- .envl("BM_ARMS", c("R", "A", "P", "PC"))
NREP    <- .envi("BM_REPS", 20L)
NREP_COV <- .envi("BM_REPS_COV", 100L)
NREP_ODE <- .envi("BM_REPS_ODE", 5L)
COV_DESIGN <- Sys.getenv("BM_COV_DESIGN", "sf_n200_w6")
OUTDIR  <- Sys.getenv("BM_OUTDIR", path.expand("~/Documents/R/jmjax_results/m2"))
dir.create(OUTDIR, showWarnings = FALSE, recursive = TRUE)
CSV <- file.path(OUTDIR, "m2.csv"); FITS <- file.path(OUTDIR, "m2_fits.csv")
write_hardware(OUTDIR)
cat(sprintf("jmpost %s | cmdstanr %s | CmdStan %s\n", utils::packageVersion("jmpost"),
            utils::packageVersion("cmdstanr"), cmdstanr::cmdstan_version()),
    file = file.path(OUTDIR, "hardware.txt"), append = TRUE)

# ---- truth and simulation (jmpost's simulators) -------------------------------
TRUTH <- list(mu_b = log(60), mu_s = log(c(0.6, 0.4)), mu_g = log(c(0.25, 0.35)),
              mu_phi = stats::qlogis(c(0.4, 0.6)), omega_b = 0.2, omega_s = c(0.2, 0.3),
              omega_g = c(0.2, 0.3), omega_phi = c(0.2, 0.3), sigma = 0.1,
              link = 0.02, lambda = 0.1, gamma = 1.2, beta_cont = 0.2,
              beta_cat = c(A = 0, B = -0.4, C = 0.2))
parse_design <- function(d) {
  p <- strsplit(d, "_", fixed = TRUE)[[1]]
  list(model = p[1], n = as.integer(sub("n", "", p[2])), weeks = as.integer(sub("w", "", p[3])))
}
simulate_design <- function(d, seed) {
  set.seed(seed)
  times <- seq(0, 3, by = d$weeks / 52)
  lm <- if (d$model == "sf") {
    SimLongitudinalSteinFojo(times = times, sigma = TRUTH$sigma, mu_s = TRUTH$mu_s,
                             mu_g = TRUTH$mu_g, mu_b = TRUTH$mu_b, omega_b = TRUTH$omega_b,
                             omega_s = TRUTH$omega_s, omega_g = TRUTH$omega_g,
                             link_identity = TRUTH$link, scaled_variance = TRUE)
  } else {
    SimLongitudinalGSF(times = times, sigma = TRUTH$sigma, mu_s = TRUTH$mu_s, mu_g = TRUTH$mu_g,
                       mu_b = TRUTH$mu_b, mu_phi = TRUTH$mu_phi, omega_b = TRUTH$omega_b,
                       omega_s = TRUTH$omega_s, omega_g = TRUTH$omega_g,
                       omega_phi = TRUTH$omega_phi, link_identity = TRUTH$link,
                       scaled_variance = TRUE)
  }
  sv <- SimSurvivalWeibullPH(lambda = TRUTH$lambda, gamma = TRUTH$gamma, time_max = 3,
                             time_step = 1 / 365, lambda_censor = 1 / 9000,
                             beta_cont = TRUTH$beta_cont, beta_cat = TRUTH$beta_cat)
  sim <- SimJointData(design = list(SimGroup(d$n / 2, "Arm-A", "Study-X"),
                                    SimGroup(d$n / 2, "Arm-B", "Study-X")),
                      longitudinal = lm, survival = sv, .silent = TRUE)
  os <- as.data.frame(sim@survival); ld <- as.data.frame(sim@longitudinal)
  ld <- ld[ld$observed, c("subject", "arm", "study", "time", "sld")]
  os$id <- match(os$subject, os$subject); ld$id <- match(ld$subject, os$subject)
  list(os = os, ld = ld, event_rate = mean(os$event), n_scans = nrow(ld) / nrow(os))
}

# Quantities compared (same scale in both packages), by block.
qnames <- function(model) {
  pr <- c("ks", "kg", if (model == "gsf") "phi")
  c("beta_mu_bsld", as.vector(outer(pr, c("A", "B"), function(p, a) sprintf("beta_mu_%s_%s", p, a))),
    "alpha_link", "D[omega_bsld]",
    as.vector(outer(pr, c("A", "B"), function(p, a) sprintf("D[omega_%s_%s]", p, a))),
    "sigma_e_sld")
}
truth_of <- function(model) {
  pr <- c("ks", "kg", if (model == "gsf") "phi")
  mu <- list(ks = TRUTH$mu_s, kg = TRUTH$mu_g, phi = TRUTH$mu_phi)
  om <- list(ks = TRUTH$omega_s, kg = TRUTH$omega_g, phi = TRUTH$omega_phi)
  v <- c(TRUTH$mu_b, unlist(lapply(c(1, 2), function(a) sapply(pr, function(p) mu[[p]][a]))),
         TRUTH$link, TRUTH$omega_b, unlist(lapply(c(1, 2), function(a) sapply(pr, function(p) om[[p]][a]))),
         TRUTH$sigma)
  nm <- c("beta_mu_bsld", unlist(lapply(c("A", "B"), function(a) sprintf("beta_mu_%s_%s", pr, a))),
          "alpha_link", "D[omega_bsld]",
          unlist(lapply(c("A", "B"), function(a) sprintf("D[omega_%s_%s]", pr, a))), "sigma_e_sld")
  stats::setNames(v, nm)[qnames(model)]
}

# ---- jmjax -----------------------------------------------------------------------
fit_jmjax <- function(s, model, arm, seed, warmup, samples, kind = model) {
  pr <- c("ks", "kg", if (model == "gsf") "phi")
  ctl <- list(num_warmup = warmup, num_samples = samples, num_chains = CHAINS, seed = seed,
              progress_bar = FALSE, re_structure = "diagonal", return_b_draws = FALSE,
              re_sd_by = list(var = "arm", effects = paste0("sld:", pr)))
  if (arm == "A") ctl$rotate_absorbable <- FALSE
  f <- suppressMessages(jm_bayes(
    nl_marker(stats::as.formula(paste("sld ~", kind)),
              params = stats::setNames(rep(list(~ arm), length(pr)), pr), error = "proportional"),
    survival::Surv(time, event) ~ cov_cat + cov_cont, s$ld, s$os, id_var = "id",
    time_var = "time", baseline = "weibull", functional_forms = "value", control = ctl))
  ps <- f$posterior_samples; v <- function(nm) as.numeric(unlist(ps[[nm]]))
  lv <- levels(factor(s$os$arm))
  cols <- list(beta_mu_bsld = v("beta_sld_bsld_0"))
  Dc <- list(`D[omega_bsld]` = v("sigma_b0"))
  for (j in seq_along(pr)) {
    p <- pr[j]; base <- v(sprintf("beta_sld_%s_0", p)); eff <- v(sprintf("beta_sld_%s_1", p))
    cols[[sprintf("beta_mu_%s_A", p)]] <- base
    cols[[sprintf("beta_mu_%s_B", p)]] <- base + eff
    Dc[[sprintf("D[omega_%s_A]", p)]] <- v(sprintf("sigma_b%d", j))
    Dc[[sprintf("D[omega_%s_B]", p)]] <- v(sprintf("sigma_b%d_%s", j, lv[2]))
  }
  M <- do.call(cbind, c(cols, list(alpha_link = v("alpha_sld")), Dc, list(sigma_e_sld = v("sigma_e_sld"))))
  M <- M[, qnames(model), drop = FALSE]
  cv <- f$convergence
  pc <- cv$nl_param_corr$sld
  list(draws = M, chains = CHAINS, n_per_chain = samples, sec = cv$sampling_time_sec,
       mean_num_steps = cv$mean_num_steps %||% NA_real_, n_div = cv$n_divergences %||% NA_real_,
       rotation_k = cv$orthogonalize$rotation$k %||% NA, sg_corr = pc[["ks~kg"]]$median %||% NA_real_,
       ode_fail = sum(unlist(cv$ode_failures_at_draws)) %||% NA_real_,
       map_used = isTRUE(cv$init$used))
}

# ---- jmpost ----------------------------------------------------------------------
jmpost_model <- function(model, centred) {
  lm <- if (model == "sf") LongitudinalSteinFojo(scaled_variance = TRUE, centred = centred) else
    LongitudinalGSF(scaled_variance = TRUE, centred = centred)
  JointModel(longitudinal = lm, survival = SurvivalWeibullPH(), link = Link(linkIdentity()))
}
COMPILE <- list()
fit_jmpost <- function(s, model, centred, seed, warmup, samples) {
  jm <- jmpost_model(model, centred)
  key <- paste(model, centred)
  if (is.null(COMPILE[[key]])) {
    COMPILE[[key]] <<- as.numeric(system.time(suppressMessages(compileStanModel(jm)))[["elapsed"]])
  }
  dat <- DataJoint(
    subject = DataSubject(data = s$os, subject = "subject", arm = "arm", study = "study"),
    survival = DataSurvival(data = s$os, formula = Surv(time, event) ~ cov_cat + cov_cont),
    longitudinal = DataLongitudinal(data = s$ld, formula = sld ~ time))
  tm <- system.time(mp <- suppressMessages(suppressWarnings(sampleStanModel(
    jm, data = dat, iter_warmup = warmup, iter_sampling = samples, chains = CHAINS,
    parallel_chains = CHAINS, seed = seed, refresh = 0, show_messages = FALSE))))
  fit <- cmdstanr::as.CmdStanMCMC(mp)
  pfx <- if (model == "sf") "lm_sf_" else "lm_gsf_"
  pr <- c("ks", "kg", if (model == "gsf") "phi")
  vars <- c(paste0(pfx, "mu_bsld[1]"), paste0(pfx, "omega_bsld[1]"), paste0(pfx, "sigma"),
            "link_identity",
            unlist(lapply(pr, function(p) paste0(pfx, c("mu_", "omega_"), p, rep(c("[1]", "[2]"), each = 2)))))
  arr <- fit$draws(vars, format = "draws_array")
  g <- function(v) as.vector(arr[, , v])
  cols <- list(beta_mu_bsld = g(paste0(pfx, "mu_bsld[1]")))
  Dc <- list(`D[omega_bsld]` = g(paste0(pfx, "omega_bsld[1]")))
  for (p in pr) {
    cols[[sprintf("beta_mu_%s_A", p)]] <- g(sprintf("%smu_%s[1]", pfx, p))
    cols[[sprintf("beta_mu_%s_B", p)]] <- g(sprintf("%smu_%s[2]", pfx, p))
    Dc[[sprintf("D[omega_%s_A]", p)]] <- g(sprintf("%somega_%s[1]", pfx, p))
    Dc[[sprintf("D[omega_%s_B]", p)]] <- g(sprintf("%somega_%s[2]", pfx, p))
  }
  M <- do.call(cbind, c(cols, list(alpha_link = g("link_identity")), Dc,
                        list(sigma_e_sld = g(paste0(pfx, "sigma")))))[, qnames(model), drop = FALSE]
  ds <- fit$diagnostic_summary(quiet = TRUE)
  list(draws = M, chains = CHAINS, n_per_chain = samples,
       sec = as.numeric(fit$time()$total %||% tm[["elapsed"]]),
       mean_num_steps = NA_real_, n_div = sum(ds$num_divergent), rotation_k = NA,
       sg_corr = NA_real_, ode_fail = NA_real_, map_used = NA, compile = COMPILE[[key]])
}

# ---- one fit, doubling until the bar is met ----------------------------------------
run_one <- function(s, model, arm, seed, kind = model) {
  for (att in 0:MAX_DBL) {
    n_s <- SAMPLES * 2^att
    obj <- switch(arm,
      R = fit_jmjax(s, model, "R", seed, WARMUP, n_s, kind),
      A = fit_jmjax(s, model, "A", seed, WARMUP, n_s, kind),
      P = fit_jmpost(s, model, FALSE, seed, WARMUP, n_s),
      PC = fit_jmpost(s, model, TRUE, seed, WARMUP, n_s))
    dg <- diag_draws(obj); obj$diag <- dg; obj$attempt <- att; obj$meets <- meets_bar(dg)
    if (obj$meets) break
  }
  obj
}

FIT_COLS <- c("part", "config", "seed", "arm", "kind", "attempt", "meets_bar", "sec", "sec_compile",
              "n_div", "rotation_k", "sg_corr", "ode_fail", "map_used", "event_rate", "n_scans")
done <- if (file.exists(FITS)) utils::read.csv(FITS, stringsAsFactors = FALSE) else NULL
have <- function(part, cf, r, a, kind) !is.null(done) &&
  any(done$part == part & done$config == cf & done$seed == r & done$arm == a & done$kind == kind)

run_cell <- function(part, cf, reps, arms, kind = NULL) {
  d <- parse_design(cf)
  kind <- kind %||% d$model
  done <<- if (file.exists(FITS)) utils::read.csv(FITS, stringsAsFactors = FALSE) else NULL
  for (r in reps) {
    todo <- arms[!vapply(arms, function(a) have(part, cf, r, a, kind), logical(1))]
    if (!length(todo)) next
    s <- simulate_design(d, seed = 100000L + 1000L * match(cf, DESIGNS, 0L) + r)
    cat(sprintf("\n== %s %s rep %d: %d subjects, %.0f%% events, %.1f scans per subject\n",
                part, cf, r, nrow(s$os), 100 * s$event_rate, s$n_scans))
    for (a in todo) {
      obj <- tryCatch(run_one(s, d$model, a, r, kind), error = function(e) {
        cat("   ", cf, a, "rep", r, "FAILED:", conditionMessage(e), "\n"); NULL })
      if (is.null(obj)) next
      sc <- if (a %in% c("R", "A")) {
        tryCatch(as.numeric(fit_jmjax(s, d$model, a, 1L, 5L, 5L, kind)$sec), error = function(e) NA_real_)
      } else obj$compile
      rows <- rows_of(obj, "m2", cf, NA_integer_, r, if (kind == d$model) a else paste0(a, "_", kind),
                      truth = truth_of(d$model), sec_compile = sc)
      append_rows(rows, CSV)
      fr <- data.frame(part = part, config = cf, seed = r, arm = a, kind = kind,
                       attempt = obj$attempt, meets_bar = obj$meets, sec = obj$sec, sec_compile = sc,
                       n_div = obj$n_div, rotation_k = obj$rotation_k, sg_corr = obj$sg_corr,
                       ode_fail = obj$ode_fail, map_used = obj$map_used,
                       event_rate = s$event_rate, n_scans = s$n_scans)
      utils::write.table(fr[, FIT_COLS], FITS, sep = ",", row.names = FALSE,
                         col.names = !file.exists(FITS), append = file.exists(FITS))
      progress_line(rows, sprintf("%s rep %3d %s%s", cf, r, a, if (kind == d$model) "" else paste0(" (", kind, ")")))
    }
  }
}

if ("efficiency" %in% PART) for (cf in DESIGNS) run_cell("efficiency", cf, seq_len(NREP), ARMS)
if ("coverage" %in% PART) {
  # replicates 1..NREP of the coverage design are the efficiency part's arm R
  run_cell("efficiency", COV_DESIGN, seq_len(NREP_COV), "R")
}
if ("ode" %in% PART) run_cell("ode", "sf_n200_w6", seq_len(NREP_ODE), "R", kind = "sf_ode")

# ---- tables -------------------------------------------------------------------------
R <- read_done(CSV)
FT <- utils::read.csv(FITS, stringsAsFactors = FALSE)
FT <- FT[!duplicated(FT[, c("part", "config", "seed", "arm", "kind")]), ]
S <- fit_summary(R)
lab <- c(R = "jmjax rotated", A = "jmjax unrotated", P = "jmpost (non-centred, default)",
         PC = "jmpost centred", R_sf_ode = "jmjax rotated, SF through diffrax")
L <- c("## jmjax 0.6.0 against jmpost: SF-OS and GSF-OS (data from jmpost's simulators)", "",
       "Median [IQR] over replicates of the smallest bulk ESS/s per block; only runs meeting the",
       "bar (every reported parameter R-hat < 1.01, bulk and tail ESS > 400). Wall time: jmjax",
       "per fit with JAX compilation; jmpost model$sample() (its one-time CmdStan compilation is",
       "in the compile column). beta = arm cell means (log scale), alpha = link, D = omegas.", "")
for (cf in unique(S$config)) {
  X <- S[S$config == cf & S$seed <= NREP, ]
  L <- c(L, sprintf("### %s", cf), "",
         "| arm | runs meeting bar | sec | compile sec | beta | alpha | D | divergent draws (runs) | s-g corr. |",
         "|---|---:|---:|---:|---:|---:|---:|---:|---:|")
  for (a in intersect(names(lab), unique(X$arm))) {
    Y <- X[X$arm == a, ]; Z <- Y[Y$meets_bar, ]
    Fx <- FT[FT$config == cf & FT$arm == sub("_sf_ode$", "", a) & FT$seed <= NREP &
               FT$kind == (if (grepl("sf_ode", a)) "sf_ode" else sub("_n.*$", "", cf)), ]
    L <- c(L, sprintf("| %s | %d / %d | %s | %s | %s | %s | %s | %d (%d) | %s |", lab[a], nrow(Z), nrow(Y),
                      mi(Z$sec), mi(Z$sec_compile), mi(Z$beta), mi(Z$alpha), mi(Z$Sigma),
                      as.integer(sum(Y$n_div, na.rm = TRUE)), sum(Y$n_div > 0, na.rm = TRUE),
                      if (all(is.na(Fx$sg_corr))) "-" else sprintf("%.2f", stats::median(Fx$sg_corr, na.rm = TRUE))))
  }
  ok <- X[X$meets_bar, ]
  rr <- character(0)
  for (p in list(c("R", "A"), c("R", "P"), c("R", "PC"), c("A", "P"), c("P", "PC"))) {
    if (!all(p %in% ok$arm)) next
    m <- merge(ok[ok$arm == p[1], ], ok[ok$arm == p[2], ], by = "seed"); if (!nrow(m)) next
    cell <- function(v) mi(m[[paste0(v, ".x")]] / m[[paste0(v, ".y")]])
    rr <- c(rr, sprintf("| %s/%s | %d | %s | %s | %s |", p[1], p[2], nrow(m), cell("beta"),
                        cell("alpha"), cell("Sigma")))
  }
  if (length(rr)) L <- c(L, "", "| ratio | pairs | beta | alpha | D |", "|---|---:|---:|---:|---:|", rr)
  L <- c(L, "")
}
# ESS/s ratio R/A against scan density
L <- c(L, "### Rotation gain against scan density (R/A, smallest beta ESS/s, median [IQR])", "",
       "| model | n | every 6 weeks | every 12 weeks |", "|---|---:|---:|---:|")
for (mdl in c("sf", "gsf")) for (n in c(200, 500)) {
  cells <- sapply(c(6, 12), function(w) {
    cf <- sprintf("%s_n%d_w%d", mdl, n, w); X <- S[S$config == cf & S$meets_bar & S$seed <= NREP, ]
    m <- merge(X[X$arm == "R", ], X[X$arm == "A", ], by = "seed")
    if (!nrow(m)) "-" else mi(m$beta.x / m$beta.y)
  })
  L <- c(L, sprintf("| %s | %d | %s | %s |", mdl, n, cells[1], cells[2]))
}
# coverage
C <- R[R$config == COV_DESIGN & R$arm == "R" & R$meets_bar & is.finite(R$truth), ]
if (nrow(C)) {
  C$cover <- C$q025 <= C$truth & C$truth <= C$q975
  cv <- stats::aggregate(cbind(cover, bias = est - truth) ~ param, data = C, FUN = mean)
  nrep <- length(unique(C$seed))
  L <- c(L, "", sprintf("### Coverage of 95%% credible intervals (%s, arm R, %d replicates)", COV_DESIGN, nrep),
         "", "| parameter | coverage | mean bias |", "|---|---:|---:|",
         sprintf("| %s | %.2f | %.4f |", cv$param, cv$cover, cv$bias))
  utils::write.csv(cv, file.path(OUTDIR, "m2_coverage.csv"), row.names = FALSE)
}
# ODE path cost
O <- S[S$arm == "R_sf_ode", ]
if (nrow(O)) {
  B0 <- S[S$arm == "R" & S$config == "sf_n200_w6" & S$seed %in% O$seed, ]
  m <- merge(O, B0, by = "seed")
  Fo <- FT[FT$kind == "sf_ode", ]
  L <- c(L, "", "### The same SF model through diffrax (sf_ode) against the closed form (arm R, sf_n200_w6)",
         "", sprintf("Wall time ratio ODE/closed form: %s; smallest beta ESS/s ratio: %s; solver failures at draws: %d; divergent draws: %d.",
                     mi(m$sec.x / m$sec.y), mi(m$beta.x / m$beta.y),
                     as.integer(sum(Fo$ode_fail, na.rm = TRUE)), as.integer(sum(Fo$n_div, na.rm = TRUE))))
}
writeLines(L, file.path(OUTDIR, "m2_tables.md")); cat(L, sep = "\n")
