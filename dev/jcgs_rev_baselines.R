# ==============================================================================
# dev/jcgs_rev_baselines.R - the paper's two ordinary mixed models fitted with
# the common Stan front ends at their defaults (JCGS revision, further comment
# "practical baselines").
#
#   Orthodont (nlme): distance ~ age_c * male + (1 + age_c | child), Gaussian
#   toenail (HSAUR3): y ~ trt * time + (1 | patient), Bernoulli (logit)
# The data are dev/generality/orthodont.csv and toenail.csv (written by
# dev/generality/export_data.R), the same as Table 2's.
#
# TOOLS, each at its defaults (4 chains of 1000 warm-up + 1000 draws, default
# priors, each tool's default adapt_delta, recorded per fit), with the chains
# in parallel on 4 cores:
#   brms      brm(); the model is compiled once (timed separately: sec_compile)
#             and each seed samples from the compiled model (update(..., recompile = FALSE)).
#   rstanarm  stan_glmer() / glmer-type formula; precompiled, so no compilation.
# Wall time: the sampling call (warm-up + sampling, all chains), from R.
#
# REPORTED per fit: posterior::ess_bulk / ess_tail / rhat on the raw draws of
# every population parameter (fixed effects, random-effect SDs or variances,
# correlation, residual SD); ESS/s for the intercept and the subject-constant
# coefficient (male; trt) and the minimum over all population parameters;
# divergent transitions; adapted step size; mean tree depth.
#
# OUTPUT (JR_OUTDIR, default ~/Documents/R/jmjax_results/jcgs_rev):
#   baselines_params.csv, baselines_fits.csv, baselines_tables.md, and the
#   tool versions appended to hardware.txt
#
# USAGE:
#   Rscript dev/jcgs_rev_baselines.R                     # 5 seeds, both tools
#   JR_SEEDS=1 JR_TOOLS=rstanarm Rscript dev/jcgs_rev_baselines.R   # smoke test
# ==============================================================================

`%||%` <- function(a, b) if (is.null(a)) b else a
.envl <- function(nm, d) { v <- Sys.getenv(nm, ""); if (nzchar(v)) strsplit(v, ",", fixed = TRUE)[[1]] else d }
NSEED  <- as.integer(Sys.getenv("JR_SEEDS", "5"))
# Run length. Default: each tool's own (1000 + 1000). With JR_WARMUP / JR_SAMPLES
# set, that length; JR_MAX_DOUBLINGS > 0 applies the protocol of jmjax 0.5.1:
# double the draws (same seed and warm-up) until every population parameter
# has R-hat < 1.01 and bulk and tail ESS > 400.
WARMUP  <- as.integer(Sys.getenv("JR_WARMUP", "1000"))
SAMPLES <- as.integer(Sys.getenv("JR_SAMPLES", "1000"))
MAX_DBL <- as.integer(Sys.getenv("JR_MAX_DOUBLINGS", "0"))
TOOLS  <- .envl("JR_TOOLS", c("brms", "rstanarm"))
DATA   <- .envl("JR_DATA", c("orthodont", "toenail"))
OUTDIR <- Sys.getenv("JR_OUTDIR", path.expand("~/Documents/R/jmjax_results/jcgs_rev"))
CORES  <- 4L
dir.create(OUTDIR, showWarnings = FALSE, recursive = TRUE)
for (p in c("posterior", "rstan", TOOLS))
  if (!requireNamespace(p, quietly = TRUE)) stop("package '", p, "' is required", call. = FALSE)

here <- local({ a <- grep("^--file=", commandArgs(FALSE), value = TRUE)
  if (length(a)) dirname(normalizePath(sub("^--file=", "", a[1]))) else "dev" })
load_data <- function(name) {
  d <- utils::read.csv(file.path(here, "generality", paste0(name, ".csv")))
  d$id <- factor(d$id); d
}
if (identical(DATA, "lmm"))      # every simulated dataset written by dev/generality/sim_lmm.R
  DATA <- local({
    f <- sub("\\.csv$", "", basename(Sys.glob(file.path(here, "generality", "lmm_v*_r*.csv"))))
    v <- as.integer(sub("^lmm_v([0-9]+)_r.*$", "\\1", f)); r <- as.integer(sub("^.*_r([0-9]+)$", "\\1", f))
    f[order(v, r)] })
SPEC <- list(
  lmm       = list(formula = y ~ time * trt + (1 + time | id), family = "gaussian",
                   subject_constant = "trt"),
  orthodont = list(formula = y ~ age_c * male + (1 + age_c | id), family = "gaussian",
                   subject_constant = "male"),
  toenail   = list(formula = y ~ trt * time + (1 | id), family = "bernoulli",
                   subject_constant = "trt"))

# Population parameters, named alike for both tools.
pop_draws <- function(fit, tool) {
  A <- posterior::as_draws_array(fit)
  v <- posterior::variables(A)
  keep <- if (tool == "brms") grepl("^(b_|sd_|cor_|sigma$)", v) else
    !grepl("^b\\[|^lp__$|mean_PPD|log-posterior|^accept_stat", v)
  A <- posterior::subset_draws(A, variable = v[keep])
  nm <- posterior::variables(A)
  nm <- sub("^b_Intercept$|^\\(Intercept\\)$", "intercept", nm)
  nm <- sub("^b_", "", nm)
  posterior::variables(A) <- nm
  A
}
sampler_info <- function(fit, tool) {
  sf <- if (tool == "brms") fit$fit else fit$stanfit
  sp <- rstan::get_sampler_params(sf, inc_warmup = FALSE)
  list(n_div = sum(vapply(sp, function(x) sum(x[, "divergent__"]), numeric(1))),
       step = mean(vapply(sp, function(x) x[1, "stepsize__"], numeric(1))),
       depth = mean(vapply(sp, function(x) mean(x[, "treedepth__"]), numeric(1))),
       steps = mean(vapply(sp, function(x) mean(x[, "n_leapfrog__"]), numeric(1))),
       # the sampler's own time: slowest chain, warm-up + sampling (the chains
       # run in parallel), without R's process start-up
       sec_stan = max(rowSums(rstan::get_elapsed_time(sf))),
       # Cost per gradient of one chain from the sampling phase (its elapsed
       # sampling time over its sampling gradients), median over chains -
       # rstanarm does not keep the warm-up's sampler output. Gradients of
       # warm-up and sampling: counted where the warm-up is kept (brms),
       # otherwise the warm-up's are its elapsed time over that cost.
       us_per_grad = stats::median(1e6 * rstan::get_elapsed_time(sf)[, "sample"] /
         vapply(sp, function(x) sum(x[, "n_leapfrog__"]), numeric(1))),
       grads_total = {
         gs <- sum(vapply(sp, function(x) sum(x[, "n_leapfrog__"]), numeric(1)))
         spw <- rstan::get_sampler_params(sf, inc_warmup = TRUE)
         gw <- sum(vapply(spw, function(x) sum(x[, "n_leapfrog__"]), numeric(1))) - gs
         if (gw > 0) gs + gw else {
           us <- stats::median(1e6 * rstan::get_elapsed_time(sf)[, "sample"] /
                               vapply(sp, function(x) sum(x[, "n_leapfrog__"]), numeric(1)))
           gs + sum(1e6 * rstan::get_elapsed_time(sf)[, "warmup"]) / us
         }
       },
       adapt_delta = tryCatch(sf@stan_args[[1]]$control$adapt_delta %||% 0.8,
                              error = function(e) NA_real_))
}

compiled <- list()
fit_tool <- function(tool, name, d, seed, ns = SAMPLES) {
  sp <- SPEC[[if (startsWith(name, "lmm")) "lmm" else name]]
  fam <- if (sp$family == "gaussian") stats::gaussian() else stats::binomial()
  if (tool == "brms") {
    if (is.null(compiled[[name]])) {
      tc <- system.time(f0 <- suppressMessages(brms::brm(sp$formula, data = d,
              family = if (sp$family == "gaussian") stats::gaussian() else brms::bernoulli(),
              chains = 0, refresh = 0, silent = 2)))
      compiled[[name]] <<- list(fit = f0, sec = as.numeric(tc[["elapsed"]]))
    }
    tm <- system.time(f <- suppressMessages(stats::update(compiled[[name]]$fit, recompile = FALSE,
            chains = 4, cores = CORES, seed = seed, refresh = 0, silent = 2,
            iter = WARMUP + ns, warmup = WARMUP)))
    list(fit = f, sec = as.numeric(tm[["elapsed"]]), sec_compile = compiled[[name]]$sec)
  } else {
    tm <- system.time(f <- suppressMessages(rstanarm::stan_glmer(sp$formula, data = d,
            family = fam, chains = 4, cores = CORES, seed = seed, refresh = 0,
            iter = WARMUP + ns, warmup = WARMUP)))
    list(fit = f, sec = as.numeric(tm[["elapsed"]]), sec_compile = 0)
  }
}

P <- NULL; Fi <- NULL
for (name in DATA) {
  d <- load_data(name)
  for (tool in TOOLS) for (s in seq_len(NSEED)) {
    for (att in 0:MAX_DBL) {
      ns <- SAMPLES * 2^att
      o <- fit_tool(tool, name, d, s, ns)
      A <- pop_draws(o$fit, tool)
      # functions by name, so the columns are called mean, sd, ess_bulk, ...
      sm <- as.data.frame(posterior::summarise_draws(A, "mean", "sd", "ess_bulk", "ess_tail", "rhat"))
      met <- all(is.finite(sm$rhat)) && max(sm$rhat) < 1.01 && min(sm$ess_bulk) > 400 &&
        min(sm$ess_tail) > 400
      if (met) break
    }
    si <- sampler_info(o$fit, tool)
    P <- rbind(P, data.frame(dataset = name, tool = tool, seed = s, sm, stringsAsFactors = FALSE))
    sc <- SPEC[[if (startsWith(name, "lmm")) "lmm" else name]]$subject_constant
    e <- function(p) sm$ess_bulk[sm$variable == p]
    Fi <- rbind(Fi, data.frame(dataset = name, tool = tool, seed = s, sec = o$sec,
      sec_compile = o$sec_compile, sec_stan = si$sec_stan, grads_total = si$grads_total, us_per_grad = si$us_per_grad, adapt_delta = si$adapt_delta, n_div = si$n_div, step_size = si$step, tree_depth = si$depth,
      steps_per_draw = si$steps, max_rhat = max(sm$rhat), min_ess_bulk = min(sm$ess_bulk),
      min_ess_tail = min(sm$ess_tail), min_param = sm$variable[which.min(sm$ess_bulk)],
      ess_intercept = e("intercept"), ess_subject_constant = e(sc),
      n_draws = 4 * ns, attempt = att, meets_bar = met, samples_per_chain = ns,
      stringsAsFactors = FALSE))
    cat(sprintf("  %-9s %-8s seed %d | %6.1fs (compile %.1fs) | ESS/s intercept %7.1f %s %7.1f min %7.1f (%s) | R-hat %.3f | div %d\n",
                name, tool, s, o$sec, o$sec_compile, e("intercept") / o$sec, sc, e(sc) / o$sec,
                min(sm$ess_bulk) / o$sec, Fi$min_param[nrow(Fi)], max(sm$rhat), as.integer(si$n_div)))
    if (MAX_DBL > 0) cat(sprintf("      %s with %d draws per chain\n", if (met) "bar met" else "bar NOT met", ns))
    rm(o)
  }
}
utils::write.csv(P, file.path(OUTDIR, "baselines_params.csv"), row.names = FALSE)
utils::write.csv(Fi, file.path(OUTDIR, "baselines_fits.csv"), row.names = FALSE)

ver <- function(p) if (requireNamespace(p, quietly = TRUE)) as.character(utils::packageVersion(p)) else "-"
cmdstan_ver <- tryCatch(as.character(cmdstanr::cmdstan_version()), error = function(e) "-")
cat(c(sprintf("baselines (%s): brms %s (backend %s), rstanarm %s, rstan %s, StanHeaders %s, CmdStan %s, posterior %s; %d cores",
              format(Sys.time(), "%Y-%m-%d"), ver("brms"), getOption("brms.backend", "rstan"),
              ver("rstanarm"), ver("rstan"), ver("StanHeaders"), cmdstan_ver, ver("posterior"), CORES)),
    file = file.path(OUTDIR, "hardware.txt"), sep = "\n", append = TRUE)

mi <- function(x) { x <- x[is.finite(x)]; if (!length(x)) return("-")
  q <- signif(stats::quantile(x, c(0.25, 0.5, 0.75), names = FALSE), 3)
  sprintf("%s [%s, %s]", q[2], q[1], q[3]) }
L <- c("# Baselines: brms and rstanarm at their defaults", "",
       "Median [IQR] over seeds. ESS = posterior::ess_bulk; ESS/s over the sampling call (warm-up +",
       "sampling, 4 chains in parallel); brms compilation reported separately.", "",
       "| dataset | tool | fits | adapt_delta | sec | compile sec | intercept ESS/s | subject-constant ESS/s | min ESS/s (all population parameters) | parameter with min ESS | max R-hat | divergences (fits with any) | step size | tree depth |",
       "|---|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|")
for (name in unique(Fi$dataset)) for (tool in unique(Fi$tool)) {
  X <- Fi[Fi$dataset == name & Fi$tool == tool, ]; if (!nrow(X)) next
  L <- c(L, sprintf("| %s | %s | %d | %s | %s | %s | %s | %s | %s | %s | %.3f | %d (%d) | %s | %s |",
    name, tool, nrow(X), paste(unique(X$adapt_delta), collapse = "/"), mi(X$sec), mi(X$sec_compile), mi(X$ess_intercept / X$sec),
    mi(X$ess_subject_constant / X$sec), mi(X$min_ess_bulk / X$sec),
    paste(unique(X$min_param), collapse = ", "), max(X$max_rhat), as.integer(sum(X$n_div)),
    sum(X$n_div > 0), mi(X$step_size), mi(X$tree_depth)))
}
writeLines(L, file.path(OUTDIR, "baselines_tables.md")); cat(L, sep = "\n")
