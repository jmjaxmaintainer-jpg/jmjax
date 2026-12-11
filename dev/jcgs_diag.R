# ==============================================================================
# dev/jcgs_diag.R - one set of diagnostics for every JCGS script (option A).
#
# Sourced by the scripts behind the JCGS article and supplement, so that
# every ESS and R-hat they report comes from the 'posterior' package
# (ess_bulk, ess_tail, rhat: rank-normalized split R-hat, max with folded),
# and every fit records the gradients it used, warm-up included.
#
#   jcgs_as_draws(v)         draws x k matrix from a posterior_samples site
#   jcgs_site_diag(M, nc)    ess_bulk, ess_tail, rhat per column of M; rows of
#                            M are chain-major, as jm_fit returns them
#   jcgs_pop_draws(f)        draws x k matrix of every population parameter,
#                            named as in fit$diagnostics (beta_0, W3, ...)
#   jcgs_fit_diag(f, nc)     the above for a whole fit, plus sampler records:
#                            sec, grads (warm-up + sampling leapfrog steps),
#                            mean_num_steps, step_size, tree_depth,
#                            n_divergences, max_rhat_all, min_ess_bulk_all,
#                            min_ess_tail_all
#   JCGS_CTL                 control entries every JCGS fit adds
#                            (count_warmup_steps = TRUE)
#
# Gradients need control$count_warmup_steps = TRUE (jmjax >= 0.6.0): warm-up
# and sampling then run as two calls with identical draws, and the fit
# records the leapfrog steps of each. Without it, grads is NA.
# ==============================================================================

if (!requireNamespace("posterior", quietly = TRUE))
  stop("package 'posterior' is required (install.packages('posterior'))", call. = FALSE)
`%||%` <- function(a, b) if (is.null(a)) b else a

JCGS_CTL <- list(count_warmup_steps = TRUE)

jcgs_as_draws <- function(v) {
  if (is.null(v)) return(NULL)
  if (is.list(v)) {
    k <- length(unlist(v[[1]]))
    return(matrix(vapply(v, function(z) as.numeric(unlist(z)), numeric(k)),
                  ncol = k, byrow = TRUE))
  }
  m <- as.matrix(v); storage.mode(m) <- "double"; m
}

jcgs_site_diag <- function(M, nc) {
  M <- as.matrix(M); n <- nrow(M) / nc
  if (n != floor(n)) stop("draws (", nrow(M), ") not divisible by chains (", nc, ")",
                          call. = FALSE)
  per <- function(fun) vapply(seq_len(ncol(M)), function(j)
    suppressWarnings(as.numeric(fun(matrix(M[, j], nrow = n, ncol = nc)))), numeric(1))
  out <- list(ess = per(posterior::ess_bulk), ess_tail = per(posterior::ess_tail),
              rhat = per(posterior::rhat))
  if (!is.null(colnames(M))) out <- lapply(out, stats::setNames, colnames(M))
  out
}

# the population sites jm_fit reports diagnostics for (mcmc_model.py,
# _package_result), named the same way
.JCGS_SITES <- c("beta", "sigma_e", "alpha", "W", "sigma_b", "rho", "tau_w",
                 "log_lambda0", "shape", "alpha_value", "alpha_delta",
                 "alpha_area", "alpha_area_avg", "gamma")
.jcgs_names <- function(site, k) {
  if (site == "beta")  return(paste0("beta_", seq_len(k) - 1L))
  if (site == "W")     return(paste0("W", seq_len(k) - 1L))
  if (site == "gamma") return(paste0("gamma_", seq_len(k) - 1L))
  if (site == "sigma_b" && k > 1) return(paste0("sigma_b", seq_len(k) - 1L))
  if (k == 1) return(site)
  paste0(site, "_", seq_len(k) - 1L)
}
jcgs_pop_draws <- function(f) {
  ps <- f$posterior_samples
  sites <- c(.JCGS_SITES, sort(grep("^rho_[0-9]+_[0-9]+$", names(ps), value = TRUE)))
  out <- list()
  for (s in sites) {
    M <- jcgs_as_draws(ps[[s]]); if (is.null(M)) next
    colnames(M) <- .jcgs_names(s, ncol(M)); out[[s]] <- M
  }
  do.call(cbind, unname(out))
}

jcgs_fit_diag <- function(f, nc) {
  cv <- f$convergence
  P  <- jcgs_pop_draws(f)
  d  <- jcgs_site_diag(P, nc)
  num <- function(x) as.numeric(x %||% NA_real_)
  bc <- cv$by_chain
  list(pop = data.frame(param = colnames(P), est = colMeans(P),
                        sd = apply(P, 2, stats::sd), ess = unname(d$ess),
                        ess_tail = unname(d$ess_tail), rhat = unname(d$rhat),
                        row.names = NULL, stringsAsFactors = FALSE),
       sec = num(cv$sampling_time_sec),
       grads = num(cv$n_grad_warmup) + num(cv$n_grad_sampling),
       mean_num_steps = num(cv$mean_num_steps),
       n_divergences = num(cv$n_divergences),
       step_size = if (is.null(bc)) NA_real_ else mean(as.numeric(unlist(bc$step_size))),
       tree_depth = if (is.null(bc)) NA_real_ else mean(as.numeric(unlist(bc$mean_tree_depth))),
       max_rhat_all = max(d$rhat, na.rm = TRUE),
       min_ess_bulk_all = min(d$ess, na.rm = TRUE),
       min_ess_tail_all = min(d$ess_tail, na.rm = TRUE))
}

# hardware and version record, appended to <outdir>/hardware.txt once per call
jcgs_hardware <- function(outdir, script) {
  dir.create(outdir, recursive = TRUE, showWarnings = FALSE)
  v <- function(p) tryCatch(as.character(utils::packageVersion(p)), error = function(e) "-")
  py <- tryCatch({
    b <- jmjax:::.get_backend()
    np <- reticulate::import("numpyro"); jx <- reticulate::import("jax")
    sprintf("jax %s, numpyro %s, float64 %s, devices %d", jx$`__version__`,
            np$`__version__`, as.character(tryCatch(jx$config$jax_enable_x64, error = function(e) NA)),
            length(jx$devices()))
  }, error = function(e) "python backend not loaded")
  cpu <- tryCatch(system("sysctl -n machdep.cpu.brand_string", intern = TRUE),
                  error = function(e) "-", warning = function(w) "-")
  ncore <- tryCatch(system("sysctl -n hw.physicalcpu hw.logicalcpu", intern = TRUE),
                    error = function(e) "-", warning = function(w) "-")
  git <- tryCatch(system("git rev-parse --short HEAD", intern = TRUE),
                  error = function(e) "-", warning = function(w) "-")
  line <- sprintf("%s | %s | %s | cores %s | %s | R %s | jmjax %s (git %s) | posterior %s | JMbayes2 %s | %s\n",
                  format(Sys.time(), "%Y-%m-%d %H:%M"), script, paste(cpu, collapse = " "),
                  paste(ncore, collapse = "/"), utils::sessionInfo()$running,
                  paste(R.version$major, R.version$minor, sep = "."), v("jmjax"),
                  paste(git, collapse = ""), v("posterior"), v("JMbayes2"), py)
  cat(line, file = file.path(outdir, "hardware.txt"), append = TRUE)
  invisible(line)
}
