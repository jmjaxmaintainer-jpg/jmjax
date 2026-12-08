# ==============================================================================
# Nonlinear longitudinal markers (jmjax 0.6.0, Milestone 2).
#
# A nonlinear marker has r named subject parameters, linear before the
# nonlinearity: psi_i = X_i beta + Z b_i, theta_i = g(psi_i), and a trajectory
# m_i(t) = f(t; theta_i). nl_marker() describes one; jm_bayes() fits it,
# alone or stacked with other markers (linear or nonlinear), through the
# multi-marker path (R/jm_fit_multi.R, inst/python/jmjax_backend/multi_model.py
# and nonlinear.py).
# ==============================================================================

.nl_trajectories <- list(
  sf = c("bsld", "ks", "kg"),
  gsf = c("bsld", "ks", "kg", "phi"),
  expdecay = c("bsld", "ks"),
  claret = c("bsld", "kg", "kd", "lambda"),
  sf_ode = c("bsld", "ks", "kg"))
.nl_ode_kinds <- c("claret", "sf_ode", "ode")
.nl_default_transform <- c(bsld = "exp", ks = "exp", kg = "exp", phi = "expit",
                           kd = "exp", lambda = "exp")

#' A nonlinear longitudinal marker (tumor growth inhibition and similar)
#'
#' Describes a marker whose trajectory is a nonlinear function of a few
#' subject parameters, for \code{\link{jm_bayes}()}. Each parameter is
#' linear in subject-level covariates and, optionally, a random effect on its
#' model scale: \eqn{\psi_{ik} = x_{ik}'\beta_k + b_{ik}}, \eqn{\theta_{ik} =
#' g_k(\psi_{ik})}. The trajectory \eqn{m_i(t) = f(t; \theta_i)} is one of
#' \describe{
#'   \item{\code{sf}}{Stein-Fojo, \eqn{bsld\,(e^{-ks\,t} + e^{kg\,t} - 1)};}
#'   \item{\code{gsf}}{generalized Stein-Fojo, \eqn{bsld\,(\phi e^{-ks\,t} +
#'     (1-\phi) e^{kg\,t})};}
#'   \item{\code{expdecay}}{exponential decay, \eqn{bsld\,e^{-ks\,t}}.}
#' }
#' or an ODE solved numerically (with diffrax, vectorized over subjects):
#' \describe{
#'   \item{\code{claret}}{\eqn{dy/dt = kg\,y - kd\,e^{-\lambda t} y},
#'     \eqn{y(0) = bsld} (Claret tumor growth inhibition);}
#'   \item{\code{sf_ode}}{Stein-Fojo as two states (the same model as
#'     \code{sf}; for checking the ODE path and its cost);}
#'   \item{\code{ode}}{your own: a Python file (\code{ode_file}) defining
#'     \code{rhs(t, y, theta, u)} and \code{y0(theta, u)}, JAX-traceable,
#'     and optionally \code{observe(y, theta, u)} (default \code{y[0]});
#'     \code{theta} holds the natural parameters in the order of
#'     \code{param_names}, \code{u} the subject's \code{inputs}.}
#' }
#' Time is time since the start of treatment and must be non-negative.
#'
#' Because the fixed and random effects enter before the nonlinearity, the
#' location ridge between them is exactly as in a linear mixed model, and the
#' default rotation (\code{control$rotate_absorbable}) removes it: the
#' absorbable directions come from the parameter-level design alone, whatever
#' the trajectory or association (see \code{vignette("jmjax-reparameterization")}).
#' A ridge inside the trajectory model itself (in Stein-Fojo, \code{ks}
#' against \code{kg} under short follow-up) is a different matter; the fit
#' reports each subject's posterior parameter correlations in
#' \code{fit$convergence$nl_param_corr}.
#'
#' @param formula \code{response ~ model}, e.g. \code{sld ~ sf}.
#' @param params Named list of one-sided formulas, one per parameter, with
#'   its subject-level covariates (e.g. \code{list(ks = ~ arm, kg = ~ arm)});
#'   parameters not listed get \code{~ 1}. Covariates are looked up in
#'   \code{data_surv} first, then in the marker's data, where they must be
#'   constant within subject: time-varying parameter covariates are not
#'   supported (the absorbable directions would need one constant shift per
#'   subject for all times).
#' @param random Names of the parameters with a random effect. Default: all.
#' @param transform Named character vector of per-parameter transformations
#'   (\code{"exp"}, \code{"expit"}, \code{"identity"}). Default: \code{exp},
#'   and \code{expit} for \code{phi}.
#' @param ode_file,param_names For \code{y ~ ode}: the Python file with the
#'   right-hand side, and the names of its parameters.
#' @param inputs Known per-subject inputs for an ODE marker, such as a
#'   dosing record: a data frame with the id column and numeric columns,
#'   one or more rows per subject. Each subject's rows reach \code{rhs()}
#'   as \code{u}, a matrix with a first column of ones followed by the
#'   numeric columns, padded with zero rows to a common length. Inputs stay
#'   out of the parameter model (so the absorbable directions are unchanged).
#' @param error Observation model: \code{"proportional"} (the default;
#'   \eqn{y \sim N(m, \sigma m)}), \code{"additive"} (\eqn{N(m, \sigma)}),
#'   \code{"combined"} (\eqn{N(m, \sqrt{\sigma^2 + \sigma_p^2 m^2})}) or
#'   \code{"log"} (\eqn{\log y \sim N(\log m, \sigma)}).
#' @return An object of class \code{"jmjax_nl_marker"}, to pass as
#'   \code{long_formula} (or an element of it).
#' @section Association:
#'   \code{functional_forms} for a nonlinear marker is a character vector
#'   (default \code{"value"}): \code{"value"}, \code{"log_value"},
#'   \code{"slope"}, \code{"ttg"} (time to growth; \code{sf} and \code{gsf})
#'   or the name of a parameter, which links \eqn{\psi_{ik}} (e.g.
#'   \eqn{\log kg}) to the hazard. Each adds \code{alpha_<marker>} (value) or
#'   \code{alpha_<marker>_<form>}.
#' @section Random effects:
#'   The random effects of all markers are stacked with a full covariance
#'   (LKJ prior) by default; \code{control$re_structure = "diagonal"} makes
#'   them independent, as in \pkg{jmpost}. \code{control$re_sd_by = "arm"}
#'   (a column of \code{data_surv}) gives the random effects of nonlinear
#'   markers a separate SD in each group, with a common correlation; restrict
#'   it with \code{list(var = "arm", effects = c("sld:ks", "sld:kg"))}. The
#'   extra SDs are reported as \code{sigma_b<j>_<level>} (\code{sigma_b<j>}
#'   is the first level's). The rotation is exact for any basis. For the
#'   absorbable directions to stay inside the rotated block (Lemma 1), the
#'   basis must contain \eqn{a \circ 1_g} for every absorbable \eqn{a} and
#'   every group \eqn{g}: it is extended to the smallest subspace closed
#'   under the group indicators (the orthonormalized columns of
#'   \eqn{D_g Q} over all groups), and \code{fit$convergence$orthogonalize$rotation}
#'   reports \code{k_before_group_extension} and \code{k}. With SDs by arm and
#'   parameters on \code{~ arm}, \eqn{\mathrm{span}\{1, \mathrm{arm}\}} is
#'   already closed (k stays 2); with \code{age} on a parameter and SDs by
#'   arm it is not (k grows); a 3-level site that is not in the design takes
#'   k from 2 to 6. \code{control$center_absorbable = TRUE} works with
#'   group SDs (each basis column then lies inside one group and is centred
#'   with that group's factor).
#' @section ODE markers and the cumulative hazard:
#'   The cumulative hazard is computed by Gauss-Legendre quadrature over each
#'   subject's follow-up, from the trajectory saved at the nodes.
#'   \code{control$cumhaz = "ode"} integrates it as an extra state of a
#'   single ODE marker with the Weibull baseline instead; quadrature stays
#'   the default because a Weibull shape below 1 makes \eqn{h_0(0)} infinite
#'   at the state's starting point, and because it is simpler.
#' @section Priors and initialization:
#'   Weakly informative, on the parameters' model scale: for an \code{exp}
#'   parameter's intercept, \eqn{N(\log c, 2^2)} with \eqn{c} the median
#'   first observation (\code{bsld}) or one over the median follow-up time
#'   (rates); other intercepts \eqn{N(0, 1.5^2)} (\code{expit}) or
#'   \eqn{N(0, 5^2)}; covariate effects \eqn{N(0, 1)}; random-effect SDs
#'   half-normal(1); \code{sigma} half-normal(0.5) (proportional and log
#'   error) or half-normal(sd(y)) (additive). Override with
#'   \code{control$beta_prior_mean} / \code{beta_prior_sd} (full vectors in
#'   the order of the fixed effects). The chains start dispersed around the
#'   posterior mode (\code{control$init = "map"}, the default with nonlinear
#'   markers): each from an independent draw of the Laplace approximation at
#'   the mode (\code{control$init_dispersion}, default 1, scales it;
#'   \code{control$init_max_sd}, default 1, caps every direction's SD on the
#'   unconstrained scale), so that R-hat compares chains started apart;
#'   \code{fit$convergence$init} reports the search and the dispersion used.
#'   With nonlinear markers NUTS targets an acceptance rate of 0.95
#'   (\code{control$target_accept_prob}; NumPyro's default is 0.8): with
#'   well-determined subject effects and a small random-effect SD the
#'   posterior has a steep edge in the SD's upper tail, where the larger
#'   steps diverge. A chain whose adapted step size ends below a tenth of
#'   the other chains' (it did not adapt to the posterior's bulk) is
#'   restarted from a healthy chain's adapted state before sampling
#'   (\code{control$rescue_stuck_chains}, default \code{TRUE}), with a
#'   warning; \code{fit$convergence$rescued_chains} records where it
#'   stalled. After sampling, that point is placed against the other
#'   chains' draws. If it is far from them (more than
#'   \code{control$rescue_far_z}, default 5, SDs on a population-level
#'   parameter) and yet at least as dense as their least dense draw, it may
#'   be a separate mode: sampling is repeated with that chain left where it
#'   was, so R-hat shows it, and the warning says so.
#' @examples
#' nl_marker(sld ~ sf, params = list(ks = ~ arm, kg = ~ arm))
#' @export
nl_marker <- function(formula, params = NULL, random = NULL, transform = NULL,
                      error = c("proportional", "additive", "combined", "log"),
                      ode_file = NULL, param_names = NULL, inputs = NULL) {
  error <- match.arg(error)
  if (!inherits(formula, "formula") || length(formula) != 3L || !is.name(formula[[2]])) {
    stop("formula must be response ~ model, e.g. sld ~ sf.", call. = FALSE)
  }
  rhs <- formula[[3]]
  kind <- if (is.call(rhs)) as.character(rhs[[1]]) else as.character(rhs)
  if (!kind %in% c(names(.nl_trajectories), "ode")) {
    stop("unknown trajectory '", kind, "'; available: ",
         paste(c(names(.nl_trajectories), "ode"), collapse = ", "), ".", call. = FALSE)
  }
  if (kind == "ode") {
    if (is.null(ode_file) || !file.exists(ode_file))
      stop("y ~ ode needs ode_file, an existing Python file.", call. = FALSE)
    if (is.null(param_names) || !length(param_names) || anyDuplicated(param_names))
      stop("y ~ ode needs param_names, the names of its parameters.", call. = FALSE)
    ode_file <- normalizePath(ode_file)
    pn <- as.character(param_names)
  } else {
    pn <- .nl_trajectories[[kind]]
  }
  if (!is.null(inputs) && !kind %in% .nl_ode_kinds)
    stop("inputs are for ODE markers.", call. = FALSE)
  params <- params %||% list()
  if (length(params) && (is.null(names(params)) || !all(names(params) %in% pn))) {
    stop("params must be named after the parameters of '", kind, "': ",
         paste(pn, collapse = ", "), ".", call. = FALSE)
  }
  pf <- stats::setNames(lapply(pn, function(p) params[[p]] %||% ~ 1), pn)
  for (p in pn) {
    if (!inherits(pf[[p]], "formula") || length(pf[[p]]) != 2L)
      stop("params$", p, " must be a one-sided formula (e.g. ~ arm).", call. = FALSE)
  }
  random <- random %||% pn
  if (!all(random %in% pn)) stop("random must name parameters of '", kind, "'.", call. = FALSE)
  random <- pn[pn %in% random]
  tr <- stats::setNames(ifelse(pn %in% names(.nl_default_transform),
                               .nl_default_transform[pn], "exp"), pn)
  if (!is.null(transform)) {
    if (is.null(names(transform)) || !all(names(transform) %in% pn))
      stop("transform must be named after the parameters.", call. = FALSE)
    tr[names(transform)] <- transform
  }
  if (!all(tr %in% c("exp", "expit", "identity"))) {
    stop("transforms must be 'exp', 'expit' or 'identity'.", call. = FALSE)
  }
  structure(list(formula = formula, response = as.character(formula[[2]]), kind = kind,
                 param_names = pn, params = pf, random = random,
                 transform = unname(tr), error = error, ode_file = ode_file,
                 inputs = inputs, is_ode = kind %in% .nl_ode_kinds),
            class = "jmjax_nl_marker")
}

#' @export
print.jmjax_nl_marker <- function(x, ...) {
  cat("Nonlinear marker:", x$response, "~", x$kind, sprintf("(%s error)\n", x$error))
  for (k in seq_along(x$param_names)) {
    p <- x$param_names[k]
    cat(sprintf("  %-5s %s%s, transform %s\n", p, paste(deparse(x$params[[p]]), collapse = ""),
                if (p %in% x$random) " + random effect" else "", x$transform[k]))
  }
  invisible(x)
}

.jmjax_is_nl <- function(x) inherits(x, "jmjax_nl_marker")

# One nonlinear marker's block for .jm_fit_multi(): the parameter-level design
# Xpsi [N, r, p], the selection matrix Zsel [r, q], observations, names and
# default priors.
.nl_block <- function(spec, m, d, data_surv, id_var, time_var, subj_ids, T_surv) {
  N <- length(subj_ids); pn <- spec$param_names; r <- length(pn)
  if (any(d[[time_var]] < 0)) {
    stop("nonlinear marker '", m, "': time must be time since the start of treatment ",
         "(>= 0).", call. = FALSE)
  }
  vars <- unique(unlist(lapply(spec$params, all.vars)))
  sd_ord <- data_surv[match(subj_ids, data_surv[[id_var]]), , drop = FALSE]
  sub <- data.frame(row.names = seq_len(N))
  for (v in vars) {
    if (v %in% names(sd_ord)) { sub[[v]] <- sd_ord[[v]]; next }
    if (!v %in% names(d)) stop("covariate '", v, "' of marker '", m, "' not found in ",
                               "data_surv or the marker's data.", call. = FALSE)
    nv <- tapply(d[[v]], d[[id_var]], function(x) length(unique(x[!is.na(x)])))
    if (any(nv > 1L)) stop("covariate '", v, "' of marker '", m, "' varies within subject; ",
                           "time-varying parameter covariates are not supported.", call. = FALSE)
    first <- d[!duplicated(d[[id_var]]), , drop = FALSE]
    sub[[v]] <- first[[v]][match(subj_ids, first[[id_var]])]
    if (anyNA(sub[[v]])) stop("covariate '", v, "' is missing for some subjects.", call. = FALSE)
  }
  Xk <- lapply(pn, function(p) stats::model.matrix(spec$params[[p]], sub))
  pk <- vapply(Xk, ncol, integer(1)); p <- sum(pk); off <- c(0L, cumsum(pk))
  Xpsi <- array(0, c(N, r, p))
  for (k in seq_len(r)) Xpsi[, k, off[k] + seq_len(pk[k])] <- Xk[[k]]
  q <- length(spec$random)
  Zsel <- matrix(0, r, q)
  if (q) Zsel[cbind(match(spec$random, pn), seq_len(q))] <- 1
  y <- d[[spec$response]]
  if (spec$error == "log" && any(y <= 0)) {
    stop("marker '", m, "': error = \"log\" needs positive observations.", call. = FALSE)
  }
  # default priors on the model scale
  first_y <- d[[spec$response]][!duplicated(d[[id_var]])]
  rate0 <- 1 / stats::median(T_surv[T_surv > 0])
  pm <- numeric(0); ps <- numeric(0)
  for (k in seq_len(r)) {
    cn <- colnames(Xk[[k]]); tr <- spec$transform[k]
    for (cc in cn) {
      if (cc == "(Intercept)") {
        if (tr == "exp") {
          c0 <- if (pn[k] == "bsld") stats::median(first_y[first_y > 0]) else rate0
          pm <- c(pm, log(c0)); ps <- c(ps, 2)
        } else if (tr == "expit") { pm <- c(pm, 0); ps <- c(ps, 1.5)
        } else { pm <- c(pm, 0); ps <- c(ps, 5) }
      } else { pm <- c(pm, 0); ps <- c(ps, 1) }
    }
  }
  u <- NULL
  if (!is.null(spec$inputs)) {
    inp <- spec$inputs
    if (!id_var %in% names(inp)) stop("inputs must have the id column '", id_var, "'.", call. = FALSE)
    cols <- setdiff(names(inp), id_var)
    if (!length(cols) || !all(vapply(inp[cols], is.numeric, logical(1))))
      stop("inputs must have numeric columns besides the id.", call. = FALSE)
    idx <- split(seq_len(nrow(inp)), factor(inp[[id_var]], levels = subj_ids))
    nr <- max(1L, lengths(idx))
    u <- array(0, c(N, nr, length(cols) + 1L))
    for (i in seq_len(N)) {
      if (!length(idx[[i]])) next
      ui <- as.matrix(inp[idx[[i]], cols, drop = FALSE])   # (not `r`: that is the number of parameters)
      u[i, seq_len(nrow(ui)), 1] <- 1
      u[i, seq_len(nrow(ui)), -1] <- ui
    }
  }
  sig_scale <- if (spec$error %in% c("additive", "combined")) stats::sd(y) else 0.5
  list(kind = "nonlinear", spec = spec, Xpsi = Xpsi, Zsel = Zsel, y = as.numeric(y), u = u,
       t = as.numeric(d[[time_var]]), subj = match(d[[id_var]], subj_ids) - 1L,
       x_names = unlist(lapply(seq_len(r), function(k)
         paste0(pn[k], ":", colnames(Xk[[k]])))),
       beta_names = unlist(lapply(seq_len(r), function(k)
         paste0(pn[k], "_", seq_len(pk[k]) - 1L))),
       z_names = spec$random, p = p, q = q, n = length(y),
       beta_prior_mean = pm, beta_prior_sd = ps, sigma_scale = sig_scale,
       sigma_b_scale = ifelse(spec$transform[match(spec$random, pn)] == "identity",
                              stats::sd(y), 1))
}

# The functional forms of a nonlinear marker as backend strings.
.nl_forms <- function(ff, spec, m) {
  ff <- ff %||% "value"
  if (inherits(ff, "formula")) {
    stop("functional_forms for the nonlinear marker '", m, "' is a character vector, ",
         "e.g. c(\"value\", \"ttg\").", call. = FALSE)
  }
  ff <- as.character(ff)
  out <- character(0)
  for (f in ff) {
    if (f %in% c("value", "log_value", "slope")) { out <- c(out, f); next }
    if (f == "ttg") {
      if (!spec$kind %in% c("sf", "gsf"))
        stop("the 'ttg' association needs an sf or gsf trajectory.", call. = FALSE)
      out <- c(out, f); next
    }
    k <- match(f, spec$param_names)
    if (is.na(k)) stop("unknown association '", f, "' for marker '", m, "'.", call. = FALSE)
    out <- c(out, paste0("psi:", k - 1L))
  }
  out
}
