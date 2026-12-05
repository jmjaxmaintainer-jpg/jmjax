# predict() for jmjax fits - phase 1.
#
# Scope: MCMC fits, subjects that were in the fitted data, the "value"
# association, any number of random effects, spline or Weibull baseline hazard, baseline
# survival covariates. Everything is computed per posterior draw from
# fit$posterior_samples, which jm_fit() has already put back on the
# original scale (standardized covariates and scale_time undone), and the
# design is rebuilt from the formulas and data as the user supplied them
# (fit$model_info, fit$data). NEW subjects (0.6.0, one marker): their random
# effects are drawn from their own history per posterior draw - see
# R/predict_new.R.

# Internal: one sampling site as a [n_draws x k] matrix.
.jmjax_site_matrix <- function(ps, site) {
  d <- ps[[site]]
  if (is.null(d)) return(NULL)
  if (is.matrix(d)) return(d)
  if (is.list(d)) {
    return(do.call(rbind, lapply(d, function(z) as.numeric(unlist(z)))))
  }
  matrix(as.numeric(d), ncol = 1L)
}

# Internal: the random-effect draws of subject position `i` (in fit order)
# as [n_draws x q]. posterior_samples$b holds, per draw, either a flat
# [N] vector (q = 1), a list of per-subject [q] vectors, or an [N x q]
# matrix (q >= 2) - see the scale_time conversion in jm_fit(), which
# handles the same three shapes.
.jmjax_b_draws <- function(ps, i, q) {
  t(vapply(ps$b, function(d) {
    if (q == 1L) return(as.numeric(unlist(d))[i])
    if (is.list(d)) return(as.numeric(unlist(d[[i]])))
    as.numeric(as.matrix(d)[i, ])
  }, numeric(q)))
}

.jmjax_summarise_draws <- function(D, level) {
  a <- (1 - level) / 2
  cbind(estimate = colMeans(D),
        lower = apply(D, 2, stats::quantile, probs = a, names = FALSE),
        upper = apply(D, 2, stats::quantile, probs = 1 - a, names = FALSE))
}

#' Predictions from a jmjax fit
#'
#' Subject-specific predictions for subjects in the fitted data, from the
#' posterior draws of an MCMC fit: the longitudinal marker trajectory, or
#' the conditional survival probability \eqn{P(T > u \mid T > t)}.
#'
#' For each posterior draw \eqn{s}, the marker mean is
#' \eqn{m_i^{(s)}(t) = x_i(t)'\beta^{(s)} + z_i(t)'b_i^{(s)}} (the mean
#' trajectory, without measurement error), and the hazard is
#' \eqn{h_0^{(s)}(t)\exp(w_i'\gamma^{(s)} + \alpha^{(s)} m_i^{(s)}(t))}.
#' The survival probability is \eqn{\exp\{-\int_t^u h^{(s)}(v)\,dv\}},
#' integrated with composite 8-point Gauss-Legendre quadrature split at
#' the spline knots. The estimate is the
#' posterior mean over draws and the interval the equal-tailed posterior
#' interval.
#'
#' The random effects are the ones sampled with the model, so they condition
#' on each subject's full observed data - all marker values, and survival up
#' to the subject's follow-up time. For a subject who was censored, that is
#' exactly the information \eqn{P(T > u \mid T > t_{cens})} should use, and
#' is the default \code{t_from}.
#'
#' \strong{New subjects (dynamic prediction).} Rows of \code{newdata} whose
#' id is not in the fit are a new subject's history: the marker values and
#' time-constant covariates (survival covariates too) observed up to
#' \code{t_from} (default: the subject's last observation time). For each
#' posterior draw of the population parameters, the subject's random
#' effects are drawn from their conditional distribution given that
#' history and survival to \code{t_from}, with a short Metropolis chain per
#' draw (\code{n_mh} steps; JMbayes2 does the same), and the predictions
#' follow as for a fitted subject. Observations after \code{t_from} are
#' ignored. The draws use R's random-number generator (\code{set.seed()}
#' for reproducible output); the chains' acceptance rates are in
#' \code{attr(, "new_subjects")}. One longitudinal marker for now.
#'
#' Scope: MCMC methods and the default \code{value} association.
#' Maximum-likelihood fits and the \code{delta}/\code{area}/\code{area_avg}
#' associations stop with an error saying so.
#'
#' @param object A \code{"jmjax"} fit from \code{\link{jm_bayes}()} (or an
#'   MCMC method of \code{jm_fit()}).
#' @param newdata Optional long-format data frame whose \code{id_var}
#'   values select the subjects to predict for: subjects of the fit, or new
#'   subjects with their history (see Details). Default: every subject of
#'   the fit. Required (and then also the source of covariate values) when
#'   the fit was made with \code{control$keep_data = FALSE}.
#' @param process \code{"longitudinal"} for the marker trajectory,
#'   \code{"event"} for conditional survival probabilities.
#' @param times Prediction times, shared by all subjects. Default: 20 points
#'   per subject - for \code{"longitudinal"} from the first visit to the end
#'   of follow-up, for \code{"event"} from \code{t_from} to the end of
#'   follow-up in the data. Event predictions are only available up to the
#'   largest follow-up time in the fit (the baseline hazard is not defined
#'   beyond it); later times are dropped with a warning.
#' @param t_from For \code{"event"}: the time the subject is known to have
#'   survived to. A single value, or one per subject. Default: each
#'   subject's follow-up time in the fit.
#' @param level Coverage of the posterior intervals.
#' @param return_draws If \code{TRUE}, the per-draw values are attached as
#'   attribute \code{"draws"}: a list, one \code{[n_draws x n_times]}
#'   matrix per subject (per subject and marker, named \code{"id:marker"},
#'   for the trajectories of a fit with several markers).
#' @param markers For a fit with several markers and \code{process =
#'   "longitudinal"}: which markers' trajectories to predict (names as in
#'   \code{long_formula}). Default: all.
#' @param n_mh For new subjects: Metropolis steps per posterior draw
#'   (default 200; the first half adapts the proposal scale).
#' @param ... Unused.
#' @return A data frame with columns \code{id}, \code{time},
#'   \code{estimate}, \code{lower}, \code{upper} (and \code{t_from} for
#'   \code{"event"}), one row per subject and time; with several markers,
#'   trajectories also have a \code{marker} column (one row per subject,
#'   marker and time).
#'
#' @section Several markers:
#' For a fit with several longitudinal markers the same scope applies:
#' trajectories of each marker, \eqn{m_{ik}^{(s)}(t)}, and survival with
#' the hazard \eqn{h_0^{(s)}(t)\exp(w_i'\gamma^{(s)} + \sum_k
#' \alpha_k^{(s)} m_{ik}^{(s)}(t))}, from the joint posterior draws of all
#' markers' random effects. Event predictions need the value association
#' for every marker.
#' @examplesIf jmjax_available() && requireNamespace("JM", quietly = TRUE)
#' \donttest{
#' data("pbc2", "pbc2.id", package = "JM")
#' pbc2$log_bili <- log(pbc2$serBilir)
#' fit <- jm_bayes(log_bili ~ year, survival::Surv(years, status2) ~ drug,
#'                 data_long = pbc2, data_surv = pbc2.id,
#'                 id_var = "id", time_var = "year",
#'                 random_effects = "intercept_slope", random_formula = ~ year,
#'                 warmup = 500, samples = 500)
#' id_c <- pbc2.id$id[pbc2.id$status2 == 0 & pbc2.id$years < 8][1]
#' nd <- pbc2[pbc2$id == id_c, ]
#'
#' # the marker trajectory (on the log-bilirubin scale) ...
#' predict(fit, newdata = nd, times = 0:5)
#' # ... and survival from the end of follow-up onwards
#' predict(fit, newdata = nd, process = "event")
#' }
#' @importFrom stats predict
#' @export
predict.jmjax <- function(object, newdata = NULL,
                          process = c("longitudinal", "event"),
                          times = NULL, t_from = NULL, level = 0.95,
                          return_draws = FALSE, markers = NULL, n_mh = 200L, ...) {
  process <- match.arg(process)
  if (isTRUE(object$model_info$multi)) {
    return(.jmjax_predict_multi(object, newdata, process, times, t_from, level,
                                return_draws, markers))
  }
  if (!.jmjax_is_mcmc(object)) {
    stop("predict() currently supports Bayesian fits (jm_bayes(); the MCMC ",
         "methods only): maximum-likelihood fits do not store per-subject ",
         "random effects.", call. = FALSE)
  }
  mi <- object$model_info
  if (is.null(mi)) {
    stop("this fit was made before jmjax 0.3.0 and lacks what predict() ",
         "needs; refit it.", call. = FALSE)
  }
  if (!identical(mi$assoc_types, "value")) {
    stop("predict() currently supports the default 'value' association ",
         "only (this fit uses: ", paste(mi$assoc_types, collapse = ", "), ").",
         call. = FALSE)
  }
  id_var <- mi$id_var; time_var <- mi$time_var

  # --- data: stored on the fit, or supplied --------------------------------
  dl <- object$data$long
  ds <- object$data$surv
  if (is.null(dl)) {
    if (is.null(newdata)) {
      stop("this fit was made with control$keep_data = FALSE, so `newdata` ",
           "is required.", call. = FALSE)
    }
    dl <- newdata
    ds <- newdata[!duplicated(newdata[[id_var]]), , drop = FALSE]
  }
  ids <- if (is.null(newdata)) mi$subj_ids else unique(newdata[[id_var]])
  if (!length(ids)) {
    stop("no subjects selected: `newdata` has no rows (or no '", id_var,
         "' column).", call. = FALSE)
  }
  pos <- match(as.character(ids), as.character(mi$subj_ids))
  if (anyNA(pos)) {
    # New subjects: drawn from their own history (R/predict_new.R); the
    # fitted ones, if any, as below; results in the order of `ids`.
    t0v <- if (is.null(t_from)) NULL else rep_len(t_from, length(ids))
    is_new <- is.na(pos)
    res_new <- .jmjax_predict_new(object, newdata, ids[is_new], process, times,
                                  t0v[is_new], level, n_mh = n_mh)
    res <- res_new
    if (any(!is_new)) {
      res_old <- predict.jmjax(object, newdata[!(as.character(newdata[[id_var]]) %in%
                                                 as.character(ids[is_new])), , drop = FALSE],
                               process = process, times = times, t_from = t0v[!is_new],
                               level = level, return_draws = TRUE)
      res <- rbind(res_old, res_new)
      res <- res[order(match(as.character(res$id), as.character(ids))), , drop = FALSE]
      rownames(res) <- NULL
      dr <- c(attr(res_old, "draws"), attr(res_new, "draws"))
      attr(res, "draws") <- dr[as.character(ids)]
      attr(res, "new_subjects") <- attr(res_new, "new_subjects")
    }
    if (!isTRUE(return_draws)) attr(res, "draws") <- NULL
    return(res)
  }

  # Covariates are built for ALL fitted subjects at once, exactly as
  # jm_fit() built them, then indexed - building them per subject would
  # drop unused factor levels and change the design.
  bcl <- extract_baseline_covariates_long(mi$long_formula, time_var, dl,
                                          id_var, mi$subj_ids)

  ps <- object$posterior_samples
  beta <- .jmjax_site_matrix(ps, "beta")
  S <- nrow(beta)
  # Knot-fixed terms from the fit (older fits: the plain formulas).
  lt <- mi$long_terms %||% mi$long_formula
  rt <- mi$random_terms %||% mi$random_formula
  q <- ncol(build_time_design(rt, time_var, 0))

  X_at <- function(i, t) {
    bc <- if (is.null(bcl)) NULL else bcl[rep(i, length(t)), , drop = FALSE]
    X <- build_time_design(lt, time_var, t, bc)
    if (ncol(X) != ncol(beta)) {
      stop("internal: rebuilt design has ", ncol(X), " columns but beta has ",
           ncol(beta), call. = FALSE)
    }
    X
  }
  Z_at <- function(t) build_time_design(rt, time_var, t)
  m_draws <- function(i, t, bi) {          # [S x length(t)]
    beta %*% t(X_at(i, t)) + bi %*% t(Z_at(t))
  }

  t_end <- max(mi$T_surv)
  out <- vector("list", length(ids)); draws <- vector("list", length(ids))

  if (process == "longitudinal") {
    for (k in seq_along(ids)) {
      i <- pos[k]
      tt <- times
      if (is.null(tt)) {
        t_obs <- dl[[time_var]][as.character(dl[[id_var]]) == as.character(ids[k])]
        tt <- seq(min(c(t_obs, 0), na.rm = TRUE), mi$T_surv[i], length.out = 20)
      }
      D <- m_draws(i, tt, .jmjax_b_draws(ps, i, q))
      out[[k]] <- data.frame(id = ids[k], time = tt,
                             .jmjax_summarise_draws(D, level), row.names = NULL)
      draws[[k]] <- D
    }
  } else {
    alpha <- as.numeric(.jmjax_site_matrix(ps, "alpha"))
    gamma <- .jmjax_site_matrix(ps, "gamma")
    if (!is.null(gamma)) {
      ds_ord <- ds[match(as.character(mi$subj_ids), as.character(ds[[id_var]])), , drop = FALSE]
      Wsurv <- build_baseline_covariates(mi$surv_formula, ds_ord)
    }
    is_spline <- !is.null(object$spline_info)
    if (is_spline) {
      Wsp <- .jmjax_site_matrix(ps, "W")
    } else {
      log_lambda0 <- as.numeric(.jmjax_site_matrix(ps, "log_lambda0"))
      shape <- as.numeric(.jmjax_site_matrix(ps, "shape"))
    }
    log_h0 <- function(s) {                 # [S x length(s)]
      if (is_spline) return(Wsp %*% t(object$spline_info$basis(s)))
      outer(log(shape), rep(1, length(s))) +
        outer(shape - 1, log(s)) + log_lambda0
    }
    # Composite Gauss-Legendre: the interval is split at every prediction
    # time and at every spline knot, and an 8-point rule is used on each
    # piece. The spline baseline hazard has a kink in a higher derivative
    # at each knot, which a single rule across the whole interval
    # integrates only to ~1e-5; on knot-free pieces the integrand is
    # smooth and the rule is accurate to ~1e-10 (checked against
    # stats::integrate() in test-predict.R).
    gl <- gauss_legendre_01(8L)
    brk <- if (!is.null(object$spline_info)) unique(object$spline_info$knots) else numeric(0)
    t0_all <- if (is.null(t_from)) mi$T_surv[pos] else rep_len(t_from, length(ids))

    for (k in seq_along(ids)) {
      i <- pos[k]; t0 <- t0_all[k]
      uu <- if (is.null(times)) seq(t0, t_end, length.out = 20) else sort(times)
      if (any(uu > t_end)) {
        warning("times after the last follow-up time in the fit (", signif(t_end, 4),
                ") dropped: the baseline hazard is not defined there.", call. = FALSE)
        uu <- uu[uu <= t_end]
      }
      if (any(uu < t0)) {
        warning("times before t_from dropped for subject ", ids[k], call. = FALSE)
        uu <- uu[uu >= t0]
      }
      if (!length(uu)) next
      bi <- .jmjax_b_draws(ps, i, q)
      lin <- if (is.null(gamma)) rep(0, S) else as.numeric(gamma %*% Wsurv[i, ])
      # Pieces: consecutive points of t_from, the prediction times and the
      # knots in between. Integrate each piece once, then accumulate, so
      # the cumulative hazard at u_j is the sum of the pieces up to u_j.
      grid <- sort(unique(c(t0, uu, brk[brk > t0 & brk < max(uu)])))
      G <- length(grid) - 1L
      K <- length(gl$nodes)
      if (G > 0L) {
        a <- grid[-length(grid)]; w_len <- diff(grid)
        s <- as.vector(outer(gl$nodes, w_len) + matrix(a, K, G, byrow = TRUE))
        s_eval <- pmax(s, 1e-12)                       # log(s) for Weibull at t0 = 0
        h <- exp(log_h0(s_eval) + lin + alpha * m_draws(i, s_eval, bi))  # [S x (K*G)]
        Wm <- matrix(0, K * G, G)
        Wm[cbind(seq_len(K * G), rep(seq_len(G), each = K))] <-
          as.vector(outer(gl$weights, w_len))
        Hseg <- h %*% Wm                               # [S x G], one column per piece
        Hcum <- cbind(0, Hseg %*% upper.tri(diag(G), diag = TRUE))  # at each grid point
      } else {
        Hcum <- matrix(0, S, 1L)
      }
      H <- Hcum[, match(uu, grid), drop = FALSE]
      D <- exp(-H)
      out[[k]] <- data.frame(id = ids[k], t_from = t0, time = uu,
                             .jmjax_summarise_draws(D, level), row.names = NULL)
      draws[[k]] <- D
    }
  }

  res <- do.call(rbind, out)
  if (isTRUE(return_draws)) attr(res, "draws") <- stats::setNames(draws, as.character(ids))
  res
}
