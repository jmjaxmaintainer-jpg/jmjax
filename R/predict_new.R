# Dynamic prediction for NEW subjects (jmjax 0.6.0) - one longitudinal
# marker, MCMC fits, the "value" association.
#
# A new subject's random effects are not in the fit. For each posterior
# draw theta^(s) of the population parameters, they are drawn from their
# conditional distribution given the subject's own history,
#     p(b | y_obs, T > t_from, theta^(s))
#       propto N(b; 0, D^(s)) prod_j N(y_j; x_j' beta^(s) + z_j' b, sigma_e^(s))
#              exp{-H(t_from | b, theta^(s))},
# with a short random-walk Metropolis chain per draw, all draws run in
# parallel as matrix operations and started at the conditional mode at the
# posterior means (the approach JMbayes2 takes). Predictions then use
# (theta^(s), b^(s)) exactly as for a fitted subject. For a censored
# subject of the fit, this conditional is the fit's own full conditional of
# b_i given theta, so a fitted subject entered under a new id reproduces
# its in-sample predictions within Monte Carlo error (test-predict.R).
#
# Only the observations at or before t_from are used: the prediction is
# conditional on what was known at t_from, as dynamic prediction should be.

# Per-draw random-effects precision [S x q x q] from sigma_b and the
# correlations (rho for q = 2, rho_i_j for q >= 3; none for q = 1 or a
# model without correlations).
.jmjax_prior_precision <- function(ps, q) {
  sb <- .jmjax_site_matrix(ps, "sigma_b")
  S <- nrow(sb)
  R <- array(0, c(S, q, q))
  for (a in seq_len(q)) R[, a, a] <- 1
  if (q == 2L && !is.null(ps$rho)) {
    r <- as.numeric(.jmjax_site_matrix(ps, "rho"))
    R[, 1, 2] <- R[, 2, 1] <- r
  } else if (q >= 3L) {
    for (i in 0:(q - 2L)) for (j in (i + 1L):(q - 1L)) {
      nm <- sprintf("rho_%d_%d", i, j)
      if (!is.null(ps[[nm]])) {
        r <- as.numeric(.jmjax_site_matrix(ps, nm))
        R[, i + 1L, j + 1L] <- R[, j + 1L, i + 1L] <- r
      }
    }
  }
  P <- array(0, c(S, q, q))
  for (s in seq_len(S)) {
    D <- (sb[s, ] %o% sb[s, ]) * R[s, , ]
    P[s, , ] <- chol2inv(chol(D))
  }
  P
}

# b' P b for each draw: b [S x q], P [S x q x q].
.jmjax_quad_form <- function(b, P) {
  q <- ncol(b); out <- numeric(nrow(b))
  for (a in seq_len(q)) for (c in seq_len(q)) out <- out + b[, a] * b[, c] * P[, a, c]
  out
}

# Gauss-Legendre nodes and weights on [t0, t1], split at the knots
# (composite 8-point rule, as in predict()).
.jmjax_gl_pieces <- function(t0, t1, brk) {
  gl <- gauss_legendre_01(8L)
  grid <- sort(unique(c(t0, brk[brk > t0 & brk < t1], t1)))
  if (length(grid) < 2L) return(list(s = numeric(0), w = numeric(0)))
  a <- grid[-length(grid)]; len <- diff(grid); K <- length(gl$nodes)
  list(s = as.vector(outer(gl$nodes, len) + matrix(a, K, length(a), byrow = TRUE)),
       w = as.vector(outer(gl$weights, len)))
}

# Covariate rows for new subjects, built together with the fitted data so
# that factor levels (and hence the design's columns) are those of the fit.
.jmjax_new_covariates <- function(object, newdata, new_ids) {
  mi <- object$model_info; id_var <- mi$id_var; time_var <- mi$time_var
  lvars <- setdiff(all.vars(mi$long_formula)[-1L], c(time_var, id_var))
  svars <- setdiff(all.vars(stats::delete.response(stats::terms(mi$surv_formula))), id_var)
  dl <- object$data$long; ds <- object$data$surv
  miss <- setdiff(c(lvars, svars), names(newdata))
  if (length(miss)) {
    stop("newdata lacks the covariate(s) ", paste(miss, collapse = ", "),
         " needed for new subjects.", call. = FALSE)
  }
  first <- newdata[!duplicated(newdata[[id_var]]), , drop = FALSE]
  first <- first[match(as.character(new_ids), as.character(first[[id_var]])), , drop = FALSE]
  combine <- function(old, vars) {
    if (!length(vars)) return(NULL)
    nw <- first[, vars, drop = FALSE]
    if (is.null(old)) {
      for (v in vars) if (is.character(nw[[v]])) nw[[v]] <- factor(nw[[v]])
      return(nw)
    }
    old1 <- old[!duplicated(old[[id_var]]), vars, drop = FALSE]
    all <- rbind(old1, nw)
    for (v in vars) {
      if (is.character(all[[v]]) || is.factor(all[[v]])) {
        lev <- if (is.factor(old1[[v]])) levels(old1[[v]]) else sort(unique(as.character(old1[[v]])))
        bad <- setdiff(unique(as.character(nw[[v]])), lev)
        if (length(bad)) stop("covariate '", v, "' of a new subject has level(s) not in the fit: ",
                              paste(bad, collapse = ", "), call. = FALSE)
        all[[v]] <- factor(as.character(all[[v]]), levels = lev)
      }
    }
    all[nrow(old1) + seq_len(nrow(nw)), , drop = FALSE]
  }
  for (v in lvars) {
    nv <- tapply(newdata[[v]], newdata[[id_var]], function(x) length(unique(x)))
    if (any(nv > 1L)) stop("covariate '", v, "' varies within a new subject; only ",
                           "time-constant covariates are supported.", call. = FALSE)
  }
  W <- NULL
  if (length(svars)) {
    sv <- combine(ds, svars)
    W <- stats::model.matrix(stats::delete.response(stats::terms(mi$surv_formula)), sv)
    W <- W[, colnames(W) != "(Intercept)", drop = FALSE]
  }
  list(long = combine(dl, lvars), W = W)
}

# Draws of a new subject's random effects [S x q].
.jmjax_draw_new_b <- function(ctx, y, X, Z, Xq, Zq, wq, lin, n_mh) {
  S <- ctx$S; q <- ctx$q
  mu_fix <- ctx$beta %*% t(X)                                  # [S x n]
  eta_fix <- if (length(wq)) ctx$log_h0(pmax(ctx$sq, 1e-12)) + lin +
    ctx$alpha * (ctx$beta %*% t(Xq)) else NULL                  # [S x K]
  logp <- function(b) {
    r <- matrix(y, S, length(y), byrow = TRUE) - mu_fix - b %*% t(Z)
    lp <- -0.5 * .jmjax_quad_form(b, ctx$P) - 0.5 * rowSums(r^2) / ctx$sig2
    if (!is.null(eta_fix)) {
      lp <- lp - as.vector(exp(eta_fix + ctx$alpha * (b %*% t(Zq))) %*% wq)
    }
    lp
  }
  # Start: the conditional mode at the posterior means, and the curvature
  # there for the proposal.
  bar <- function(M) matrix(colMeans(M), 1)
  Pbar <- apply(ctx$P, c(2, 3), mean)
  f1 <- function(bv) {
    b <- matrix(bv, 1)
    r <- y - as.vector(bar(ctx$beta) %*% t(X)) - as.vector(b %*% t(Z))
    v <- 0.5 * sum(b %*% Pbar * b) + 0.5 * sum(r^2) / mean(ctx$sig2)
    if (!is.null(eta_fix)) {
      v <- v + sum(exp(colMeans(eta_fix) + mean(ctx$alpha) * as.vector(b %*% t(Zq))) * wq)
    }
    v
  }
  op <- stats::optim(rep(0, q), f1, method = "BFGS", hessian = TRUE)
  V <- tryCatch(chol2inv(chol(op$hessian)), error = function(e) chol2inv(chol(Pbar)))
  Lp <- t(chol(V))
  b <- matrix(op$par, S, q, byrow = TRUE)
  lp <- logp(b)
  scale <- 2.38 / sqrt(q); acc <- 0; kept <- 0
  for (it in seq_len(n_mh)) {
    prop <- b + scale * (matrix(stats::rnorm(S * q), S, q) %*% t(Lp))
    lpp <- logp(prop)
    ok <- is.finite(lpp) & (log(stats::runif(S)) < lpp - lp)
    b[ok, ] <- prop[ok, ]; lp[ok] <- lpp[ok]
    if (it <= n_mh %/% 2L) {                       # adapt the scale in the first half
      if (it %% 25L == 0L) {
        a <- mean(ok)
        scale <- scale * if (a < 0.15) 0.6 else if (a > 0.5) 1.5 else 1
      }
    } else {
      acc <- acc + sum(ok); kept <- kept + S
    }
  }
  attr(b, "acceptance") <- acc / max(kept, 1)
  b
}

.jmjax_predict_new <- function(object, newdata, new_ids, process, times, t_from,
                               level, n_mh = 200L) {
  mi <- object$model_info; id_var <- mi$id_var; time_var <- mi$time_var
  ps <- object$posterior_samples
  beta <- .jmjax_site_matrix(ps, "beta"); S <- nrow(beta)
  lt <- mi$long_terms %||% mi$long_formula
  rt <- mi$random_terms %||% mi$random_formula
  q <- ncol(build_time_design(rt, time_var, 0))
  resp <- all.vars(mi$long_formula)[1L]
  if (!resp %in% names(newdata)) {
    stop("newdata needs the response '", resp, "' for new subjects (their history).",
         call. = FALSE)
  }
  cov <- .jmjax_new_covariates(object, newdata, new_ids)
  alpha <- as.numeric(.jmjax_site_matrix(ps, "alpha"))
  gamma <- .jmjax_site_matrix(ps, "gamma")
  is_spline <- !is.null(object$spline_info)
  if (is_spline) {
    Wsp <- .jmjax_site_matrix(ps, "W")
    log_h0 <- function(s) Wsp %*% t(object$spline_info$basis(s))
  } else {
    log_lambda0 <- as.numeric(.jmjax_site_matrix(ps, "log_lambda0"))
    shape <- as.numeric(.jmjax_site_matrix(ps, "shape"))
    log_h0 <- function(s) outer(log(shape), rep(1, length(s))) +
      outer(shape - 1, log(s)) + log_lambda0
  }
  brk <- if (is_spline) unique(object$spline_info$knots) else numeric(0)
  ctx <- list(S = S, q = q, beta = beta, alpha = alpha, log_h0 = log_h0,
              sig2 = as.numeric(.jmjax_site_matrix(ps, "sigma_e"))^2,
              P = .jmjax_prior_precision(ps, q))
  t_end <- max(mi$T_surv)
  t0_all <- if (is.null(t_from)) rep(NA_real_, length(new_ids)) else rep_len(t_from, length(new_ids))

  out <- vector("list", length(new_ids)); draws <- out; acc <- numeric(length(new_ids))
  for (k in seq_along(new_ids)) {
    rows <- newdata[as.character(newdata[[id_var]]) == as.character(new_ids[k]), , drop = FALSE]
    rows <- rows[is.finite(rows[[time_var]]) & !is.na(rows[[resp]]), , drop = FALSE]
    t0 <- if (is.na(t0_all[k])) max(rows[[time_var]]) else t0_all[k]
    if (t0 > t_end) {
      stop("t_from (", signif(t0, 4), ") for new subject ", new_ids[k], " is after the last ",
           "follow-up time in the fit (", signif(t_end, 4), "): the baseline hazard is not ",
           "defined there.", call. = FALSE)
    }
    rows <- rows[rows[[time_var]] <= t0, , drop = FALSE]
    bc <- if (is.null(cov$long)) NULL else cov$long[k, , drop = FALSE]
    Xat <- function(t) build_time_design(lt, time_var, t,
                                         if (is.null(bc)) NULL else bc[rep(1L, length(t)), , drop = FALSE])
    Zat <- function(t) build_time_design(rt, time_var, t)
    lin <- if (is.null(gamma)) rep(0, S) else as.numeric(gamma %*% cov$W[k, ])
    qd <- .jmjax_gl_pieces(0, t0, brk)
    ctx$sq <- qd$s
    if (nrow(rows)) {
      X <- Xat(rows[[time_var]]); Z <- Zat(rows[[time_var]]); y <- rows[[resp]]
    } else {                                          # no history: the prior, given survival
      X <- matrix(0, 0, ncol(beta)); Z <- matrix(0, 0, q); y <- numeric(0)
    }
    Xq <- if (length(qd$s)) Xat(pmax(qd$s, 1e-12)) else NULL
    Zq <- if (length(qd$s)) Zat(pmax(qd$s, 1e-12)) else NULL
    bi <- .jmjax_draw_new_b(ctx, y, X, Z, Xq, Zq, qd$w, lin, n_mh)
    acc[k] <- attr(bi, "acceptance")
    m_draws <- function(t) beta %*% t(Xat(t)) + bi %*% t(Zat(t))

    if (process == "longitudinal") {
      tt <- times %||% seq(min(c(rows[[time_var]], 0)), t_end, length.out = 20)
      D <- m_draws(tt)
      out[[k]] <- data.frame(id = new_ids[k], time = tt, .jmjax_summarise_draws(D, level),
                             row.names = NULL)
    } else {
      uu <- if (is.null(times)) seq(t0, t_end, length.out = 20) else sort(times)
      if (any(uu > t_end)) {
        warning("times after the last follow-up time in the fit (", signif(t_end, 4),
                ") dropped: the baseline hazard is not defined there.", call. = FALSE)
        uu <- uu[uu <= t_end]
      }
      if (any(uu < t0)) {
        warning("times before t_from dropped for subject ", new_ids[k], call. = FALSE)
        uu <- uu[uu >= t0]
      }
      if (!length(uu)) next
      H <- vapply(uu, function(u) {
        p <- .jmjax_gl_pieces(t0, u, brk)
        if (!length(p$s)) return(rep(0, S))
        s <- pmax(p$s, 1e-12)
        as.vector(exp(log_h0(s) + lin + alpha * m_draws(s)) %*% p$w)
      }, numeric(S))
      D <- exp(-matrix(H, S))
      out[[k]] <- data.frame(id = new_ids[k], t_from = t0, time = uu,
                             .jmjax_summarise_draws(D, level), row.names = NULL)
    }
    draws[[k]] <- D
  }
  res <- do.call(rbind, out)
  attr(res, "draws") <- stats::setNames(draws, as.character(new_ids))
  attr(res, "new_subjects") <- data.frame(id = new_ids, mh_acceptance = acc)
  res
}
