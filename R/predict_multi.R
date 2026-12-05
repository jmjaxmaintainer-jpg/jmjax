# predict() for fits with several longitudinal markers (jmjax 0.6.0).
#
# Same scope and conventions as predict.jmjax() for one marker (R/predict.R):
# MCMC fits, subjects in the fitted data, the value association, everything
# per posterior draw from fit$posterior_samples (already on the user's
# scale), designs rebuilt from the formulas and the data as stored on the
# fit, with the spline/polynomial knots fixed from each marker's own data
# exactly as .jm_fit_multi() fixed them.

# Named population draws as an [S x k] matrix, columns in the given order.
.jmjax_named_draws <- function(ps, names) {
  if (!length(names)) return(NULL)
  do.call(cbind, lapply(names, function(nm) as.numeric(unlist(ps[[nm]]))))
}
.jmjax_numbered_names <- function(ps, prefix) {
  nm <- grep(paste0("^", prefix, "[0-9]+$"), names(ps), value = TRUE)
  nm[order(as.integer(sub(prefix, "", nm, fixed = TRUE)))]
}

.jmjax_predict_multi <- function(object, newdata, process, times, t_from, level,
                                 return_draws, markers) {
  mi <- object$model_info
  id_var <- mi$id_var; time_var <- mi$time_var
  all_m <- mi$markers
  if (is.null(object$data$long)) {
    stop("this fit was made with control$keep_data = FALSE; predict() needs the ",
         "fitted data for fits with several markers.", call. = FALSE)
  }
  if (process == "event" && !setequal(mi$alpha_names, paste0("alpha_", all_m))) {
    stop("predict(process = \"event\") currently supports the value association ",
         "only (this fit has: ", paste(mi$alpha_names, collapse = ", "), ").",
         call. = FALSE)
  }
  if (length(mi$nonlinear)) {
    stop("predict() does not yet cover fits with nonlinear markers.", call. = FALSE)
  }
  ps <- object$posterior_samples
  if (is.null(ps$b)) {
    stop("this fit was made with control$return_b_draws = FALSE, so the ",
         "per-subject random-effect draws predict() needs were not kept.",
         call. = FALSE)
  }
  if (is.null(markers)) markers <- all_m
  bad <- setdiff(markers, all_m)
  if (length(bad)) stop("unknown marker(s): ", paste(bad, collapse = ", "), call. = FALSE)

  dls <- object$data$long; ds <- object$data$surv
  ids <- if (is.null(newdata)) mi$subj_ids else {
    nd <- if (is.data.frame(newdata)) list(newdata) else newdata
    unique(unlist(lapply(nd, function(d) d[[id_var]])))
  }
  if (!length(ids)) stop("no subjects selected.", call. = FALSE)
  pos <- match(as.character(ids), as.character(mi$subj_ids))
  if (anyNA(pos)) {
    stop("for a fit with several markers, predict() covers subjects in the fitted ",
         "data only so far (new subjects are supported for one marker); not in the ",
         "fit: ", paste(utils::head(ids[is.na(pos)], 5), collapse = ", "), ".", call. = FALSE)
  }

  # Per-marker design builders on the original scale, as in .jm_fit_multi().
  bm <- mi$beta_map
  Qs <- vapply(all_m, function(m) sum(startsWith(mi$re_names, paste0(m, ":"))), 1L)
  qo <- c(0L, cumsum(Qs)); names(qo) <- c(all_m, ".end")
  Qtot <- sum(Qs)
  builders <- lapply(all_m, function(m) {
    d0 <- dls[[m]]
    tl <- .jmjax_fixed_terms(mi$long_formula[[m]], d0)
    tr <- .jmjax_fixed_terms(mi$random_formula[[m]], d0)
    bcx <- .mm_subject_covariates(mi$long_formula[[m]], time_var, d0, id_var, mi$subj_ids)
    bcz <- .mm_subject_covariates(mi$random_formula[[m]], time_var, d0, id_var, mi$subj_ids)
    beta <- .jmjax_named_draws(ps, bm$name[bm$marker == m])
    cols <- qo[[m]] + seq_len(Qs[[m]])
    list(
      beta = beta, cols = cols,
      m = function(i, t, bi) {                      # [S x length(t)]
        bx <- if (is.null(bcx)) NULL else bcx[rep(i, length(t)), , drop = FALSE]
        bz <- if (is.null(bcz)) NULL else bcz[rep(i, length(t)), , drop = FALSE]
        X <- build_time_design(tl, time_var, t, bx)
        Z <- build_time_design(tr, time_var, t, bz)
        if (ncol(X) != ncol(beta) || ncol(Z) != length(cols))
          stop("internal: rebuilt design for marker '", m, "' does not match the fit",
               call. = FALSE)
        beta %*% t(X) + bi[, cols, drop = FALSE] %*% t(Z)
      })
  })
  names(builders) <- all_m
  S <- nrow(builders[[1]]$beta)
  t_end <- max(mi$T_surv)
  out <- list(); draws <- list()

  if (process == "longitudinal") {
    for (k in seq_along(ids)) {
      i <- pos[k]
      bi <- .jmjax_b_draws(ps, i, Qtot)
      for (m in markers) {
        tt <- times
        if (is.null(tt)) {
          d0 <- dls[[m]]
          t_obs <- d0[[time_var]][as.character(d0[[id_var]]) == as.character(ids[k])]
          tt <- seq(min(c(t_obs, 0), na.rm = TRUE), mi$T_surv[i], length.out = 20)
        }
        D <- builders[[m]]$m(i, tt, bi)
        out[[length(out) + 1L]] <- data.frame(id = ids[k], marker = m, time = tt,
                                              .jmjax_summarise_draws(D, level),
                                              row.names = NULL)
        draws[[paste(ids[k], m, sep = ":")]] <- D
      }
    }
  } else {
    alpha <- .jmjax_named_draws(ps, paste0("alpha_", all_m))
    gnm <- .jmjax_numbered_names(ps, "gamma_")
    gamma <- .jmjax_named_draws(ps, gnm)
    if (!is.null(gamma)) {
      ds_ord <- ds[match(as.character(mi$subj_ids), as.character(ds[[id_var]])), , drop = FALSE]
      Wsurv <- build_baseline_covariates(mi$surv_formula, ds_ord)
    }
    is_spline <- !is.null(object$spline_info)
    if (is_spline) {
      Wsp <- .jmjax_named_draws(ps, .jmjax_numbered_names(ps, "W"))
    } else {
      log_lambda0 <- as.numeric(unlist(ps$log_lambda0)); shape <- as.numeric(unlist(ps$shape))
    }
    log_h0 <- function(s) {
      if (is_spline) return(Wsp %*% t(object$spline_info$basis(s)))
      outer(log(shape), rep(1, length(s))) + outer(shape - 1, log(s)) + log_lambda0
    }
    gl <- gauss_legendre_01(8L)
    brk <- if (is_spline) unique(object$spline_info$knots) else numeric(0)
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
      bi <- .jmjax_b_draws(ps, i, Qtot)
      lin <- if (is.null(gamma)) rep(0, S) else as.numeric(gamma %*% Wsurv[i, ])
      grid <- sort(unique(c(t0, uu, brk[brk > t0 & brk < max(uu)])))
      G <- length(grid) - 1L; K <- length(gl$nodes)
      if (G > 0L) {
        a <- grid[-length(grid)]; w_len <- diff(grid)
        s <- as.vector(outer(gl$nodes, w_len) + matrix(a, K, G, byrow = TRUE))
        s_eval <- pmax(s, 1e-12)
        eta <- log_h0(s_eval) + lin
        for (j in seq_along(all_m)) eta <- eta + alpha[, j] * builders[[all_m[j]]]$m(i, s_eval, bi)
        h <- exp(eta)
        Wm <- matrix(0, K * G, G)
        Wm[cbind(seq_len(K * G), rep(seq_len(G), each = K))] <- as.vector(outer(gl$weights, w_len))
        Hcum <- cbind(0, (h %*% Wm) %*% upper.tri(diag(G), diag = TRUE))
      } else {
        Hcum <- matrix(0, S, 1L)
      }
      D <- exp(-Hcum[, match(uu, grid), drop = FALSE])
      out[[length(out) + 1L]] <- data.frame(id = ids[k], t_from = t0, time = uu,
                                            .jmjax_summarise_draws(D, level),
                                            row.names = NULL)
      draws[[as.character(ids[k])]] <- D
    }
  }
  res <- do.call(rbind, out)
  if (isTRUE(return_draws)) attr(res, "draws") <- draws
  res
}
