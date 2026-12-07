# ==============================================================================
# dev/analyze_m2_stress.R - where the divergences of the stress test fall.
#
# Reads jmjax_results/m2_stress/draws/*.rds (written by bench_m2_stress.R:
# every divergent draw and every 4th other draw, with the chain, the leapfrog
# steps and, for the jmjax arms, U = Q' b_std on the group-blocked basis) and
# writes, to jmjax_results/m2_stress/:
#   divergence_location.csv  per fit: divergences per chain; for the
#       divergent against the other draws, the mean of log SD(ks, arm B),
#       log SD(kg, arm B), the arm-B cell means of log ks / log kg and the
#       arm-B ks coordinate of U; and the share of divergences in the
#       lowest decile of the ks SD draws (0.1 if unrelated to it)
#   divergence_location.md   the same, summarised by design, level and arm
#   plots/*.png              log SD(ks, B) against U(arm B, ks), divergent
#                            draws in red, one fit per arm and level
#
#   Rscript dev/analyze_m2_stress.R [path/to/m2_stress]
# ==============================================================================
`%||%` <- function(a, b) if (is.null(a)) b else a
a <- commandArgs(TRUE)
dir <- if (length(a)) a[1] else path.expand("~/Documents/R/jmjax_results/m2_stress")
files <- list.files(file.path(dir, "draws"), pattern = "\\.rds$", full.names = TRUE)
dir.create(file.path(dir, "plots"), showWarnings = FALSE)
rows <- list()
for (f in files) {
  d <- readRDS(f)
  M <- d$M; dv <- as.logical(d$diverging)
  ls_ks <- log(M[, "D[omega_ks_B]"]); ls_kg <- log(M[, "D[omega_kg_B]"])
  fixed <- stats::sd(ls_ks) < 1e-12
  u <- if (!is.null(d$U) && length(dim(d$U)) == 3L) d$U[, dim(d$U)[2], 2] else rep(NA_real_, nrow(M))
  per_chain <- tapply(dv, d$chain, sum)
  low <- if (fixed || !any(dv)) NA_real_ else
    mean(ls_ks[dv] <= stats::quantile(ls_ks[!dv], 0.1))
  m <- function(x, w) if (any(w)) mean(x[w]) else NA_real_
  rows[[length(rows) + 1L]] <- data.frame(
    weeks = d$weeks %||% 6L, level = d$level, rep = d$rep, arm = d$arm,
    n_div = sum(dv), chains_with_div = sum(per_chain > 0),
    max_chain_share = if (any(dv)) max(per_chain) / sum(dv) else NA_real_,
    logsd_ks_div = m(ls_ks, dv), logsd_ks_rest = m(ls_ks, !dv),
    logsd_kg_div = m(ls_kg, dv), logsd_kg_rest = m(ls_kg, !dv),
    ks_B_div = m(M[, "beta_mu_ks_B"], dv), ks_B_rest = m(M[, "beta_mu_ks_B"], !dv),
    kg_B_div = m(M[, "beta_mu_kg_B"], dv), kg_B_rest = m(M[, "beta_mu_kg_B"], !dv),
    U_div = m(u, dv), U_rest = m(u, !dv), share_div_lowest_decile_ks_sd = low)
  if (d$rep == 1L && !fixed && any(is.finite(u))) {
    grDevices::png(file.path(dir, "plots", sprintf("w%02d_lev%.2f_%s.png", d$weeks %||% 6L,
                                                    d$level, d$arm)), 900, 700, res = 120)
    graphics::plot(ls_ks[!dv], u[!dv], pch = 16, cex = 0.3, col = grDevices::grey(0.6, 0.5),
                   xlab = "log SD(ks, arm B)", ylab = "U (arm B, ks)",
                   main = sprintf("%s, SD(ks, B) = %.2f, %d-weekly, rep 1: %d divergent",
                                  d$arm, d$level, d$weeks %||% 6L, sum(dv)))
    graphics::points(ls_ks[dv], u[dv], pch = 16, cex = 0.5, col = "red")
    grDevices::dev.off()
  }
}
R <- do.call(rbind, rows)
R <- R[order(R$weeks, R$level, R$arm, R$rep), ]
utils::write.csv(R, file.path(dir, "divergence_location.csv"), row.names = FALSE)

S <- do.call(rbind, lapply(split(R, list(R$weeks, R$level, R$arm), drop = TRUE), function(X) {
  data.frame(weeks = X$weeks[1], level = X$level[1], arm = X$arm[1], fits = nrow(X),
             fits_with_div = sum(X$n_div > 0), div_total = sum(X$n_div),
             median_max_chain_share = stats::median(X$max_chain_share, na.rm = TRUE),
             logsd_ks_div_minus_rest = stats::median(X$logsd_ks_div - X$logsd_ks_rest, na.rm = TRUE),
             logsd_kg_div_minus_rest = stats::median(X$logsd_kg_div - X$logsd_kg_rest, na.rm = TRUE),
             U_div_minus_rest = stats::median(X$U_div - X$U_rest, na.rm = TRUE),
             share_lowest_decile = stats::median(X$share_div_lowest_decile_ks_sd, na.rm = TRUE))
}))
S <- S[order(S$weeks, S$level, match(S$arm, c("A", "R", "C", "K", "AF", "RF", "CE"))), ]
fmt <- function(x) ifelse(is.na(x), "-", sprintf("%.2f", x))
L <- c("# Stress test: where the divergences fall", "",
       "Medians over the fits with divergences. 'share lowest decile': the share of divergent",
       "draws in the lowest decile of the ks SD (arm B) draws - 0.1 if unrelated to it.",
       "'max chain share': the largest share of a fit's divergences in one chain.", "",
       "| weeks | SD(ks,B) | arm | fits | with div | total div | max chain share | dlog SD ks | dlog SD kg | dU | share lowest decile |",
       "|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|",
       sprintf("| %d | %.2f | %s | %d | %d | %d | %s | %s | %s | %s | %s |", S$weeks, S$level, S$arm,
               S$fits, S$fits_with_div, S$div_total, fmt(S$median_max_chain_share),
               fmt(S$logsd_ks_div_minus_rest), fmt(S$logsd_kg_div_minus_rest),
               fmt(S$U_div_minus_rest), fmt(S$share_lowest_decile)))
writeLines(L, file.path(dir, "divergence_location.md")); cat(L, sep = "\n")
