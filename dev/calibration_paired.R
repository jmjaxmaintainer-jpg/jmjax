# ==============================================================================
# dev/calibration_paired.R - the paired calibration comparison (JCGS revision,
# AE item 5; supplement Table S2's companion).
#
# Reads dev/study_calibration.R's result file and compares two arms fitted to
# the SAME datasets (rep r = simulated data seed 7000 + r):
#   - discordant coverage counts per estimand and level, with an exact
#     McNemar test (two-sided binomial test on the discordant pairs);
#   - interval-endpoint differences in posterior SDs (|q_rot - q_unrot| /
#     posterior SD of the unrotated fit), for the 2.5% and 97.5% endpoints;
#   - per arm: coverage, and the SD ratio mean(posterior SD) / SD(posterior
#     means) with a delta-method standard error, which is how the beta_0
#     ratio is judged.
# Only replicates where both arms pass the script's R-hat gate are paired.
#
#   CAL_OUT=<file> Rscript dev/calibration_paired.R
#   PAIR_ARMS=A,A_rotdense (default), PAIR_DESIGN=linear (default)
#   PAIR_MD=<file.md> also writes the tables as markdown
# ==============================================================================
`%||%` <- function(a, b) if (is.null(a)) b else a
OUT    <- Sys.getenv("CAL_OUT", "dev/calibration_results_rotall.csv")
ARMS   <- strsplit(Sys.getenv("PAIR_ARMS", "A,A_rotdense"), ",")[[1]]
DESIGN <- Sys.getenv("PAIR_DESIGN", "linear")
MD     <- Sys.getenv("PAIR_MD", "")
RHAT_MAX <- as.numeric(Sys.getenv("PAIR_RHAT", "1.05"))   # the R-hat gate of study_calibration.R
stopifnot(length(ARMS) == 2L)

R <- utils::read.csv(OUT, stringsAsFactors = FALSE)
R <- R[R$design == DESIGN & R$arm %in% ARMS, ]
if (!nrow(R)) stop("no rows for design ", DESIGN, " and arms ", paste(ARMS, collapse = ","),
                   " in ", OUT, call. = FALSE)
ok <- unique(R[is.finite(R$rhat_reg) & R$rhat_reg <= RHAT_MAX, c("arm", "rep")])
both <- intersect(ok$rep[ok$arm == ARMS[1]], ok$rep[ok$arm == ARMS[2]])
cat(sprintf("%s: design %s, arms %s vs %s; %d replicates with both arms passing R-hat <= %.2f (of %d)\n\n",
            basename(OUT), DESIGN, ARMS[1], ARMS[2], length(both), RHAT_MAX,
            length(unique(R$rep))))
if (!length(both)) { cat("No replicate passed the gate in both arms - nothing to pair.\n"); quit(save = "no", status = 0) }
R <- R[R$rep %in% both, ]
params <- intersect(c("beta_0", "beta_slope", "alpha", "sigma_b0"), unique(R$param))

lines <- character(0)
emit <- function(...) { x <- sprintf(...); cat(x, "\n", sep = ""); lines <<- c(lines, x) }

emit("| Estimand | Level | Covered by %s only | Covered by %s only | Both | Neither | exact McNemar p |",
     ARMS[1], ARMS[2])
emit("|---|---:|---:|---:|---:|---:|---:|")
ends <- NULL
for (p in params) {
  a <- R[R$param == p & R$arm == ARMS[1], ]; b <- R[R$param == p & R$arm == ARMS[2], ]
  m <- merge(a, b, by = "rep", suffixes = c(".a", ".b"))
  for (lv in c(50, 80, 95)) {
    ca <- m[[sprintf("cov%d.a", lv)]]; cb <- m[[sprintf("cov%d.b", lv)]]
    n10 <- sum(ca == 1 & cb == 0); n01 <- sum(ca == 0 & cb == 1)
    pv <- if (n10 + n01 > 0) stats::binom.test(n10, n10 + n01)$p.value else 1
    emit("| %s | %d%% | %d | %d | %d | %d | %.3g |", p, lv, n10, n01,
         sum(ca == 1 & cb == 1), sum(ca == 0 & cb == 0), pv)
  }
  d <- c(abs(m$q025.b - m$q025.a), abs(m$q975.b - m$q975.a)) / rep(m$post_sd.a, 2)
  ends <- rbind(ends, data.frame(param = p, n = nrow(m), med = stats::median(d),
                                 q90 = stats::quantile(d, 0.9), max = max(d)))
}
emit("")
emit("Interval-endpoint differences (2.5%% and 97.5%%), in posterior SDs of the %s fit:", ARMS[1])
emit("")
emit("| Estimand | pairs | median | 90th percentile | max |")
emit("|---|---:|---:|---:|---:|")
for (i in seq_len(nrow(ends)))
  emit("| %s | %d | %.3f | %.3f | %.3f |", ends$param[i], ends$n[i], ends$med[i], ends$q90[i], ends$max[i])

# SD ratio with a delta-method SE: r = mean(s) / sd(m), over n replicates.
sd_ratio <- function(s, m) {
  n <- length(m); r <- mean(s) / stats::sd(m)
  # var(mean s)/mean(s)^2 + var(sd m)/sd(m)^2, the latter ~ 1/(2(n-1))
  se <- r * sqrt(stats::var(s) / n / mean(s)^2 + 1 / (2 * (n - 1)))
  c(r = r, se = se)
}
emit("")
emit("Per arm (replicates paired above):")
emit("")
emit("| Estimand | Arm | n | cov50 | cov80 | cov95 | SD ratio | SE | bias / MC SE |")
emit("|---|---|---:|---:|---:|---:|---:|---:|---:|")
for (p in params) for (a in ARMS) {
  x <- R[R$param == p & R$arm == a, ]
  sr <- sd_ratio(x$post_sd, x$post_mean)
  bias <- (mean(x$post_mean) - x$truth[1]) / (stats::sd(x$post_mean) / sqrt(nrow(x)))
  emit("| %s | %s | %d | %.3f | %.3f | %.3f | %.3f | %.3f | %.2f |", p, a, nrow(x),
       mean(x$cov50), mean(x$cov80), mean(x$cov95), sr[["r"]], sr[["se"]], bias)
}
emit("")
emit("MC SE of 95%% coverage at n = %d: %.3f", length(both), sqrt(0.95 * 0.05 / length(both)))
if (nzchar(MD)) { writeLines(lines, MD); cat("written:", MD, "\n") }
