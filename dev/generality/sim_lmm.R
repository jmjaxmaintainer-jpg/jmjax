# ==============================================================================
# dev/generality/sim_lmm.R - simulated linear mixed models along a gradient of
# per-subject information (JCGS revision, "practical baselines": when does the
# rotation help against brms at its defaults?).
#
#   y_ij = 2 + 0.5 t_ij + 0.3 trt_i - 0.2 t_ij trt_i + b0_i + b1_i t_ij + e_ij
#   (b0, b1) ~ N(0, D), sd 0.8 and 0.3, correlation 0.3; e ~ N(0, 0.3^2)
#   trt_i ~ Bernoulli(0.5) (subject-constant); t equally spaced on [0, 4]
#   N = 100 subjects; visits per subject n in {4, 9, 17, 35}
# Per-subject information n sigma_b0^2 / sigma_e^2 = 7.1 n: 28 to 249. Fitted
# model: y ~ time * trt + (1 + time | id), as Orthodont's.
#
# Writes dev/generality/lmm_v<n>_r<r>.csv (id, y, time, trt), r = 1..5
# replicate datasets per design (data seed 5000 + 100 n + r).
#   Rscript dev/generality/sim_lmm.R
# ==============================================================================
here <- local({ a <- grep("^--file=", commandArgs(FALSE), value = TRUE)
  if (length(a)) dirname(normalizePath(sub("^--file=", "", a[1]))) else "dev/generality" })
VISITS <- as.integer(strsplit(Sys.getenv("LMM_VISITS", "4,9,17,35"), ",")[[1]])
REPS <- as.integer(Sys.getenv("LMM_REPS", "5"))
N <- 100L
for (n in VISITS) for (r in seq_len(REPS)) {
  set.seed(5000L + 100L * n + r)
  trt <- stats::rbinom(N, 1, 0.5)
  L <- matrix(c(0.8, 0, 0.3 * 0.3, 0.3 * sqrt(1 - 0.3^2)), 2, 2, byrow = TRUE)
  b <- matrix(stats::rnorm(2 * N), N, 2) %*% t(L)
  t <- seq(0, 4, length.out = n)
  d <- expand.grid(time = t, id = seq_len(N))[, c("id", "time")]
  d$trt <- trt[d$id]
  d$y <- 2 + 0.5 * d$time + 0.3 * d$trt - 0.2 * d$time * d$trt +
    b[d$id, 1] + b[d$id, 2] * d$time + stats::rnorm(nrow(d), 0, 0.3)
  f <- file.path(here, sprintf("lmm_v%d_r%d.csv", n, r))
  utils::write.csv(d[, c("id", "y", "time", "trt")], f, row.names = FALSE)
}
cat(sprintf("wrote %d datasets: visits %s x %d replicates, N = %d\n",
            length(VISITS) * REPS, paste(VISITS, collapse = "/"), REPS, N))
