# dev/compare_m1_060.R - one-seed check of the M1 benchmarks under 0.6.0.
# Compares seed / replicate 1 (arms A, R, C) of a fresh run (BM_NEW, default
# ../jmjax_results/m1_check060) with the 0.5.x results (BM_OLD, default
# ../jmjax_results/m1_paper), parameter by parameter.
# For linear multi-marker fits 0.6.0 changed no sampler setting (the 0.95
# target and the dispersed starts apply to nonlinear markers only; warm-up
# is now run as a separate call, verified to give the same draws; the
# stuck-chain restart acts only if a chain stalls). So the draws should
# agree to rounding, and only the wall time can move.
#   Rscript dev/compare_m1_060.R
old_dir <- Sys.getenv("BM_OLD", "../jmjax_results/m1_paper")
new_dir <- Sys.getenv("BM_NEW", "../jmjax_results/m1_check060")
key <- c("study", "config", "seed", "arm", "attempt", "param")
for (f in c("pbc2.csv", "sim.csv")) {
  o <- read.csv(file.path(old_dir, f)); n <- read.csv(file.path(new_dir, f))
  o <- o[o$seed == 1 & o$arm %in% c("A", "R", "C"), ]
  n <- n[n$seed == 1 & n$arm %in% c("A", "R", "C"), ]
  m <- merge(o, n, by = key, suffixes = c(".old", ".new"))
  cat(sprintf("\n== %s: %d parameter rows matched (old %d, new %d)\n", f, nrow(m), nrow(o), nrow(n)))
  if (!nrow(m)) next
  d <- function(v) abs(m[[paste0(v, ".new")]] - m[[paste0(v, ".old")]])
  rel <- function(v) d(v) / pmax(abs(m[[paste0(v, ".old")]]), 1e-12)
  cat(sprintf("  posterior mean: max |diff| %.3g (in posterior SDs %.3g)\n",
              max(d("est")), max(d("est") / m$sd.old)))
  cat(sprintf("  posterior SD:   max relative diff %.3g\n", max(rel("sd"))))
  cat(sprintf("  ESS bulk:       max relative diff %.3g\n", max(rel("ess_bulk"))))
  cat(sprintf("  R-hat:          max |diff| %.3g\n", max(d("rhat"))))
  s <- unique(m[, c("config", "arm", "sec.old", "sec.new", "n_div.old", "n_div.new",
                    "meets_bar.old", "meets_bar.new")])
  s$time_ratio <- round(s$sec.new / s$sec.old, 2)
  print(s, row.names = FALSE)
}
