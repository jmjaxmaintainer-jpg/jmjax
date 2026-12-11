# ==============================================================================
# dev/generality/table2_paired.R - Table 2 (Orthodont, toenail) as paired
# ratios, the paper's one convention: for each pair of fits on the same data
# and seed, the ratio of ESS per gradient (posterior::ess_bulk over leapfrog
# steps of warm-up and sampling); median [range] over the 5 seeds. On a real
# dataset the pairing is by seed index (the fits are independent), so the
# median of paired ratios is simply a robust ratio of the two arms.
#
# Inputs: dev/generality/results_orthodont_toenail_ext_parallel_posterior.csv
# (mixed_models.py + ess_posterior.R), and in JR_OUTDIR (default
# ~/Documents/R/jmjax_results/jcgs_rev) stan_rotation_fits.csv and
# baselines_fits.csv. Output: table2_paired.md there.
#   Rscript dev/generality/table2_paired.R
# ==============================================================================
OUT <- Sys.getenv("JR_OUTDIR", path.expand("~/Documents/R/jmjax_results/jcgs_rev"))
NP <- Sys.getenv("GEN_RESULTS", "dev/generality/results_orthodont_toenail_ext_parallel_posterior.csv")
SC <- c(orthodont = "male", toenail = "trt")

P <- utils::read.csv(NP, stringsAsFactors = FALSE)
P <- P[P$dataset %in% names(SC), ]
fits <- do.call(rbind, lapply(split(P, paste(P$dataset, P$arm, P$seed)), function(Y) data.frame(
  dataset = Y$dataset[1], fit = paste("NumPyro", Y$arm[1]), seed = Y$seed[1],
  int = Y$ess_bulk[Y$param == "intercept"] / Y$grads_total[1],
  sc = Y$ess_bulk[Y$param == SC[[Y$dataset[1]]]] / Y$grads_total[1],
  mn = min(Y$ess_bulk) / Y$grads_total[1], stringsAsFactors = FALSE)))
add <- function(f, lab, col) {
  if (!file.exists(f)) return(NULL)
  X <- utils::read.csv(f, stringsAsFactors = FALSE); X <- X[X$dataset %in% names(SC), ]
  data.frame(dataset = X$dataset, fit = paste0(lab, X[[col]]), seed = X$seed,
             int = X$ess_intercept / X$grads_total, sc = X$ess_subject_constant / X$grads_total,
             mn = X$min_ess_bulk / X$grads_total, stringsAsFactors = FALSE)
}
fits <- rbind(fits, add(file.path(OUT, "stan_rotation_fits.csv"), "Stan ", "arm"),
              add(file.path(OUT, "baselines_fits.csv"), "", "tool"))

fmt <- function(x) sprintf("%.2f [%.2f, %.2f]", stats::median(x), min(x), max(x))
L <- c("# Table 2 as paired ratios of ESS per gradient", "",
       "Median [range] over 5 seeds of the per-seed ratio; ESS = posterior::ess_bulk; gradients =",
       "leapfrog steps of warm-up and sampling. Subject-constant coefficient: male (Orthodont), trt",
       "(toenail). Slowest: the population parameter with the smallest ESS in each fit.", "",
       "| dataset | ratio | intercept | subject-constant | slowest |", "|---|---|---:|---:|---:|")
PAIRS <- list(c("NumPyro R", "NumPyro U"), c("NumPyro R_diag", "NumPyro U"),
              c("NumPyro U_dense", "NumPyro U"), c("NumPyro C", "NumPyro U"),
              c("Stan SR", "Stan SU"), c("Stan SR_dense", "Stan SU_dense"),
              c("NumPyro R", "brms"), c("Stan SR", "brms"), c("brms", "Stan SU"),
              c("rstanarm", "Stan SU"))
for (ds in names(SC)) for (p in PAIRS) {
  a <- fits[fits$dataset == ds & fits$fit == p[1], ]; b <- fits[fits$dataset == ds & fits$fit == p[2], ]
  m <- merge(a, b, by = "seed"); if (!nrow(m)) next
  L <- c(L, sprintf("| %s | %s / %s | %s | %s | %s |", ds, p[1], p[2], fmt(m$int.x / m$int.y),
                    fmt(m$sc.x / m$sc.y), fmt(m$mn.x / m$mn.y)))
}
writeLines(L, file.path(OUT, "table2_paired.md")); cat(L, sep = "\n")
