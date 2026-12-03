# ==============================================================================
# run_all.R - run every cookbook recipe in a fresh R process and report.
#
#   Rscript inst/examples/cookbook/run_all.R            (from the source tree)
#   Rscript -e 'source(system.file("examples/cookbook/run_all.R", package = "jmjax"))'
#
# Options (environment variables): COOKBOOK_ONLY=03,07 runs a subset;
# COOKBOOK_LOGDIR (default: a temporary directory) keeps each recipe's output.
# A recipe that stops with "SKIP:" (a suggested package is missing) counts
# as skipped, not failed.
# ==============================================================================
here <- system.file("examples", "cookbook", package = "jmjax")
if (!nzchar(here) || nzchar(Sys.getenv("COOKBOOK_FROM_SOURCE")))
  here <- file.path("inst", "examples", "cookbook")
files <- sort(list.files(here, pattern = "^[0-9]{2}_.*\\.R$", full.names = TRUE))
only <- Sys.getenv("COOKBOOK_ONLY", "")
if (nzchar(only)) files <- files[substr(basename(files), 1, 2) %in% strsplit(only, ",")[[1]]]
logdir <- Sys.getenv("COOKBOOK_LOGDIR", file.path(tempdir(), "jmjax-cookbook"))
dir.create(logdir, showWarnings = FALSE, recursive = TRUE)
rscript <- file.path(R.home("bin"), "Rscript")
res <- data.frame(recipe = basename(files), status = NA_character_, seconds = NA_real_)
for (k in seq_along(files)) {
  log <- file.path(logdir, sub("\\.R$", ".log", basename(files[k])))
  cat(sprintf("%-32s ", basename(files[k])))
  t0 <- proc.time()[["elapsed"]]
  st <- suppressWarnings(system2(rscript, shQuote(files[k]), stdout = log, stderr = log))
  res$seconds[k] <- proc.time()[["elapsed"]] - t0
  out <- readLines(log, warn = FALSE)
  res$status[k] <- if (any(grepl("SKIP:", out, fixed = TRUE))) "skipped" else
    if (identical(as.integer(st), 0L)) "ok" else "FAILED"
  cat(sprintf("%-8s %6.0f s\n", res$status[k], res$seconds[k]))
  if (res$status[k] == "FAILED") cat(paste0("    ", tail(out, 8)), sep = "\n")
}
cat(sprintf("\n%d ok, %d skipped, %d failed; logs in %s\n", sum(res$status == "ok"),
            sum(res$status == "skipped"), sum(res$status == "FAILED"), logdir))
invisible(res)
