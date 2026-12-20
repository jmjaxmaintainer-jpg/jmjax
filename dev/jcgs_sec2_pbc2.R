# ==============================================================================
# dev/jcgs_sec2_pbc2.R - Section 2's pbc2 example (JCGS article): how strongly
# the unrotated posterior trades the subject-constant coefficients against the
# matching directions of the random intercepts.
#
# Model (the article's pbc2 design, Section 7): log(serBilir) ~ year + age,
# random = ~ year | id; Surv(years, status != alive) ~ drug; spline baseline.
# age is centred and scaled in the data, and the package's own covariate
# standardization is OFF, so the sampled coefficients are the reported ones.
# Unrotated fit (rotate_absorbable = FALSE), 4 chains x (1000 + 1000), seed 1.
#
# Per draw, the random intercepts b_i0 are projected on the subject-level design
# [1, a_i - mean(a)] (a_i = scaled age): b_i0 = c0 + c1 (a_i - mean(a)) + r_i.
# The likelihood identifies
#   beta_0 + beta_age * mean(a) + c0   (the mean subject intercept)
#   beta_age + c1                      (the age effect on the subject intercept)
# but not beta_0, beta_age, c0 or c1 separately. Printed: corr(beta_0, c0),
# corr(beta_age, c1), and posterior's bulk (and tail) ESS of beta_0, beta_age
# and the two identified sums. A check that b's columns are in ascending-id
# order: the posterior means of b_i0 against lme()'s random intercepts.
#
#   Rscript dev/jcgs_sec2_pbc2.R          # ~1 min; SEC2_SEED, SEC2_OUT to change
# ==============================================================================
suppressPackageStartupMessages({ library(jmjax); library(nlme); library(survival) })
.self <- sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE))
source(file.path(if (length(.self)) dirname(.self[1]) else "dev", "jcgs_diag.R"))
SEED <- as.integer(Sys.getenv("SEC2_SEED", "1"))
OUTF <- Sys.getenv("SEC2_OUT", "")

utils::data("pbc2", package = "JMbayes2", envir = environment())
utils::data("pbc2.id", package = "JMbayes2", envir = environment())
dl <- pbc2[, c("id", "year", "serBilir", "age")]
dl$id <- as.integer(as.character(dl$id)); dl$y <- log(dl$serBilir)
dl$age_s <- (dl$age - mean(dl$age)) / stats::sd(dl$age)
dl <- dl[order(dl$id, dl$year), ]
s  <- pbc2.id
ds <- data.frame(id = as.integer(as.character(s$id)), stime = s$years,
                 event = as.integer(s$status != "alive"), drug = s$drug)

lme_fit <- lme(y ~ year + age_s, random = ~ year | id, data = dl,
               control = lmeControl(opt = "optim", msMaxIter = 200, niterEM = 100))
cox_fit <- coxph(Surv(stime, event) ~ drug, data = ds)
CHAINS <- 4L
f <- jmjax:::jm_fit_prefit(lme_fit, cox_fit, data_surv = ds, time_var = "year",
  method = "spline-PH-mcmc",
  control = list(n_interior_knots = 5, spline_prior = "penalized",
                 rw2_implementation = "vectorized", dense_mass_spline = TRUE,
                 rotate_absorbable = FALSE, standardize_covariates = FALSE,
                 num_warmup = 1000L, num_samples = 1000L, num_chains = CHAINS,
                 seed = SEED, progress_bar = FALSE, count_warmup_steps = TRUE))
if (isTRUE(f$convergence$orthogonalize$rotation$applied))
  stop("the fit is rotated; rotate_absorbable = FALSE was ignored", call. = FALSE)

ps <- f$posterior_samples
B  <- jcgs_as_draws(ps[["beta"]])              # draws x 3: intercept, year, age_s
stopifnot(ncol(B) == 3L)
# random intercepts, draws x N (b is draws of N x q)
bb <- ps[["b"]]
B0 <- if (is.list(bb)) {
  t(vapply(bb, function(d) {
    a <- if (is.list(d)) do.call(rbind, lapply(d, as.numeric)) else as.matrix(d)
    as.numeric(a[, 1])
  }, numeric(length(unique(dl$id)))))
} else { a <- as.array(bb); if (length(dim(a)) == 3L) a[, , 1] else a }
ids <- sort(unique(dl$id))
a_i <- dl$age_s[match(ids, dl$id)]
re  <- nlme::ranef(lme_fit)[as.character(ids), 1]
order_check <- stats::cor(colMeans(B0), re)

m  <- mean(a_i)
S  <- cbind(1, a_i - m)
CO <- B0 %*% t(solve(crossprod(S), t(S)))      # draws x 2: c0, c1
c0 <- CO[, 1]; c1 <- CO[, 2]
id0 <- B[, 1] + B[, 3] * m + c0
id2 <- B[, 3] + c1
X <- cbind(beta_0 = B[, 1], beta_age = B[, 3], identified_0 = id0, identified_age = id2)
d <- jcgs_site_diag(X, CHAINS)

L <- c(sprintf("pbc2, unrotated, %d chains x 1000 draws (seed %d); jmjax %s; ESS = posterior::ess_bulk (tail)",
               CHAINS, SEED, as.character(utils::packageVersion("jmjax"))),
       sprintf("subject order check: cor(posterior mean b_i0, lme ranef) = %.3f (should be near 1)", order_check),
       sprintf("max R-hat over population parameters: %.3f", jcgs_fit_diag(f, CHAINS)$max_rhat_all),
       sprintf("corr(beta_0, mean random intercept c0)              %.3f", stats::cor(B[, 1], c0)),
       sprintf("corr(beta_age, age slope of the random intercepts)  %.3f", stats::cor(B[, 3], c1)),
       sprintf("ESS beta_0              %6.0f (%.0f)", d$ess[1], d$ess_tail[1]),
       sprintf("ESS beta_age            %6.0f (%.0f)", d$ess[2], d$ess_tail[2]),
       sprintf("ESS identified sum, 0   %6.0f (%.0f)", d$ess[3], d$ess_tail[3]),
       sprintf("ESS identified sum, age %6.0f (%.0f)", d$ess[4], d$ess_tail[4]),
       sprintf("draws %d", nrow(X)))
cat(L, sep = "\n")
if (nzchar(OUTF)) writeLines(L, OUTF)
