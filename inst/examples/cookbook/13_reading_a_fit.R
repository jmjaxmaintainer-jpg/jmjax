# ==============================================================================
# 13  Reading a fit: what is in the object, and where to look when it
#     misbehaves
#
# One Stein-Fojo fit with the optional diagnostics switched on, then a tour
# of the object. Runtime: about 1 min.
# ==============================================================================
library(jmjax)
h <- system.file("examples", "cookbook", "_helpers.R", package = "jmjax")
if (!nzchar(h)) h <- file.path("inst", "examples", "cookbook", "_helpers.R")   # source tree
source(h)
sim <- sim_tumor_os(n = 120, seed = 13)
fit <- jm_bayes(nl_marker(sld ~ sf, params = list(ks = ~ arm, kg = ~ arm)),
                survival::Surv(time, event) ~ arm, sim$data_long, sim$data_surv,
                id_var = "id", time_var = "time", baseline = "weibull",
                functional_forms = "log_value", chains = 4, warmup = 500, samples = 500, seed = 13,
                control = list(re_structure = "diagonal",
                               count_warmup_steps = TRUE,      # gradients in warm-up too
                               return_divergence_info = TRUE,  # per-draw flags and U
                               return_warmup_trace = TRUE))    # per-chain warm-up traces
cv <- fit$convergence

section("Top level")
print(names(fit))
cat(cv$message, "\n")
look_at("estimates / se (posterior means and SDs), diagnostics$rhat and $ess, posterior_samples")

section("Per chain")
print(as.data.frame(lapply(cv$by_chain, unlist)))
look_at("a chain with all draws divergent, ~1 leapfrog step and a tiny step size is stuck")

section("The start")
str(cv$init[c("used", "attempts", "neg_log_density", "dispersed")])
str(cv$init$laplace)
look_at("dispersion_used < 1: a draw at full dispersion was not finite and was redrawn closer")

section("Cost: gradients, time, ESS per gradient")
ng <- cv$n_grad_warmup + cv$n_grad_sampling
eb <- unlist(fit$diagnostics$ess); eb <- eb[grepl("^beta_", names(eb))]
cat(sprintf("gradients: %d warm-up + %d sampling; %.0f per second\n", cv$n_grad_warmup,
            cv$n_grad_sampling, ng / cv$sampling_time_sec))
cat(sprintf("smallest beta ESS %.0f: %.2f per 1000 gradients, %.1f per second\n", min(eb),
            1000 * min(eb) / ng, min(eb) / cv$sampling_time_sec))
cat("divergent transitions: warm-up", cv$n_div_warmup, ", sampling", cv$n_divergences, "\n")

section("Divergences located")
di <- cv$divergence_info
cat("per-draw arrays:", paste(names(di), collapse = ", "), "\n")
cat("U (draws x k x random effects):", paste(dim(di$U), collapse = " x "), "\n")
look_at("U = Q' b_std: the random effects along the absorbable directions, for any arm;")
look_at("plot di$U[, 1, 2] against the ks SD draws and colour by di$diverging")

section("Warm-up trace of chain 1 (every 100th iteration)")
tr <- cv$warmup_trace; it <- seq(1, ncol(as.matrix(tr$potential_energy)), by = 100)
print(data.frame(iter = it, potential = round(as.matrix(tr$potential_energy)[1, it], 1),
                 step_size = signif(as.matrix(tr$step_size)[1, it], 3)))

section("Rotation and nonlinear-marker reports")
str(cv$orthogonalize$rotation)
str(cv$nl_param_corr)
