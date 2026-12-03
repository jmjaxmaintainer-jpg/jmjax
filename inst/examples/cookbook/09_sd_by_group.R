# ==============================================================================
# 09  Random-effect SDs that differ between groups (re_sd_by)
#
# jmpost's parameterization: the random-effect SDs of ks and kg differ by
# arm. The rotation stays exact; for the absorbable directions to stay in
# the rotated block its basis is extended to the smallest subspace closed
# under the group indicators. With parameters on ~ arm and SDs by arm that
# adds nothing (k = 2); SDs by a 3-level site not in the design take k to 6.
# Runtime: 2-3 min.
# ==============================================================================
library(jmjax)
h <- system.file("examples", "cookbook", "_helpers.R", package = "jmjax")
if (!nzchar(h)) h <- file.path("inst", "examples", "cookbook", "_helpers.R")   # source tree
source(h)
sim <- sim_tumor_os(n = 150, seed = 9, omega_ks_arm1 = 0.15)
m <- nl_marker(sld ~ sf, params = list(ks = ~ arm, kg = ~ arm))
fit_g <- function(...) jm_bayes(m, survival::Surv(time, event) ~ arm, sim$data_long, sim$data_surv,
  id_var = "id", time_var = "time", baseline = "weibull", functional_forms = "log_value",
  chains = 2, warmup = 400, samples = 400, seed = 9,
  control = list(re_structure = "diagonal", ...))

section("SDs of ks and kg by arm")
f1 <- fit_g(re_sd_by = list(var = "arm", effects = c("sld:ks", "sld:kg")))
e <- unlist(coef(f1)); print(round(e[grep("^sigma_b", names(e))], 3))
look_at("sigma_b1 = ks SD in arm 0 (truth 0.4), sigma_b1_1 = ks SD in arm 1 (truth 0.15)")
str(f1$convergence$orthogonalize$rotation[c("k_before_group_extension", "k", "n_groups")])

section("SDs of every random effect by a 3-level site (not in the design)")
f2 <- fit_g(re_sd_by = "site")
str(f2$convergence$orthogonalize$rotation[c("k_before_group_extension", "k", "n_groups")])
look_at("k goes from 2 to 6: span{1, arm} times the three site indicators")

section("Centred rotated block with group SDs")
f3 <- fit_g(re_sd_by = list(var = "arm", effects = c("sld:ks", "sld:kg")), center_absorbable = TRUE)
str(f3$convergence$orthogonalize$rotation[c("center_absorbable", "k", "column_groups")])
look_at("each rotated column lives in one arm and is centred with that arm's SDs")
