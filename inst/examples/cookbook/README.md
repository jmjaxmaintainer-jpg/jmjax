# jmjax cookbook

Short, self-contained recipes, one feature or option each. Every recipe
simulates its own data with a known truth (or uses `pbc2` from the JM
package), fits in a minute or a few, and ends with what to look at in the
output. Change a line and rerun: that is the point.

Run one:  `Rscript 07_nonlinear_sf.R`, or `source()` it in R.
Run all:  `Rscript run_all.R` (each recipe in a fresh R process, with a
summary; `COOKBOOK_ONLY=03,07` for a subset).
Installed package: `system.file("examples/cookbook", package = "jmjax")`.
Read them with their outputs: `vignette("jmjax-cookbook")` (built by
`dev/make_cookbook_vignette.py` from these scripts and the logs of a run
with `COOKBOOK_LOGDIR` set; rerun both after changing a recipe).

| recipe | shows |
|---|---|
| 01_linear_mle | `jm_mle()`: Weibull and spline baselines, `confint()`, AIC/BIC (pbc2) |
| 02_linear_bayes | `jm_bayes()`: `summary()`, `VarCorr()`, `ranef()`, `predict()` for the marker and survival (pbc2) |
| 03_association_forms | `value`, `delta`, `area`, `area_avg` associations |
| 04_random_effects_priors | random quadratic (q = 3), spline random trajectory, prior overrides |
| 05_several_markers | two markers, one frame or a list, full or block covariance, multi-marker `predict()` |
| 06_rotation_options | the absorbable rotation on, off and centred; ESS/s compared |
| 07_nonlinear_sf | `nl_marker()`: Stein-Fojo with overall survival, against the truth |
| 08_nonlinear_variants | gsf / sf / expdecay; additive, proportional, combined, log error; value, slope, ttg and parameter associations; random effects on a subset |
| 09_sd_by_group | `re_sd_by`: SDs by arm or site, the closure of the rotation basis, centring with group SDs |
| 10_ode_builtin | Claret ODE, `sf_ode` against `sf`, solver settings, `cumhaz = "ode"` |
| 11_user_ode_dosing | your own ODE file with per-subject dosing `inputs` (logistic growth, Emax, PK) |
| 12_linear_plus_nonlinear | a linear and a nonlinear marker in one model |
| 13_reading_a_fit | the fit object: per-chain diagnostics, the start, gradients, divergences, traces |
| 14_refusals | what jmjax refuses, and its messages |

Short chains throughout (2 chains, a few hundred iterations): the recipes
show how to fit and read each model, not inference-grade settings. For
those, use `chains = 4`, `warmup = 1000` or more, and check R-hat and ESS.
Recipes 10-11 need the ODE stack from `jmjax_setup()` (diffrax and friends).
