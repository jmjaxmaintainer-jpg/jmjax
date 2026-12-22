# jmjax 0.6.1

First CRAN release. The model code is unchanged from 0.6.0; fits give the
same draws.

## Installing the Python backend

* `jmjax_setup()` installs the pinned packages with `pip --no-compile`.
  With Python 3.9 and a current pip (26), installing jax 0.4.30 the default
  way failed: jax ships one GPU-only module in Python 3.10 syntax, and the
  report of its byte-compile error crashed pip when run from R.
* `jmjax_setup()` builds the environment from the newest Python 3.9-3.12
  that reticulate finds (`reticulate::virtualenv_starter()`), since jax
  0.4.30 has no packages for other versions; a new argument `python` picks
  the interpreter. Without a suitable Python it says so and suggests
  `reticulate::install_python()`.
* A failed install no longer leaves a half-built environment behind: it is
  removed, and an environment found without jax or numpyro is completed by
  the next `jmjax_setup()`.
* Fitting without a backend in an interactive session now asks before
  creating the environment (about 150 MB); non-interactive sessions still
  require `NOT_CRAN=true` or `JMJAX_ALLOW_SETUP=true`. Nothing is installed
  or downloaded when the package loads.

## CRAN policies

* Under `R CMD check` (`_R_CHECK_LIMIT_CORES_` set), the backend uses two
  CPU devices by default and stops XLA from spreading a computation over
  every core.
* All backend tests skip on CRAN; examples that need the backend are
  guarded by `jmjax_available()`.
* A fit no longer records the data shapes it has compiled in `options()`.
* `VarCorr()` has a runnable example; internal helpers document their
  return values. Requires reticulate >= 1.29.

# jmjax 0.6.0

## New features

* Dynamic prediction for new subjects (one marker): `predict(fit, newdata)`
  with ids not in the fit treats their rows as each subject's history up to
  `t_from` (default: the last observation). For every posterior draw, the
  subject's random effects are drawn from their conditional distribution
  given that history and survival to `t_from` (a short vectorized
  Metropolis chain per draw, `n_mh` steps), then the marker trajectory or
  conditional survival follows as for a fitted subject. Checked against
  the fit itself: a censored subject entered under a new id reproduces its
  in-sample predictions.

* Single-marker MCMC fits report `fit$convergence$by_chain` (adapted step
  size, mean leapfrog steps, mean tree depth and divergences per chain) and
  `n_grad_sampling`; `control$count_warmup_steps = TRUE` also counts the
  warm-up's gradients and divergences (`n_grad_warmup`, `n_div_warmup`),
  with the same draws. Multi-marker fits already reported these, and now
  give the mean tree depth per chain too.

## Changes in behaviour

* Fits with nonlinear markers target an acceptance rate of 0.95 (was
  NumPyro's 0.8), and with several markers or nonlinear ones a chain whose
  adapted step size ends below a tenth of the others' is restarted from a
  healthy chain's adapted state (`control$rescue_stuck_chains`), with a
  warning; `fit$convergence$rescued_chains` reports where it stalled. A
  stalled chain that, after sampling, turns out to be far from the other
  chains' draws (more than `control$rescue_far_z` = 5 SDs) and yet at least
  as dense as their least dense draw - a possible second mode - is not
  restarted: sampling is repeated with it left in place, so R-hat shows it. Both follow the M2 stress test: the
  rotated fits' divergences, in the upper tail of a small random-effect SD,
  fell from a median of 0.2-1.4% of draws (8 of 10 fits above 0.5% at the
  smallest SDs) to 0-0.04%, and chains stuck after warm-up (up to 5 in 10
  fits in some cells, rotated or not) are restarted. With both, all 30
  rotated fits of the confirmation run met the convergence bar, none above
  0.5% divergent draws (largest 0.26%). The rotation keeps a 2-5x gain in
  effective draws per gradient on the fixed effects over the unrotated
  sampler at the same settings; against the old target, the cost is up to
  30% on the fixed effects and 15-40% on the random-effect SDs.

* A user-supplied prior on the fixed effects (`control$beta_prior_mean`,
  `beta_prior_sd`) is now read on the original scale of the coefficients.
  Before, it applied to the internal ones, so with the default time
  scaling a slope prior of 0.3 meant 0.3 / max(time). It is carried over
  the internal time scaling exactly; covariate standardization is off for
  such fits unless set explicitly (an independent prior cannot be carried
  through it, and the fit then stops with an explanation).

## Bug fixes (found by the cookbook)

* `area()` and `area_avg()` associations failed with a longitudinal
  covariate besides time (`y ~ time + age`): "object 'age' not found".
* A formula given as `functional_forms` for nonlinear markers only was
  silently ignored (they kept `"value"`); it is now refused with a message.
* `nl_marker(inputs = ...)` for ODE markers stopped every fit.

## Documentation

* `inst/examples/cookbook`: 14 runnable recipes, one feature each, with a
  runner (`run_all.R`); `vignette("jmjax-cookbook")` shows them with their
  outputs.

# jmjax 0.5.1

## Paper-grade multi-marker benchmarks

* `dev/bench_m1_pbc2.R` and `dev/bench_m1_sim.R` rerun the 0.5.0
  comparisons to a fixed bar (every reported parameter: rank-normalized
  R-hat < 1.01, bulk and tail ESS > 400, draws doubled until met), with 10
  seeds on `pbc2`, 20 replicates per simulated design for efficiency and 100
  for coverage, medians and IQRs, the JAX compilation time reported
  separately and the hardware recorded. The rotation multiplies the slowest
  fixed effect's ESS/sec by 4-8; on `alpha` and the random-effects
  covariance it is 0.91-1.00x the unrotated fit in the simulations
  (medians) and 0.78-0.98x on `pbc2`. The larger losses the 0.5.0
  development runs suggested (0.63-0.68x) did not replicate. See `vignette("jmjax-validation")`.

## New experimental option

* `control$center_absorbable = TRUE` (several markers) samples the rotated
  absorbable block centred, `W = U L'`, so the dense `(beta, W)` mass-matrix
  block no longer depends on the sampled covariance. Exact (tested against
  the unrotated log density to 1e-10, up to the Jacobian), but no
  consistent gain over the default in the benchmarks; off by default.
* `control$return_b_draws = FALSE` (several markers) drops the per-subject
  random-effect draws from `posterior_samples` for long runs.

## Documentation

* `?jm_fit` (`rotate_absorbable`): the automatic default applies at
  `q >= 2` with correlated random effects, and to fits with several
  markers.

# jmjax 0.5.0

## Any number of random effects for one marker (MCMC)

* `jm_bayes()` now fits any number of random effects per subject, e.g.
  `random_formula = ~ year + I(year^2)` or `~ splines::ns(year, 2)`. The
  random-effects correlation matrix gets an LKJ prior; `summary()` reports
  `sigma_b0`, `sigma_b1`, ... and `rho_i_j` (0-based, `i < j`) for three or
  more. `jm_mle()` still fits at most two (adaptive Gauss-Hermite), and says
  so when asked for more.
* New `VarCorr()` method: the random-effects standard deviations, named
  after the columns of the random-effects design (`(Intercept)`, `year`,
  `I(year^2)`), with their correlation and covariance matrices.
* The rotation (`control$rotate_absorbable`) applies at every `q`; its
  dense mass-matrix block is `p + k q`.
* The empirical-Bayes `lme()` pre-fit falls back to a diagonal
  random-effects covariance when the unstructured one fails, then to
  data-free priors, and reports which it used (`fit$convergence$prefit`).
* `random_effects_method = "wishart_gibbs"` stays at `q = 2` and now gives
  a clear error above that.

## Several longitudinal markers (MCMC)

* `jm_bayes()` fits two or more Gaussian markers: give `long_formula` as a
  named list (`list(bili = log(serBilir) ~ year, alb = albumin ~ year)`),
  `random_formula` as one formula or a list named the same way, and
  `data_long` as a named list of data frames or one data frame with a
  marker column (`marker_var`). Markers may be observed at different
  times.
* Each marker gets its own fixed effects (`beta_<marker>_<j>`), residual SD
  (`sigma_e_<marker>`) and association (`alpha_<marker>`, plus
  `alpha_<marker>_<form>` for `delta`, `area` or `area_avg` forms given
  per marker in `functional_forms`). The hazard is `h0(t) exp(gamma'w + sum_k alpha_k
  m_ik(t))`.
* The random effects of all markers are stacked with a full covariance and
  an LKJ prior on its correlation, which links the markers;
  `control$re_structure = "block"` makes it block-diagonal (independent
  markers).
* The rotation needs no change in method: with block-diagonal `X` and `Z`
  and stacked `beta`, the joint absorbable construction of 0.4.0 applies
  as it is, with ONE basis for the union over markers. (Per-marker bases
  are exact only for a block-diagonal covariance; under a full covariance
  they are not, while the union basis is - see
  `tests/testthat/python/check_multi_marker_construction.py`.)
* A one-marker list gives the same fit as the plain formula.
* Not supported for several markers: `jm_mle()` (it says so) and
  `predict()` (planned).

## Bug fixes

* Spline and polynomial time bases in `long_formula` or `random_formula`
  (`ns()`, `bs()`, `poly()`) kept the knots computed from the
  longitudinal times only at those times. At event times and quadrature
  nodes they were recomputed from those points, so the trajectory in the
  hazard was not the fitted one. The knots are now fixed from the
  longitudinal data everywhere (`predict()` too). Linear-in-time designs,
  including all those in the vignettes and the methods paper, were not
  affected.

## Benchmarks

* `dev/bench_multi_pbc2.R` (against `JMbayes2` on `pbc2` at `q = 4` and
  `q = 6`) and `dev/bench_multi_sim.R` (two and three markers, sparse and
  dense visits), with one ESS estimator for every sampler; see
  `vignette("jmjax-validation")`.

# jmjax 0.4.0

## The absorbable directions are defined jointly across random-effect columns

* The rotation (`control$rotate_absorbable`, on by default) is now built
  on the absorbable subspace defined jointly across random-effect columns,
  as in the revised Section 3 of the methods paper. Up to 0.3.x it was the
  union of per-column subspaces, which misses a fixed-effect shift that has
  to be offset in several random-effect columns at once: with
  `X = [1, t, x(1 + t)]` and `Z = [1, t]`, each column alone gives
  `span{1}`, but `span{1, x}` is absorbable. The new construction
  (`_absorbable_basis_joint()` in `absorbable.py`) takes `ker M` of the
  stacked `(I - P_Z) X` by one SVD, solves each subject's shift from the
  trajectory identity on its observation times, event time, quadrature
  nodes and any `delta`/`area`/`area_avg` rows, verifies every generator
  before use, and builds `Q` from a second SVD. It depends on the
  fixed-effects design only through its column space.
* Subjects whose `Z_i` is rank-deficient on their own observation rows
  (typically baseline-only subjects) now get the shift the survival
  submodel forces. The 0.3.x per-column construction filled them with the
  median of the other subjects' ratios, which is right for uniform
  directions but admitted a non-absorbable direction for a covariate-by-time
  column (`y ~ time * x`) with baseline-only subjects.
* Condition (S) is still checked at every fit (worst relative residual,
  warning above 1e-6). A direction that fails it is now left out of the
  rotation instead of only warned about.
* `fit$convergence$orthogonalize$rotation` gains `construction`,
  `dim_ker_M`, `n_witnesses`, `n_rejected_condition_s`,
  `n_rejected_verify`, and, for comparison with 0.3.x, `k_columnwise` and
  `columnwise_subspace_distance`.
* Every fit is exact either way (any fixed rotation is), so posteriors do
  not change. For designs in which every fixed-effect column is a
  subject-constant covariate times one random-effect basis function - all
  the designs in the vignettes and the methods paper - the two
  constructions give the same subspace. The orthonormal basis chosen
  inside it can differ, so draws from a given seed are not bit-for-bit
  those of 0.3.x, but the explicit block spans the same directions and
  mixing is equivalent. Otherwise the block can hold different directions
  and mixing can differ. To reproduce 0.3.x draws exactly, use 0.3.x.

## Bug fixes

* A user-supplied `control$beta_prior_mean`, `beta_prior_sd`,
  `sigma_e_prior_mean` or `sigma_b_prior_mean` now takes precedence over
  the empirical-Bayes pre-fit, as `?jm_fit` documented. Before, the
  pre-fit silently overwrote them whenever it ran (the default).

## Documentation

* `?jm_fit` states that, with `standardize_covariates = TRUE` (the
  default), the empirical-Bayes `beta` prior is placed on the standardized
  (and, for MCMC, time-rescaled) scale while coefficients are reported on
  the original scale.
* `q`: the docs said "`q >= 2`" where they meant `q = 2`. `jmjax` fits at
  most two random effects per subject; this is now stated under
  `random_formula`.
* The vignettes agree with each other, with the code's defaults and with
  the methods paper: `spline_prior = "independent"` and
  `rw2_implementation = "vectorized"` are the defaults; a 13.9 to 27.9
  ESS/sec improvement is about 2x, not 5x; the comparisons with `JMbayes2`
  use one ESS estimator for both packages (`dev/study_common_ess.R`); the
  Monte Carlo SE of 95% coverage from 100 replicates is 0.022; and the
  validation vignette's list of next steps records what has since been
  done. `vignette("jmjax-reparameterization")`, Section 4, describes the
  joint construction.

## Tests

* `tests/testthat/python/check_joint_construction.py` (numpy only) checks
  the construction against the methods paper's reference implementation:
  the coupled example, a baseline-only subject, a rank-deficient `Z_i`, a
  Condition (S) failure, `q = 3`, column-space invariance and 80 randomized
  designs. `dev/verify_joint_vs_columnwise.R` compares the two
  constructions on fits of the paper's designs.

# jmjax 0.3.1

## Bug fixes

* `jm_mle(baseline = "spline", init_theta = fit$estimates)` with the
  estimates of a Weibull fit failed with a shape error from the backend,
  because a Weibull fit has no spline coefficients. They now start at zero.
  Only this use of `init_theta` is affected; no fit that ran before gives a
  different result.

## Documentation

* `citation("jmjax")`, `CITATION.cff` and the README cite the software
  (DOI) and the preprint describing the random-effects rotation.
* The introduction vignette uses the `pbc2` data throughout, with output
  from a real run, and shows `init_theta = fit_w$estimates` for a warm
  start.
* The maintainer address is now jmjaxmaintainer@gmail.com.

## Packaging

* The methods-paper manuscript has moved out of the repository. The
  development studies behind it stay in `dev/`.

# jmjax 0.3.0

The full development record behind this release - measurements, failed
attempts and the reasoning for each default - is in
`dev/notes/development-log-0.3.0.md` in the source repository.

## Fitting functions

* **Two fitting functions, one per estimation approach:** `jm_mle()`
  (maximum likelihood) and `jm_bayes()` (Bayesian, NUTS), each with
  `baseline = "weibull"` or `"spline"`. Each documents only its own
  options and warns about, then ignores, `control` options that belong to
  the other. They call `jm_fit()`, so results are identical to the
  corresponding `jm_fit()` method:

  | `jm_fit(method = ...)` | New call |
  |---|---|
  | `"weibull-PH-aGH"` | `jm_mle()` or `jm_mle(baseline = "weibull")` |
  | `"spline-PH-aGH"` | `jm_mle(baseline = "spline")` |
  | `"spline-PH-mcmc"` | `jm_bayes()` or `jm_bayes(baseline = "spline")` |
  | `"weibull-PH-mcmc"` | `jm_bayes(baseline = "weibull")` |

  In `jm_bayes()`, `chains`, `warmup`, `samples` and `seed` are arguments;
  they set `control$num_chains`, `num_warmup`, `num_samples` and `seed`,
  which still work. `jm_bayes()` defaults to 2 chains (`jm_fit()` to 1).
* **`jm_fit()` is unchanged** and stays exported as the general interface
  that documents every option.
* **`jm_fit_prefit()` is no longer exported.** It gave a second way of
  specifying the same model, which users found confusing. It still exists
  as `jmjax:::jm_fit_prefit()`, with the same arguments and results.

## New features

* **`predict()`** for `jm_bayes()` fits: a subject's marker trajectory
  (`process = "longitudinal"`) and conditional survival probabilities
  P(T > u | T > t) (`process = "event"`), with posterior intervals. This
  first version covers subjects in the fitted data and the default `value`
  association; on `pbc2` it agrees with `JMbayes2::predict()` to within
  0.016 in survival probability. Dynamic prediction for new subjects is
  planned.
* **Standard model methods:** `coef()`, `vcov()`, `confint()`, `logLik()`
  and `nobs()`, so `AIC()` and `BIC()` also work for maximum-likelihood
  fits. For MCMC fits, `vcov()` and `confint()` come from the posterior
  draws.
* **`summary()` reports posterior credible intervals, R-hat and ESS** for
  MCMC fits (`CrI.lower`, `CrI.upper`, `Rhat`, `ESS`). The existing columns
  are kept, so code that reads `summary(fit)$p.value` still works.
* **`print()` is reorganized** around the association parameter (with its
  hazard ratio), with grouped tables, a compact line for the spline
  baseline hazard, and one-line convergence and sampler summaries.
* **Association structures:** `functional_forms = ~ value(y) + delta(y)`,
  `+ area(y)` or `+ area_avg(y)`, with the same syntax as JMbayes2.
* **Baseline covariates** in both submodels (e.g.
  `Surv(time, event) ~ drug`, `y ~ time + age`); `?jm_fit` lists which
  combinations each method supports. Survival-side covariates were
  previously dropped without a warning.
* **Parallel MCMC chains on CPU** (`jmjax_setup(num_devices = ...)`).
* **`jmjax_available()`** reports whether the Python backend can be used,
  without installing anything.
* Opt-in options: `control$em_warm_start` (EM start for the MLE paths),
  `control$dense_mass_alpha`, `control$wishart_eb_scale`,
  `control$keep_data`.

## Changed defaults

These change results or output. Each can be switched back through
`control`.

* **Double precision.** The backend now runs in float64. It previously ran
  in float32 without saying so, which mainly affected the MLE standard
  errors.
* **The random effects are rotated for NUTS** (`rotate_absorbable = TRUE`)
  wherever the rotation applies: random-intercept-only fits, and
  correlated random intercept and slope. The rotation leaves the model and
  the estimates unchanged and removes a degeneracy between the random
  effects and the subject-constant fixed effects; on `aids` and `pbc2` the
  affected coefficients mixed 19-53 times faster. In a simulation grid,
  unrotated random-intercept fits failed R-hat 1.05 in 17 of 21 runs.
* **Time is rescaled internally for MCMC** (`scale_time = "auto"`), and
  **longitudinal covariates are centred and scaled** (`standardize_covariates
  = TRUE`). Both are reparameterizations: every reported number is on the
  original scale.
* **MCMC chains start from the `lme()` pre-fit** (`mcmc_warm_start = TRUE`),
  as JMbayes2 does.
* **Penalized spline baseline:** `dense_mass_spline = TRUE` and
  `rw2_implementation = "vectorized"` (`"scan"` cannot run with the pinned
  jax/numpyro versions).
* **MLE optimizer:** `opt_method = "BFGS"` (was `"L-BFGS-B"`, which could
  stop early and report convergence) and `parscale = 0.01`, as in `JM`.
  `fit$convergence$converged` is now based on the gradient rather than on
  the optimizer's exit code.
* **Quiet by default.** Routine notes (warm-start seed, covariate
  standardization) appear only with `control$verbose = TRUE`, and the MCMC
  progress bar is off (`progress_bar = TRUE` turns it on; it costs a few
  percent at most). `options(jmjax.quiet = TRUE)` silences all
  informational messages.
* `random_formula = NULL` now means `~ 1` or `~ time` explicitly, rather
  than taking the first columns of the fixed-effects design.

## Bug fixes

* **`fit$vcov` is now the covariance of the reported parameters**, named,
  so that `sqrt(diag(vcov(fit)))` equals the standard errors. It was the
  inverse Hessian on the optimizer's internal scale (`log(sigma)`,
  `atanh(rho)`), so its diagonal disagreed with `fit$se` for every
  variance parameter.
* **Random-slope MCMC fits under the default `scale_time`:** `ranef()`,
  `posterior_samples$b` and the `sigma_b1` posterior draws are now in the
  original time units. They were off by the internal scaling factor, while
  the point estimates were correct.
* **`standardize_covariates` returned wrong coefficients** for formulas with
  an interaction involving a standardized covariate.
* With standardized covariates, the R-hat and ESS reported for `beta` now
  refer to the original-scale coefficients.
* `fit$mcmc_settings` records the run lengths actually used (it was `NULL`
  under the defaults, so `print()` omitted the sampler line).
* `control$n_gh_nodes_per_dim` and `control$n_newton_steps_q2` accept plain
  numbers as well as integers.
* The MCMC timing used for ESS per second no longer understates run time.

## Packaging

* jmjax no longer creates a Python environment during a non-interactive
  package check; `jmjax_setup()` does that once, on request.
* Examples run where the backend is available, and skip cleanly where it
  is not.
* `control$orthogonalize_b0`/`orthogonalize_b`, superseded by the rotation,
  remain available as legacy options.

## Known limitations

* `predict()` does not yet support maximum-likelihood fits, the
  `delta`/`area` associations or new subjects.
* `functional_forms` with `delta()` is rejected for `spline-PH-aGH` with a
  random intercept only, where it is not identifiable.

# jmjax 0.2.0

## New features

* Added `method = "weibull-PH-mcmc"`: full Bayesian NUTS fit with the same
  closed-form Weibull baseline hazard as `weibull-PH-aGH`, useful for
  isolating whether a discrepancy is about spline/quadrature machinery
  specifically.
* `method = "weibull-PH-aGH"` now supports `random_effects =
  "intercept_slope"` via a new 2D adaptive Gauss-Hermite implementation
  (tensor-product quadrature with per-subject 2D Newton mode-finding).
  Cross-validated against `JM::jointModel` to 3-4 decimal places on every
  parameter.
* `spline-PH-mcmc` gained `control$spline_prior = "penalized"`: a P-spline
  (RW2 + Gamma precision hyperprior) alternative to the original
  independent-priors default, with hyperparameters (shape=5, rate=0.5)
  confirmed to match `JMbayes2`'s actual defaults.
* `spline-PH-mcmc` and `weibull-PH-mcmc` gained
  `control$empirical_bayes_prior` (default `TRUE`): centers the priors for
  `beta` and the random-effect standard deviations on an internally-fit
  `nlme::lme()` model's MLEs, matching `JMbayes2`'s confirmed default
  behavior, without requiring the user to pre-fit or pass an `lme` object
  themselves.
* `build_spline_knots()` gained `placement = "equal"`, matching
  `JMbayes2`'s exact knot-spacing scheme (confirmed by reading
  `JMbayes2:::knots`'s source), as an alternative to the original
  `"quantile"` placement (matching `JM`'s scheme).
* `gauss_kronrod_nodes()` now supports arbitrary node counts via a
  Gauss-Legendre fallback (Golub-Welsch algorithm), not just the original
  hardcoded 10-node table.
* New diagnostic-only functions `evaluate_log_density()` and
  `find_map_b_std()` in the Python backend, supporting a rigorous
  profile-log-density check for distinguishing genuine finite-sample
  estimation difficulty from real implementation bugs (see
  `vignette("jmjax-validation")`).

## Bug fixes

* Fixed a no-op mask in the MCMC longitudinal likelihood that scored
  padded (non-existent) observations as real, perfectly-fit data points,
  systematically deflating `sigma_e` by roughly 50% and cascading into
  biased random-effect variance and association-parameter estimates.
* Fixed a silent array-scrambling bug in the R-side construction of the
  spline basis at quadrature nodes (`apply()` + `array()` reshape used
  mismatched flattening order).
* Fixed the spline knot boundary formula to match `JM`'s actual
  `range(Time, st)` (observed times combined with Gauss-Kronrod
  quadrature evaluation points), not `range(Time)` alone.
* Fixed several R-to-Python type coercion issues (R doubles/length-1
  vectors arriving as Python floats or 0-dimensional arrays where JAX
  required a true integer or proper array).
* Reparameterized the P-spline (RW2) prior from a centered to a
  non-centered parameterization, fixing a funnel-geometry sampling
  inefficiency. Improved mean ESS/second by roughly 5x in benchmark
  testing (from 37.2 to 178.8).

## Validation

* Extensively cross-validated against R's `JM` and `JMbayes2` packages;
  see `vignette("jmjax-validation")` for full methodology and results.
* Added a replicated benchmark against `JMbayes2` (20 matched datasets):
  statistically indistinguishable accuracy (paired t-test p=0.079), 13.5x
  sampling efficiency (paired t-test p=1.8e-07, 95% CI on the ESS/sec
  ratio well clear of 1).

# jmjax 0.1.0

* Initial version: `method` in `"weibull-PH-aGH"`, `"spline-PH-aGH"`,
  `"spline-PH-mcmc"` (random intercept only for the two MLE methods;
  `spline-PH-mcmc` additionally supports `random_effects =
  "intercept_slope"`).
* R-side formula parsing and design-matrix construction; JAX/NumPyro
  Python backend via `reticulate`.
* Basic test suite: pure-R unit tests for knot placement and design
  matrices, truth-recovery tests, and cross-validation against `JM`.
