# Code and results for "Rotating Away the Location Degeneracy" (JCGS, revision)

This archive holds the code and every result behind the article "Rotating Away
the Location Degeneracy: An Exact Reparameterization for Hamiltonian Monte Carlo
in Hierarchical and Joint Models" and its supplement.

- **`jmjax/`**: the source of the R package jmjax and its development scripts
  (`dev/`), at commit `@COMMIT@` of https://github.com/jmjaxmaintainer-jpg/jmjax
  (archived @DATE@). **The package code (`R/`, `inst/`, `DESCRIPTION`,
  `NAMESPACE`) is identical to release 0.6.0** (tag `v0.6.0`, DOI
  10.5281/zenodo.25103028); the commit differs from the tag only in `dev/` and
  in the citation files. The archive builder checked this.
- **`results/`**: every output the article reports, written by one driver,
  `dev/jcgs_rerun_060.sh`, plus `results/jcgs_rev/` from the scripts that do not
  use jmjax (Table 2's baselines, the rotation written in Stan, the
  information-gradient study). `results/hardware.txt` records the machine and
  the software versions; `results/logs/` holds one log per step.

## Setup

1. Install R (>= 4.3) and the R packages the scripts use: `reticulate`,
   `survival`, `nlme`, `JMbayes2`, `posterior`; for Table 2's baselines and
   Section S10 also `brms`, `rstanarm`, `rstan` and a C++ toolchain.
2. Install jmjax from this folder: `R CMD INSTALL jmjax`.
3. Create the Python environment with the pinned versions the runs used
   (Python 3.9 or later):
   ```
   python3 -m venv ~/.virtualenvs/r-jmjax
   ~/.virtualenvs/r-jmjax/bin/python -m pip install --upgrade pip
   ~/.virtualenvs/r-jmjax/bin/python -m pip install --no-compile -r jmjax/dev/jcgs_archive/requirements.txt
   ```
   These are the pins of jmjax 0.6.0's `jmjax::jmjax_setup()` (jax 0.4.30,
   jaxlib 0.4.30, numpyro 0.15.0, numpy 1.26.4, scipy 1.13.0 and the ODE
   packages) plus matplotlib 3.9.4 for the figures. `--no-compile` matters:
   jax 0.4.30 ships one GPU-only file in Python 3.10 syntax, and with Python
   3.9 and a recent pip, byte-compiling it at install time can make pip fail.
   (`jmjax_setup()` would create the same environment but compiles; it fails
   that way when run from a script with Python 3.9.)
4. In R, run `jmjax::jmjax_setup()` once: it finds the environment and
   activates it. `jmjax::jmjax_available()` should then return `TRUE`.

**macOS note.** If Stan models fail to link with `unknown architecture
arm64e.x1` (Command Line Tools whose linker is older than the newest macOS SDK
they ship), point the compiler at the matching SDK, e.g. add
`SDKROOT=/Library/Developer/CommandLineTools/SDKs/MacOSX26.5.sdk` to
`~/.Renviron`. This is not needed elsewhere.

## Rerunning everything

From the `jmjax/` folder, with the `r-jmjax` environment's Python on the path:

```
SMOKE=1 bash dev/jcgs_rerun_060.sh     # tiny version of every step, ~45 min
bash dev/jcgs_rerun_060.sh             # the article's runs, ~22 h on the machine below
```

The driver keeps a Mac awake while it runs (`caffeinate`), but not with the
lid closed; a machine that sleeps mid-run only makes the run longer, not the
results different.

Results go to `~/Documents/R/jmjax_results/jcgs_060` (set `OUT=` to change
it). Every step can be restarted: finished fits and finished steps are
skipped. `STEPS=core,q1` runs chosen steps only; the step names are listed in
the driver's header. Every fit uses 4 CPU devices (4 chains in parallel) and
float64. The scripts that do not use jmjax run with
`STEPS=generality` (about 4 hours; needs brms, rstanarm and rstan).

Conventions used throughout: ESS and R-hat are the `posterior` package's
(`ess_bulk`, `ess_tail`, `rhat`); every jmjax fit records its gradient
evaluations, warm-up included (`control$count_warmup_steps`); ratios between
fits are medians over seeds of the paired per-seed ratios. Wall-clock times
depend on the hardware; the article reports ratios between fits run on the
same machine (Apple M5 Pro, macOS 26.7, R 4.6.1; see `results/hardware.txt`).

## Where each result comes from

Paths of scripts are relative to `jmjax/`; outputs are in `results/`. Numbers
without an S are in the article, with an S in the supplement.

| Result | Script | Output |
|---|---|---|
| Figure 1; Section 4.4 numbers | `dev/theory_rotation_toy.py`, `dev/figures/make_figures.py` | `logs/theory.log`; `figures/fig1_ridge.*` |
| Section 2.2, the pbc2 example | `dev/jcgs_sec2_pbc2.R` | `sec2_pbc2_example.txt` |
| Example 1, basis checks | `dev/verify_absorbable_basis.py` | `logs/theory.log` |
| Table 1 (core grid, runs to convergence) | `dev/jcgs_rev_converge.R` | `converge/` (`fits.csv`, `params.csv`, `tables.md`) |
| Figure 2; Figure S2 (per second) | `dev/figures/make_figures.py` from `converge/fits.csv`, `pilot_rotate_stress.csv`, `study_q1_longrun.csv` (mean visits from `pilot_rotate_q1.csv`) | `figures/fig2_gain.*`, `figures/figS_gain_sec.*` |
| Table 2 (Orthodont, toenail) | `dev/generality/export_data.R`, `dev/generality/mixed_models.py`, `dev/generality/ess_posterior.R`, `dev/generality/table2_paper.py` | `table2_paper.md`; per-fit results in `jmjax/dev/generality/results_orthodont_toenail_ext_parallel*.csv` |
| Table 3 (information gradient); Table S6; Section S10 | `dev/generality/sim_lmm.R`, `dev/generality/mixed_models.py`, `dev/jcgs_rev_baselines.R`, `dev/generality/stan_rotation.R`, `dev/generality/info_gradient.R` | `jcgs_rev/info_gradient_conv/`; NumPyro fits in `jmjax/dev/generality/results_lmmconv_parallel.csv` |
| Section S10, Orthodont/toenail against brms, rstanarm and Stan | `dev/jcgs_rev_baselines.R`, `dev/generality/stan_rotation.R`, `dev/generality/table2_paired.R` | `jcgs_rev/baselines_*`, `jcgs_rev/stan_rotation_*` |
| Table 4 (real data, rotated against unrotated) | `dev/study_realdata_rotate.R` | `study_realdata_rotate.csv`; `logs/realdata.log` |
| Table 5 (against JMbayes2, one ESS estimator) | `dev/study_common_ess.R` | `common_ess.csv`, `common_ess_draws/` |
| Section S2 (R² and its split); Figure S1 | `dev/alpha_missing_information.R`; `dev/figures/make_figures.py` | `alpha_missing_information.csv`; `figures/fig3_alpha.*` |
| Section S3 (Gaussian check) | `dev/theory_alpha_toy.py` | `logs/theory.log` |
| Section S4 (q = 1, runs to convergence) | `dev/study_q1_longrun.R` | `study_q1_longrun.csv`; `logs/q1long.log` |
| Section S5, Table S1 (stress grid, standard length) | `dev/pilot_rotate_grid.R` with `ROT_GRID=stress` | `pilot_rotate_stress.csv`; `summary_stress_grid.txt` |
| Table S2 (partial centering and the swept variant) | `dev/jcgs_rev_converge.R` | `converge/tables.md` |
| Table S3 (what each variant assumes) | none (analytical); the swept variant's correction is derived in `dev/notes/sweep-reparameterization.md`, Propositions 6–7 and Corollary 2 | - |
| Section S6, Table S4 (why α can lose) | `dev/jcgs_rev_converge.R` | `converge/tables.md` |
| Section S8, Table S5 (calibration, 200 replicates; paired comparison) | `dev/study_calibration.R`, `dev/calibration_paired.R` | `calibration_results.csv`, `calibration_paired.md` |
| Section S8, α bias at N = 300 and 1200 | `dev/study_alpha_bias.R` | `alpha_bias_results.csv`; `logs/alphabias.log` |
| Section S9 (real data, random intercept only) | `dev/pilot_q1_intercept.R` | `pilot_q1_intercept.csv`; `logs/q1real.log` |
| Standard-length core and q = 1 grids (ablation arms, referred to in the text) | `dev/pilot_rotate_grid.R` (`ROT_GRID` unset and `q1`) | `pilot_rotate_grid.csv`, `pilot_rotate_q1.csv`; `summary_core_grid.txt`, `summary_q1_grid.txt` |

`dev/jcgs_diag.R` holds the diagnostics every script shares (posterior's ESS
and R-hat, gradient counts); `dev/sim_joint.R` the joint-model simulator.

## Checking an unpacked archive

`dev/jcgs_archive/test_clean_env.sh` installs everything into a fresh R
library and a fresh Python virtualenv (neither touches existing ones), runs
the smoke version of the driver, and refits one core-grid fit at full size to
confirm it reproduces the archived result.

## Notes

- The other `dev/` scripts are development diagnostics, not needed for the
  article.
- `results/jcgs_rev/info_gradient/` (short runs of 10 Dec) is superseded by
  `info_gradient_conv/` (runs to convergence), which the article reports.
