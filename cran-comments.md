## Submission

This is a new submission (jmjax 0.6.1).

jmjax fits joint models of longitudinal and time-to-event data. The
numerical work runs in 'Python' ('JAX', 'NumPyro') through 'reticulate'.

## The Python backend and CRAN policies

* Nothing is installed, downloaded or written when the package is loaded.
  The Python environment is created only by an explicit call to
  `jmjax_setup()`, or, in an interactive session, after the user agrees to
  it at a prompt the first time a model is fitted. Non-interactive sessions
  never create it unless `NOT_CRAN=true` or `JMJAX_ALLOW_SETUP=true` is set.
* The environment is a 'reticulate' virtualenv in reticulate's virtualenv
  folder (by default `~/.virtualenvs`), as with other reticulate-based
  packages; jmjax writes no other files.
* Without the backend, every example that needs it is skipped by
  `@examplesIf jmjax_available()` (examples longer than a few seconds are
  also in `\donttest{}`), every backend test is skipped (`skip_on_cran()`
  and a backend check), and the vignettes are precomputed (`eval = FALSE`
  chunks with their results shown). So on CRAN the check exercises the
  R-side code only.
* When `_R_CHECK_LIMIT_CORES_` is set, the backend uses at most two CPU
  devices and limits XLA's threading.
* win-builder's Windows machine turned out to have a Python with 'JAX'
  and 'NumPyro', so `jmjax_available()` is TRUE there and guarded examples
  run. Every example that fits a model is therefore inside `\donttest{}`;
  outside it remain only calls that fit nothing (each well under a second).

## Notes

* "New submission".
* "Possibly misspelled words in DESCRIPTION: Guo": the author's surname, in
  the citation of the method, Guo (2026) <doi:10.5281/zenodo.22961412>.

## Test environments

* local: macOS 26.7.3 (aarch64), R 4.6.1, `R CMD check --as-cran` with no
  Python backend: 0 errors, 0 warnings, 3 notes (new submission; pandoc,
  HTML Tidy and V8 not installed locally). Tests: 125 passed, 158 skipped
  (backend), 1.4 s; examples under 0.1 s each; tarball 661 kB. With the
  backend present, every example also runs, including `--run-donttest`
  (88 s in all), and the full backend test suite passes (`NOT_CRAN=true`:
  943 tests, 0 failures).
* win-builder, R-devel (2026-12-21 r91136 ucrt): 0 errors, 0 warnings,
  1 note (new submission; "Guo" in DESCRIPTION). Its Windows machine has a
  Python with 'JAX', so the guarded examples ran there; all within limits.
* win-builder, R-release (4.6.2, ucrt): 0 errors, 0 warnings, 1 note (the
  same).
* GitHub Actions, `R CMD check --as-cran` with no Python backend
  (`NOT_CRAN` unset, `_R_CHECK_LIMIT_CORES_` set): Ubuntu with R-devel and
  R-release, macOS and Windows with R-release: all pass (PDF manual skipped
  on the runners; it is checked locally and on win-builder).
* GitHub Actions, `jmjax_setup()` from a fresh R library and a fresh
  virtualenv folder, then one maximum-likelihood and one MCMC fit: Ubuntu,
  macOS and Windows with Python 3.10, 3.12 and the default choice, and macOS
  with Python 3.9: all pass. Also locally on macOS with Python 3.9 and
  pip 26.

## R CMD check results

0 errors | 0 warnings | 1 note

* This is a new submission.
