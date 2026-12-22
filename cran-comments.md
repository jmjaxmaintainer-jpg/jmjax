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
  outside it only argument-free calls remain.

## Notes

* "New submission".
* "Possibly misspelled words in DESCRIPTION: Guo": the author's surname, in
  the citation of the method (Guo 2026, <doi:10.5281/zenodo.22961412>).

## Test environments

<!-- fill in from the runs -->
* local: macOS 26.7.3 (aarch64), R 4.6.1, `R CMD check --as-cran` with no
  Python backend: 0 errors, 0 warnings, 3 notes (new submission; pandoc,
  HTML Tidy and V8 not installed locally). Tests: 125 passed, 158 skipped
  (backend), 1.4 s; examples under 0.1 s each; tarball 661 kB. With the
  backend present, every example also runs (`--run-donttest`) and the
  backend tests pass (`NOT_CRAN=true`).
* win-builder: R-devel, R-release
* macOS builder (mac.r-project.org/macbuilder): R-release
* R-hub: linux (R-devel)
* GitHub Actions: R CMD check --as-cran without Python (ubuntu R-devel and
  R-release, macOS, Windows); jmjax_setup() from scratch with Python 3.9,
  3.12 and the default choice on ubuntu, macOS and Windows

## R CMD check results

<!-- fill in -->
0 errors | 0 warnings | N notes

* This is a new release.
