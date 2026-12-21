#!/usr/bin/env bash
# ==============================================================================
# dev/jcgs_archive/test_clean_env.sh - test an unpacked JCGS code archive from
# a clean environment, without touching the user's R library or virtualenvs.
#
#   bash test_clean_env.sh /path/to/jmjax-jcgs-code.zip [WORKDIR]
#
# 1. unzips the archive into WORKDIR (default: a new temporary folder);
# 2. a fresh R library (R_LIBS_USER) and a fresh virtualenv root (WORKON_HOME);
# 3. installs the R dependencies from CRAN and jmjax from the archive;
# 4. jmjax::jmjax_setup() (creates r-jmjax in the fresh root), plus matplotlib;
# 5. the smoke version of the driver (every step, tiny sizes);
# 6. one full-size core-grid fit (base design, rho 0, n 300, seed 1, rotated),
#    compared with the archived row of results/pilot_rotate_grid.csv.
# Needs internet (CRAN, PyPI). About an hour, most of it the smoke run.
# brms/rstanarm are not installed: the steps that need them are not smoke-run.
# ==============================================================================
set -euo pipefail
# keep the Mac awake for the whole run, including between steps (caffeinate
# cannot stop sleep when the lid is closed: keep it open)
if command -v caffeinate >/dev/null 2>&1 && [ -z "${JCGS_AWAKE:-}" ]; then
  JCGS_AWAKE=1 exec caffeinate -i bash "$0" "$@"
fi
ZIP="$(cd "$(dirname "$1")" && pwd)/$(basename "$1")"
W="${2:-$(mktemp -d -t jcgs_archive_test)}"
mkdir -p "$W"; cd "$W"
unzip -q -o "$ZIP"
A="$W/jmjax-jcgs-code"
export R_LIBS_USER="$W/Rlib"; mkdir -p "$R_LIBS_USER"
export WORKON_HOME="$W/venvs"; export RETICULATE_VIRTUALENV_ROOT="$W/venvs"; mkdir -p "$WORKON_HOME"
unset RETICULATE_PYTHON || true
echo "== workdir $W"
Rscript -e 'install.packages(c("reticulate","survival","nlme","JMbayes2","posterior"),
  lib = Sys.getenv("R_LIBS_USER"), repos = "https://cloud.r-project.org")'
R CMD INSTALL -l "$R_LIBS_USER" "$A/jmjax"
# The Python environment, created as the README's setup step 3 says: the
# pinned versions installed with --no-compile (jax 0.4.30 ships one GPU-only
# file in Python 3.10 syntax; with Python 3.9 and a recent pip, byte-compiling
# it at install time can crash pip). jmjax_setup() then finds the environment
# and only activates it.
PYBASE="${PYBASE:-$(command -v python3)}"
"$PYBASE" -m venv "$WORKON_HOME/r-jmjax"
PY="$WORKON_HOME/r-jmjax/bin/python"
"$PY" -m pip install -q --upgrade pip
"$PY" -m pip install -q --no-compile -r "$A/jmjax/dev/jcgs_archive/requirements.txt"
Rscript -e 'jmjax::jmjax_setup(); stopifnot(jmjax::jmjax_available()); cat("backend OK\n")'
export PATH="$WORKON_HOME/r-jmjax/bin:$PATH"
export RETICULATE_PYTHON="$PY"

cd "$A/jmjax"
OUT="$W/out" SMOKE=1 STEPS=theory,core,q1,stress,q1long,converge,calib,alphabias,realdata,q1real,alphainfo,sec2,figures \
  bash dev/jcgs_rerun_060.sh | tee "$W/smoke.log"

echo "== one full-size fit, compared with the archive"
JMJAX_NUM_DEVICES=4 ROT_GRID=core ROT_CELLS=1 ROT_SEEDS=1 ROT_ARMS=A_rotdense \
  ROT_OUT="$W/one_fit.csv" Rscript dev/pilot_rotate_grid.R > "$W/one_fit.log" 2>&1 || true
"$PY" - "$W/one_fit.csv" "$A/results/pilot_rotate_grid.csv" <<'PYEOF'
import csv, sys
new = [r for r in csv.DictReader(open(sys.argv[1]))]
old = {(r["cell"], r["seed"], r["arm"], r["quantity"]): r for r in csv.DictReader(open(sys.argv[2]))}
worst = 0.0
for r in new:
    o = old[(r["cell"], r["seed"], r["arm"], r["quantity"])]
    for k in ("est", "sd", "ess", "grads"):
        a, b = float(r[k]), float(o[k])
        worst = max(worst, abs(a - b) / max(abs(b), 1e-12))
        print(f"  {r['quantity']:9s} {k:5s} new {a:.10g}  archived {b:.10g}")
print(f"largest relative difference {worst:.2e}: " +
      ("IDENTICAL (to 1e-9)" if worst < 1e-9 else "DIFFERENT - check hardware.txt (same machine and versions?)"))
PYEOF
echo "== done; smoke summary in $W/smoke.log"
