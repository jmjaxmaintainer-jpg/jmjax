#!/usr/bin/env bash
# ==============================================================================
# dev/jcgs_rerun_060.sh - every result of the JCGS article and supplement,
# rerun under jmjax 0.6.0 (revision, option A), into ONE results folder.
#
# Every ESS and R-hat comes from the 'posterior' package (dev/jcgs_diag.R),
# and every jmjax fit records its gradients, warm-up included. Each step is
# resumable: rerunning the script skips finished fits, and a step whose
# stamp file exists is skipped entirely (delete <OUT>/.done_<step> to redo).
#
#   bash dev/jcgs_rerun_060.sh                 # everything (two nights)
#   STEPS=core,q1,stress bash dev/jcgs_rerun_060.sh     # chosen steps only
#   SMOKE=1 bash dev/jcgs_rerun_060.sh         # tiny version of every step,
#                                              # into <OUT>_smoke (~45 min)
#
# Run from the jmjax folder, with the r-jmjax environment active, on the
# tagged commit (v0.6.0). OUT defaults to ~/Documents/R/jmjax_results/jcgs_060.
#
# STEPS (default all, in this order; rough full-size times on the M5 Pro):
#   theory     Figure 1 and Section 4.4 numbers, S1 Gaussian check, Example 1
#              basis checks (no MCMC; printed, logged)                  ~1 min
#   core       Table 1 ablation arms at standard length (pilot_rotate_grid.R,
#              10 core cells x 3 seeds; D arms seed 1)                 ~1.5 h
#   q1         Section 6.3 q = 1 grid at standard length                ~10 min
#   stress     Section 6.4 / Table S1 stress grid                       ~25 min
#   q1long     Section 6.3 / S2 q = 1 runs to convergence               ~1 h
#   converge   Items 1-3 of the revision: core grid to convergence (Table 1,
#              A and R, 10 seeds), alpha diagnostics, swept vs centred
#              (jcgs_rev_converge.R)                                    ~12 h
#   calib      Section 6.5 / Table S2: 200 replicates, arms A and A_rotdense,
#              then the paired comparison (calibration_paired.R)       ~3 h
#   alphabias  S4: alpha bias, ref/fixed/weibull x 20 and n1200 x 50  ~2.5 h
#   realdata   Table 3 (A, R, JMbayes2) and Table 4 (one ESS estimator) ~20 min
#   q1real     Section S5 q = 1 on aids and pbc2                        ~5 min
#   alphainfo  Supplement S2 / Figure S1 R^2 and measured alpha ESS     ~10 min
#   sec2       Section 2's pbc2 example (correlations and ESS)          ~1 min
#   summaries  standard-length grid summaries with every arm, as medians
#              of paired per-seed ratios (no fitting)                   ~1 min
#   figures    Figures 1, 2 (per gradient), S1 and the per-second twin. Figure
#              2: core points from the runs to convergence, q = 1 points from
#              the q = 1 runs where both arms converged, stress points from the
#              standard-length stress grid                              ~1 min
# Table 2, the practical baselines and the information gradient do not use
# jmjax; they were run this week from the same scripts (dev/generality/,
# dev/jcgs_rev_baselines.R) and are not repeated here unless STEPS names
# 'generality' (~4 h; needs brms, rstanarm, rstan and a working toolchain).
# ==============================================================================
set -uo pipefail
# keep the Mac awake for the whole run, including between steps (caffeinate
# cannot stop sleep when the lid is closed: keep it open)
if command -v caffeinate >/dev/null 2>&1 && [ -z "${JCGS_AWAKE:-}" ]; then
  JCGS_AWAKE=1 exec caffeinate -i bash "$0" "$@"
fi
cd "$(dirname "$0")/.."            # the jmjax folder

OUT="${OUT:-$HOME/Documents/R/jmjax_results/jcgs_060}"
SMOKE="${SMOKE:-0}"
[ "$SMOKE" = "1" ] && OUT="${OUT}_smoke"
mkdir -p "$OUT/logs"
ALL="theory,core,q1,stress,q1long,converge,calib,alphabias,realdata,q1real,alphainfo,sec2,summaries,figures"
STEPS="${STEPS:-$ALL}"
# 4 CPU devices for every fit, as in the paper (4 chains on 4 cores), whatever the shell has
export JMJAX_NUM_DEVICES="${JCGS_DEVICES:-4}"
CAF=""; command -v caffeinate >/dev/null && CAF="caffeinate -i"

# ---- provenance ---------------------------------------------------------------
# The package must be exactly the v0.6.0 release; dev/ (these scripts) may be
# newer. Checked: the package sources against the tag, and the installed version.
if git rev-parse --git-dir >/dev/null 2>&1; then
  COMMIT=$(git rev-parse --short HEAD)
  PKGDIFF=$(git diff --name-only v0.6.0 -- R inst src DESCRIPTION NAMESPACE 2>/dev/null | wc -l | tr -d ' ')
  DEVDIFF=$(git status --porcelain --untracked-files=no -- dev | wc -l | tr -d ' ')
else
  # unpacked from the JCGS code archive: no git; make_archive.sh checked the
  # package code against v0.6.0 when it built the archive, and recorded the commit
  COMMIT="$(cat ARCHIVE_COMMIT 2>/dev/null || echo unknown) (code archive)"
  PKGDIFF=0; DEVDIFF=0
fi
INSTALLED=$(Rscript -e 'cat(as.character(packageVersion("jmjax")))' 2>/dev/null)
{
  echo "== $(date '+%Y-%m-%d %H:%M') jcgs_rerun_060.sh  STEPS=$STEPS  SMOKE=$SMOKE"
  echo "commit $COMMIT | package files differing from v0.6.0: $PKGDIFF | installed jmjax $INSTALLED | uncommitted dev files: $DEVDIFF"
  echo "machine: $(sysctl -n machdep.cpu.brand_string 2>/dev/null)  cores $(sysctl -n hw.physicalcpu 2>/dev/null) physical / $(sysctl -n hw.logicalcpu 2>/dev/null) logical  macOS $(sw_vers -productVersion 2>/dev/null)"
  echo "JMJAX_NUM_DEVICES=$JMJAX_NUM_DEVICES"
  Rscript -e 'v <- function(p) tryCatch(as.character(packageVersion(p)), error = function(e) "-");
    cat(sprintf("R %s | jmjax %s | posterior %s | JMbayes2 %s | nlme %s | survival %s\n",
      paste(R.version$major, R.version$minor, sep = "."), v("jmjax"), v("posterior"),
      v("JMbayes2"), v("nlme"), v("survival")))
    invisible(jmjax:::.get_backend()); jx <- reticulate::import("jax"); np <- reticulate::import("numpyro")
    cat(sprintf("jax %s | numpyro %s | float64 %s | devices %d | python %s\n", jx$`__version__`,
      np$`__version__`, jx$config$jax_enable_x64, length(jx$devices()),
      reticulate::py_config()$version))' 2>&1
} | tee -a "$OUT/hardware.txt"
if [ "$PKGDIFF" != "0" ] || [ "$INSTALLED" != "0.6.0" ]; then
  echo "STOP: the package is not the v0.6.0 release ($PKGDIFF package files differ from"
  echo "      the tag; installed version '$INSTALLED'). Check out the package at v0.6.0 and"
  echo "      run R CMD INSTALL . first, or set ALLOW_NON_RELEASE=1 for a test run."
  [ "${ALLOW_NON_RELEASE:-0}" = "1" ] || exit 1
fi

want() { case ",$STEPS," in *",$1,"*) return 0;; *) return 1;; esac; }
run_step() {   # run_step <name> <command...>; skips when stamped, stamps on success
  local name="$1"; shift
  want "$name" || return 0
  if [ -f "$OUT/.done_$name" ]; then echo "-- $name: done earlier (delete $OUT/.done_$name to redo)"; return 0; fi
  echo "== $(date '+%H:%M') $name"
  local t0=$SECONDS
  ( set -e; "$@" ) >>"$OUT/logs/$name.log" 2>&1   # not inside 'if': set -e must stay active
  local rc=$?
  if [ $rc -eq 0 ]; then
    touch "$OUT/.done_$name"
    echo "   ok ($(( (SECONDS - t0) / 60 )) min)  log: $OUT/logs/$name.log"
  else
    echo "   FAILED - see $OUT/logs/$name.log (last lines below); later steps continue"
    tail -15 "$OUT/logs/$name.log" | sed 's/^/   | /'
  fi
}

# ---- sizes: full, or tiny for SMOKE=1 -----------------------------------------
if [ "$SMOKE" = "1" ]; then
  ROT="ROT_WARMUP=60 ROT_SAMPLES=60 ROT_CELLS=2"; ROT_SEEDS_MAIN=1
  LONG="LONG_WARMUP=60 LONG_BASE_SAMPLES=60 LONG_CELLS=base_n300"; LONG_SEEDS=1; LONG_M1=1,2; LONG_M2=4
  CONV="BM_WARMUP=100 BM_SAMPLES=100 BM_MAX_DOUBLINGS=0 JR_SEEDS=1"
  CONV_D="JR_DESIGNS=base_se0.3_rho0.30_n300,base_se0.3_rho0.95_n100,vdense_se0.3_rho0.30_n50"
  CAL="CAL_WARMUP=60 CAL_SAMPLES=60 CAL_REPS=3"
  CAB="CAB_WARMUP=60 CAB_SAMPLES=60"; CAB_R1=2; CAB_R2=2
  REAL="REAL_WARMUP=60 REAL_SAMPLES=60 REAL_SEEDS=1 REAL_JB_ITER=600 REAL_JB_BURN=200"
  CESS="CESS_WARMUP=60 CESS_SAMPLES=60 CESS_SEEDS=1 CESS_JB_ITER=600 CESS_JB_BURN=200"
  Q1R="Q1_WARMUP=60 Q1_SAMPLES=60 Q1_SEEDS=1"; AMI="AMI_WARMUP=60 AMI_SAMPLES=400"
  PAIR="PAIR_RHAT=100"   # smoke fits are far too short for the R-hat gate
else
  ROT=""; ROT_SEEDS_MAIN=3
  LONG=""; LONG_SEEDS=3; LONG_M1=1,2,4; LONG_M2=8,16,32
  CONV=""; CONV_D=""
  CAL="CAL_REPS=200"
  CAB=""; CAB_R1=20; CAB_R2=50
  REAL="REAL_SEEDS=3"; CESS="CESS_SEEDS=3"; Q1R="Q1_SEEDS=2"; AMI=""; PAIR=""
fi

# ---- steps ----------------------------------------------------------------------
step_theory() {
  python dev/theory_rotation_toy.py
  python dev/theory_alpha_toy.py
  python dev/verify_absorbable_basis.py
}
step_core() {
  env $ROT ROT_GRID=core ROT_SEEDS=$ROT_SEEDS_MAIN ROT_ARMS=A,E,E_rotall,E_rotall_dense,A_rotdense \
    ROT_OUT="$OUT/pilot_rotate_grid.csv" $CAF Rscript dev/pilot_rotate_grid.R
  env $ROT ROT_GRID=core ROT_SEEDS=1 ROT_ARMS=D,D_rotall \
    ROT_OUT="$OUT/pilot_rotate_grid.csv" $CAF Rscript dev/pilot_rotate_grid.R
}
step_q1() {
  env $ROT ROT_GRID=q1 ROT_SEEDS=$ROT_SEEDS_MAIN ROT_OUT="$OUT/pilot_rotate_q1.csv" $CAF Rscript dev/pilot_rotate_grid.R
}
step_stress() {
  env $ROT ROT_GRID=stress ROT_SEEDS=$ROT_SEEDS_MAIN ROT_ARMS=A,A_rotdense,E_rotall \
    ROT_OUT="$OUT/pilot_rotate_stress.csv" $CAF Rscript dev/pilot_rotate_grid.R
}
step_q1long() {
  env $LONG LONG_SEEDS=$LONG_SEEDS LONG_MULT=$LONG_M1 LONG_OUT="$OUT/study_q1_longrun.csv" \
    $CAF Rscript dev/study_q1_longrun.R
  # extend only the unrotated arm until it meets the criterion (seeds 1-2, as submitted)
  env $LONG LONG_ARMS=A LONG_SEEDS=$([ "$SMOKE" = "1" ] && echo 1 || echo 2) LONG_MULT=$LONG_M2 \
    LONG_OUT="$OUT/study_q1_longrun.csv" $CAF Rscript dev/study_q1_longrun.R
}
step_converge() {
  env $CONV $CONV_D JR_OUTDIR="$OUT/converge" $CAF Rscript dev/jcgs_rev_converge.R
}
step_calib() {
  # the script exits 1 when no replicate passes its R-hat gate (always, in a smoke run)
  env $CAL CAL_DESIGNS=linear CAL_ARMS=A,A_rotdense CAL_OUT="$OUT/calibration_results.csv" \
    $CAF Rscript dev/study_calibration.R || [ "$SMOKE" = "1" ]
  env $PAIR CAL_OUT="$OUT/calibration_results.csv" PAIR_MD="$OUT/calibration_paired.md" \
    Rscript dev/calibration_paired.R
}
step_alphabias() {
  env $CAB CAB_CELLS=ref,fixed,weibull CAB_REPS=$CAB_R1 CAB_OUT="$OUT/alpha_bias_results.csv" \
    $CAF Rscript dev/study_alpha_bias.R
  env $CAB CAB_CELLS=n1200 CAB_REPS=$CAB_R2 CAB_OUT="$OUT/alpha_bias_results.csv" \
    $CAF Rscript dev/study_alpha_bias.R
}
step_realdata() {
  env $REAL REAL_ARMS=A,R,J REAL_OUTDIR="$OUT" REAL_TAG=study_realdata_rotate.csv \
    $CAF Rscript dev/study_realdata_rotate.R
  env $CESS CESS_OUTDIR="$OUT" $CAF Rscript dev/study_common_ess.R
}
step_q1real() {
  env $Q1R REAL_OUTDIR="$OUT" REAL_TAG=study_realdata_rotate.csv $CAF Rscript dev/pilot_q1_intercept.R
}
step_alphainfo() {
  env $AMI REAL_OUTDIR="$OUT" AMI_JCSV="$OUT/common_ess.csv" $CAF Rscript dev/alpha_missing_information.R
}
step_sec2() {
  SEC2_OUT="$OUT/sec2_pbc2_example.txt" $CAF Rscript dev/jcgs_sec2_pbc2.R
}
step_summaries() {
  ROT_SUMMARY_ONLY=1 ROT_GRID=core ROT_OUT="$OUT/pilot_rotate_grid.csv" Rscript dev/pilot_rotate_grid.R \
    > "$OUT/summary_core_grid.txt"
  ROT_SUMMARY_ONLY=1 ROT_GRID=q1 ROT_OUT="$OUT/pilot_rotate_q1.csv" Rscript dev/pilot_rotate_grid.R \
    > "$OUT/summary_q1_grid.txt"
  ROT_SUMMARY_ONLY=1 ROT_GRID=stress ROT_OUT="$OUT/pilot_rotate_stress.csv" Rscript dev/pilot_rotate_grid.R \
    > "$OUT/summary_stress_grid.txt"
  python dev/generality/table2_paper.py > "$OUT/table2_paper.md"
}
step_figures() {
  mkdir -p "$OUT/figures"
  FIG2_CORE="$OUT/pilot_rotate_grid.csv" FIG2_STRESS="$OUT/pilot_rotate_stress.csv" \
  FIG2_Q1="$OUT/pilot_rotate_q1.csv" FIG2_CONVERGE="$OUT/converge/fits.csv" \
  FIG2_Q1LONG="$OUT/study_q1_longrun.csv" FIG3_ALPHA="$OUT/alpha_missing_information.csv" \
  FIG_OUTDIR="$OUT/figures" python dev/figures/make_figures.py
}
step_generality() {
  GEN_SEEDS=5 python dev/generality/mixed_models.py
  JR_SEEDS=5 JR_OUTDIR="$OUT/baselines" Rscript dev/jcgs_rev_baselines.R
  JR_OUTDIR="$OUT/baselines" Rscript dev/generality/stan_rotation.R
  JR_OUTDIR="$OUT/baselines" Rscript dev/generality/ess_posterior.R
  JR_OUTDIR="$OUT/baselines" Rscript dev/generality/table2_paired.R
}

for s in theory core q1 stress q1long converge calib alphabias realdata q1real alphainfo sec2 summaries figures generality; do
  run_step "$s" "step_$s"
done
echo "== $(date '+%H:%M') finished. Results: $OUT"
ls "$OUT"/.done_* 2>/dev/null | sed 's|.*/.done_|   done: |'
