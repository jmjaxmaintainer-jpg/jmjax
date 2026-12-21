#!/usr/bin/env bash
# ==============================================================================
# dev/jcgs_archive/make_archive.sh - build the JCGS code archive (revision).
#
#   bash dev/jcgs_archive/make_archive.sh [RESULTS_ROOT]
#
# From the jmjax folder, on a clean checkout (everything committed). Takes the
# current commit (HEAD), checks that its package code is identical to the
# v0.6.0 release, and writes
#   RESULTS_ROOT/jcgs_code_archive_<commit>_<timestamp>/jmjax-jcgs-code.zip
# containing jmjax/ (git archive of HEAD), results/ (jcgs_060 and jcgs_rev)
# and README.md (this folder's README, with the commit filled in).
# RESULTS_ROOT defaults to ~/Documents/R/jmjax_results.
# ==============================================================================
set -euo pipefail
cd "$(dirname "$0")/../.."
RES="${1:-$HOME/Documents/R/jmjax_results}"

if [ -n "$(git status --porcelain --untracked-files=no)" ]; then
  echo "commit everything first: the archive is built from HEAD" >&2; exit 1
fi
if ! git diff --quiet v0.6.0 HEAD -- R inst src DESCRIPTION NAMESPACE; then
  echo "the package code differs from v0.6.0:" >&2
  git diff --stat v0.6.0 HEAD -- R inst src DESCRIPTION NAMESPACE >&2; exit 1
fi
for d in "$RES/jcgs_060" "$RES/jcgs_rev"; do
  [ -d "$d" ] || { echo "missing $d" >&2; exit 1; }
done
for s in theory core q1 stress q1long converge calib alphabias realdata q1real alphainfo sec2 summaries figures; do
  [ -f "$RES/jcgs_060/.done_$s" ] || echo "WARNING: step '$s' has no stamp in $RES/jcgs_060" >&2
done

COMMIT=$(git rev-parse --short HEAD)
OUT="$RES/jcgs_code_archive_${COMMIT}_$(date +%Y%m%d_%H%M%S)"
STAGE="$OUT/jmjax-jcgs-code"
mkdir -p "$STAGE/results"
git archive --prefix="jmjax/" HEAD | tar -x -C "$STAGE"
echo "$COMMIT" > "$STAGE/jmjax/ARCHIVE_COMMIT"
# results: the rerun folder (without its preview files and stamps) and the
# non-jmjax runs
# (also without the working notes exchanged between the package and paper chats)
rsync -a --exclude '.done_*' --exclude '_preview_*' --exclude 'jcgs_*note*.md' \
  "$RES/jcgs_060/" "$STAGE/results/"
rsync -a "$RES/jcgs_rev/" "$STAGE/results/jcgs_rev/"
sed -e "s/@COMMIT@/$COMMIT/" -e "s/@DATE@/$(date +%Y-%m-%d)/" \
  dev/jcgs_archive/README.md > "$STAGE/README.md"
(cd "$OUT" && zip -qrX jmjax-jcgs-code.zip jmjax-jcgs-code)
ls -l "$OUT/jmjax-jcgs-code.zip"
echo "commit $COMMIT; package code identical to v0.6.0"
