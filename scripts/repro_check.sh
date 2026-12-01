#!/usr/bin/env bash
# Reproducibility check (needs a GPU; run only when confirmed): from a CLEAN clone of this repository, A-std-512 and M-std-512 (phase 4c) for the
# first 300 steps of the SAME runs -- `train_p4 --stop_after=301`: the schedule, the data, the seeds and the memory as for the full budget --
# and their train loss step by step against the saved log.csv of the original runs (the run-logs archive, checked against
# manifests/run_logs.json). Criterion: |L_new - L_ref| / L_ref <= 1e-3 at step 300 and at every logged step of 200..300
# (analysis/repro_compare.py). Prints the line for docs/REPRODUCIBILITY.md (date, commit, both results).
#   KNOWBITS_DATA_ROOT=... KNOWBITS_OUT_ROOT=/tmp/repro scripts/repro_check.sh /path/to/run-logs
set -uo pipefail
SRC="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LOGS="${1:?the run-logs directory of the archive (run-logs/<run key>/log.csv)}"
PY="${PYTHON:-python}"
O="$KNOWBITS_OUT_ROOT"
C="$O/clean"
rm -rf "$C"
git clone -q "$SRC" "$C" || exit 2
cd "$C"
[ -z "$(git status --porcelain)" ] || { echo "the clone is not clean"; exit 2; }
commit=$(git rev-parse --short HEAD)
mkdir -p "$O/logs"
fail=0; line=""
for c in p4_4c_A_512 p4_4c_M_512; do
  rm -rf "$O/out/${c}_repro"
  if ! "$PY" executables/python/train_p4.py "config/$c.py" --stop_after=301 > "$O/logs/repro_$c.log" 2>&1; then
    echo "$c: training FAILED (see $O/logs/repro_$c.log)"; fail=1; continue
  fi
  r=$("$PY" analysis/repro_compare.py "$O/out/${c}_repro" "$LOGS/$c/log.csv" --manifest manifests/run_logs.json --key "$c/log.csv") || fail=1
  echo "$r"; line="$line; $r"
done
echo "docs/REPRODUCIBILITY.md: reproducibility $(date +%Y-%m-%d), commit $commit, clean clone, 300 steps of the same runs:${line#;} -> $([ $fail = 0 ] && echo OK || echo NOT OK)"
exit $fail
