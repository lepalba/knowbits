#!/usr/bin/env bash
# Section 1 (docs/reproduce/1_text.md): every training command with --smoke=True (50 steps; works without a GPU), then the κ-real@64 pre-check on two existing
# runs given as arguments (tiny settings, written to a scratch copy). Prints one line per command: run key, steps, first / last loss, val.
#   KNOWBITS_DATA_ROOT=... KNOWBITS_OUT_ROOT=/tmp/smoke scripts/smoke_section1.sh [out/p4_A_std out/p4_M_std]
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
PY="${PYTHON:-python}"
fail=0
for c in p4_A_std p4_A_std_s2 p4_A_std_s3 p4_M_std p4_M_std_s2 p4_M_std_s3 p4_4c_A_512 p4_4c_M_512 p4_4c_A_1536 p4_4c_M_1536 p4_A_std_text p4_A_std_text750; do
  if "$PY" executables/python/train_p4.py "config/$c.py" --smoke=True > "$KNOWBITS_OUT_ROOT/smoke_$c.log" 2>&1; then
    "$PY" -c "import json, sys; r = json.load(open(sys.argv[1])); print(f\"$c: {len(r['losses'])} steps, loss {r['losses'][0]:.3f} -> {r['losses'][-1]:.3f}, val {r['val_loss_smoke']:.3f}\")" \
      "$KNOWBITS_OUT_ROOT/out/${c}_smoke/result.json"
  else
    echo "$c: FAILED (see $KNOWBITS_OUT_ROOT/smoke_$c.log)"; fail=1
  fi
done
if [ $# -eq 2 ]; then                         # the pre-check reads checkpoints: copy links to a scratch pair so the real runs are not written to
  for r in "$1" "$2"; do mkdir -p "$KNOWBITS_OUT_ROOT/precheck/$(basename "$r")"; for f in "$r"/*; do ln -sf "$(cd "$(dirname "$f")" && pwd)/$(basename "$f")" "$KNOWBITS_OUT_ROOT/precheck/$(basename "$r")/"; done; done
  rm -f "$KNOWBITS_OUT_ROOT/precheck/$(basename "$2")/kreal_precheck_k64.json"
  if "$PY" analysis/p4b_kreal_precheck.py "$KNOWBITS_OUT_ROOT/precheck/$(basename "$1")" "$KNOWBITS_OUT_ROOT/precheck/$(basename "$2")" \
      --device "${DEVICE:-cpu}" --k 8 --queries 2 --pairs 0 --batch-size 16 > "$KNOWBITS_OUT_ROOT/smoke_precheck.log" 2>&1; then
    echo "precheck (κ-real@k, greedy): ok"
  else
    echo "precheck: FAILED (see $KNOWBITS_OUT_ROOT/smoke_precheck.log)"; fail=1
  fi
fi
exit $fail
