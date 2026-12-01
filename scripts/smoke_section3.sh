#!/usr/bin/env bash
# Section 3 (docs/reproduce/3_wikipedia.md): "the commands run" -- not their numbers.
#   (1) the stand: every stage of executables/python/p4b_build.py, the index and the alias table on a tiny synthetic raw export, then a short
#       train_p4 run of A and M-std-al on that stand and p4b_eval / p4b_strata / p4b_causal / p4b_value_diff on it (tests/test_p4b_build.py);
#   (2) every training command with --smoke=True (50 steps; works without a GPU) on the real stand $KNOWBITS_DATA_ROOT/phase4b;
#   (3) given a directory with finished runs (<dir>/out/<run key>), every evaluation on scratch copies of the runs and of the stand directory
#       (links to checkpoints and inputs, copies of the files the evaluations write; the real runs are only read), with small limits.
# bench/p4b_alias_gate.py compares the host bus with the card and needs a GPU: not run here.
#   KNOWBITS_DATA_ROOT=... KNOWBITS_OUT_ROOT=/tmp/smoke scripts/smoke_section3.sh [dir-with-out]
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
PY="${PYTHON:-python}"
O="$KNOWBITS_OUT_ROOT"
B="$KNOWBITS_DATA_ROOT/phase4b"
RUNS="${1:-}"
DEV="${DEVICE:-cpu}"
mkdir -p "$O/logs"
fail=0
step() {     # name command... -> one line
  local n=$1 l="$O/logs/$1.log"; shift
  if "$@" > "$l" 2>&1; then echo "$n: ok"; else echo "$n: FAILED (see $l)"; fail=1; fi
}

# (1) the stand pipeline on a synthetic raw export
step stand_pipeline "$PY" -m pytest tests/test_p4b_build.py -m "" -q -p no:cacheprovider

# (2) training, --smoke=True
for c in p4b_A_std p4b_M_std_al p4b_M_std_al_wm; do
  if "$PY" executables/python/train_p4.py "config/$c.py" --smoke=True > "$O/logs/train_$c.log" 2>&1; then
    "$PY" -c "import json, sys; r = json.load(open(sys.argv[1])); print(f\"$c: {len(r['losses'])} steps, loss {r['losses'][0]:.3f} -> {r['losses'][-1]:.3f}, val {r['val_loss_smoke']:.3f}\")" \
      "$O/out/${c}_smoke/result.json"
  else
    echo "$c: FAILED (see $O/logs/train_$c.log)"; fail=1
  fi
done
[ -n "$RUNS" ] || exit $fail

# (3) evaluations on scratch copies
E="$O/eval"
rm -rf "$E"; mkdir -p "$E"
SB="$E/phase4b"                              # the stand: links to every input, copies of the two files the evaluations write
mkdir -p "$SB"
for f in "$B"/* "$B"/.done_*; do
  case "$(basename "$f")" in tables.json|causal.json) cp "$f" "$SB/" ;; *) ln -s "$f" "$SB/" ;; esac
done
for r in p4b_A_std p4b_M_std_al p4b_M_std_al_wm; do
  mkdir -p "$E/$r"
  for f in "$RUNS/out/$r"/*; do
    case "$(basename "$f")" in *.pt) ln -s "$f" "$E/$r/" ;; *.json|*.csv) cp "$f" "$E/$r/" ;; esac
  done
  step "${r}_eval" "$PY" analysis/p4b_eval.py "$E/$r" --build "$SB" --device "$DEV" --pairs 20 --queries 4 --k 8 --swap-pairs 5 --records
done
step p4b_M_std_al_eval_swap_qa "$PY" analysis/p4b_eval.py "$E/p4b_M_std_al" --build "$SB" --device "$DEV" --swap-pairs 5 --swap-part qa
step p4b_M_std_al_row_stats "$PY" analysis/p4b_row_stats.py "$E/p4b_M_std_al" --build "$SB"
for m in p4b_M_std_al p4b_M_std_al_wm; do
  step "${m}_strata" "$PY" analysis/p4b_strata.py "$E/p4b_A_std" "$E/$m" --build "$SB" --device "$DEV" --queries 3 --swap-pairs 2
  step "${m}_value_diff" "$PY" analysis/p4b_value_diff.py "$E/p4b_A_std" "$E/$m" --build "$SB" --device "$DEV" --per-bucket 4 --block 256
done
step causal "$PY" analysis/p4b_causal.py --build "$SB" --strata "$E/p4b_M_std_al/strata.json"
step tables "$PY" analysis/p4b_tables.py "$SB"
exit $fail
