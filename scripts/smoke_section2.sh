#!/usr/bin/env bash
# Section 2 (docs/reproduce/2_bios.md): "the commands run" -- not their numbers.
#   (1) the stand commands on a tiny bioS(1000) (the 80K stand takes hours; the same commands with N, the pool and the epochs small);
#   (2) every training command with --smoke=True (50 steps; works without a GPU) on the real stand $KNOWBITS_DATA_ROOT/bios/N80000_s1;
#   (3) given a directory with finished runs (<dir>/out/<run key>), every evaluation on a scratch copy of them (links to the checkpoints,
#       copies of the small files; the real runs are only read), with small limits.
# One line per command: name and ok, or the log to read. 5a / 5b train from the I-sum s1 checkpoint and need (3)'s directory.
#   KNOWBITS_DATA_ROOT=... KNOWBITS_OUT_ROOT=/tmp/smoke scripts/smoke_section2.sh [dir-with-out]
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
PY="${PYTHON:-python}"
O="$KNOWBITS_OUT_ROOT"
D="$KNOWBITS_DATA_ROOT/bios/N80000_s1"
ND="${D}_acc20k_p2h"
RUNS="${1:-}"
DEV="${DEVICE:-cpu}"
mkdir -p "$O/logs"
fail=0
step() {     # name command... -> one line
  local n=$1 l="$O/logs/$1.log"; shift
  if "$@" > "$l" 2>&1; then echo "$n: ok"; else echo "$n: FAILED (see $l)"; fail=1; fi
}

# (1) the stand on bioS(1000)
T="$O/stand/N1000_s1"
rm -rf "$O/stand"
step stand_prepare "$PY" data/bios/prepare.py --N=1000 --seed=1 --out="$T"
step stand_compose "$PY" data/bios/compose_bounded.py --data "$T" --seed 1 --qa-frac 0.5 --pool 20000 --tokenize
step stand_form_stats "$PY" data/bios/form_stats.py "$T" --seed 1 --epochs 2 --workers 2
step stand_index_build "$PY" data/bios/index_build.py "$T" --seed 1 --epochs 2 --workers 2 --form --form-stats "$T/form_s1.npz"
step stand_reverse "$PY" data/bios/reverse.py "$T" --persons 50
step stand_accum "$PY" data/bios/accum_stand.py "$T" --n 200 --people-seed 2 --keep-old-names --n-eval 100 --out "${T}_acc_p2h"
step stand_index_grow "$PY" data/bios/index_grow.py "$T" "${T}_acc_p2h" --seed 1 --epochs 2 --workers 2

# (2) training, --smoke=True
summary() {  # run key -> steps, first / last train loss, the last val loss
  "$PY" - "$O/out/${1}_smoke" "$1" <<'PY'
import csv, os, sys
d, k = sys.argv[1], sys.argv[2]
log = list(csv.DictReader(open(os.path.join(d, 'log.csv'))))
val = list(csv.DictReader(open(os.path.join(d, 'val.csv'))))
print(f"{k}: {len(log)} steps, loss {float(log[0]['train_loss']):.3f} -> {float(log[-1]['train_loss']):.3f}, val {float(val[-1]['val_loss']):.3f}")
PY
}
train() {    # run key [extra args]
  local c=$1; shift
  if "$PY" executables/python/train.py "config/$c.py" --smoke=True "$@" > "$O/logs/train_$c.log" 2>&1; then summary "$c"
  else echo "$c: FAILED (see $O/logs/train_$c.log)"; fail=1; fi
}
for c in p35_cal36_N80k_s1 p35_A_N80k_s2 p35_A_N80k_s3 p35_C_N80k_s1 p35_C_N80k_s2 p35_C_N80k_s3 p35_Cp_N80k_s1 p35_Cp_N80k_s2 \
         p35_Cp_N80k_s3 p35_B_N80k_s1 s4_Isum_N80k_s1 s4_Isum_N80k_s2 s4_Isum_N80k_s3 s4_Iatt_N80k_s1 s4_Iattmax_N80k_s1 \
         p35_cal_N20k_s1 p35_cal_N40k_s1 p35_cal36_N40k_s1 rv_R3p_s1_lr1.5e-3 rv_R3p_s2_lr1.5e-3 rv_R3p_s3_lr1.5e-3; do
  train "$c"
done
if [ -n "$RUNS" ]; then
  train s5a_acc_Isum_N80k_s1 --accum_from="$RUNS/out/s4_Isum_N80k_s1"
  train s5b_acc_Isum_N80k_s1 --accum_from="$RUNS/out/s4_Isum_N80k_s1"
else
  echo "s5a / s5b: skipped (no directory with the I-sum s1 checkpoint)"
fi
[ -n "$RUNS" ] || exit $fail

# (3) evaluations on scratch copies of finished runs
E="$O/eval"
copy() {     # run key -> $E/<run key>: links to the checkpoints, copies of config.json / bits.jsonl
  local s="$RUNS/out/$1" t="$E/$1"
  rm -rf "$t"; mkdir -p "$t"
  for f in "$s"/ckpt*.pt; do ln -s "$f" "$t/"; done
  cp "$s/config.json" "$s/bits.jsonl" "$t/"
}
A_RUNS="$RUNS/out/p35_cal36_N80k_s1 $RUNS/out/p35_A_N80k_s2 $RUNS/out/p35_A_N80k_s3"
for r in p35_cal36_N80k_s1 p35_C_N80k_s1 p35_Cp_N80k_s1 s4_Isum_N80k_s1; do
  copy "$r"
  for s in eval_pairs eval_qa; do step "${r}_compose_$s" "$PY" eval/compose.py "$E/$r" --data "$D" --set "$s" --limit 16 --device "$DEV"; done
  passes="1 2 3 4"; [ "$r" = p35_Cp_N80k_s1 ] && passes="1 2 3 4 5"
  step "${r}_by_passes" "$PY" eval/by_passes.py "$E/$r" --data "$D" --passes $passes --limit 16 --persons 16 --device "$DEV"
  step "${r}_gpu_resident" "$PY" analysis/gpu_resident.py "$E/$r" --device "$DEV"
done
for r in p35_C_N80k_s1 p35_Cp_N80k_s1; do
  step "${r}_swap_address" "$PY" eval/swap_address.py "$E/$r" --data "$D" --persons 16 --device "$DEV"
  step "${r}_swap_row_bio" "$PY" eval/swap_row_bio.py "$E/$r" --data "$D" --persons 16 --device "$DEV"
done
for r in p35_C_N80k_s1 s4_Isum_N80k_s1; do
  step "${r}_invariance" "$PY" eval/invariance.py "$E/$r" --data "$D" --ckpts ckpt.pt --persons 16 --device "$DEV"
  step "${r}_diag_step3" "$PY" eval/diag_step3.py "$E/$r" --data "$D" --persons 16 --pairs 16 --device "$DEV"
done
step s4_Isum_N80k_s1_swap_index_row "$PY" eval/swap_index_row.py "$E/s4_Isum_N80k_s1" --data "$D" --persons 16 --device "$DEV"
step s4_Isum_N80k_s1_reverse_q "$PY" eval/reverse_q.py "$E/s4_Isum_N80k_s1" --data "$D" --persons 16 --device "$DEV"
step p35_cal36_N80k_s1_result "$PY" analysis/p35_result.py "$E/p35_cal36_N80k_s1" "$E/p35_cal36_N80k_s1/result.json"
for r in p35_C_N80k_s1 p35_Cp_N80k_s1 s4_Isum_N80k_s1; do
  step "${r}_result" "$PY" analysis/p35_result.py "$E/$r" "$E/$r/result.json" --ref $A_RUNS
done
# the pre-checks D / D' (arm A s1), the rows at int8 (C s1), the routing by form (I-att s1), aliases (I-sum s1), R3' at 20K
step p35_cal36_N80k_s1_precheck_d "$PY" eval/precheck_d.py "$E/p35_cal36_N80k_s1" --data "$D" --train-people 64 --steps 5
step p35_cal36_N80k_s1_precheck_d_v2 "$PY" eval/precheck_d.py "$E/p35_cal36_N80k_s1" --data "$D" --train-people 64 --steps 5 --variant 2
step p35_cal36_N80k_s1_precheck_dprime "$PY" eval/precheck_dprime.py "$E/p35_cal36_N80k_s1" --data "$D" --taus 0.05
step p35_C_N80k_s1_quant_rows "$PY" eval/quant_rows.py "$E/p35_C_N80k_s1" --data "$D" --bits 8 --device "$DEV"
copy s4_Iatt_N80k_s1
step s4_Iatt_N80k_s1_route_by_form "$PY" eval/route_by_form.py "$E/s4_Iatt_N80k_s1" --data "$D" --persons 16 --device "$DEV"
step s4_Iatt_N80k_s1_route_cos "$PY" eval/route_cos.py "$E/s4_Iatt_N80k_s1" --data "$D" --persons 16 --device "$DEV"
step s4_Isum_N80k_s1_aliases "$PY" eval/aliases.py "$E/s4_Isum_N80k_s1" --data "$D" --pairs 16 --persons 2000 --device "$DEV"
r=rv_R3p_s1_lr1.5e-3
copy "$r"
D20="$KNOWBITS_DATA_ROOT/bios/N20000_s1"
for s in eval_pairs eval_qa; do step "${r}_compose_$s" "$PY" eval/compose.py "$E/$r" --data "$D20" --set "$s" --limit 16 --device "$DEV"; done
step "${r}_by_passes" "$PY" eval/by_passes.py "$E/$r" --data "$D20" --limit 16 --persons 16 --device "$DEV"
step "${r}_precheck_dprime" "$PY" eval/precheck_dprime.py "$E/$r" --data "$D20" --taus 0.05
step "${r}_result" "$PY" analysis/p35_result.py "$E/$r" "$E/$r/result.json"
# step 5a: the old held-out sets are read from the accumulation stand (docs/reproduce/2_bios.md)
r=s5a_acc_Isum_N80k_s1
copy "$r"
B="$RUNS/out/s4_Isum_N80k_s1"
for s in eval_pairs eval_pairs_old eval_qa_old; do step "${r}_compose_$s" "$PY" eval/compose.py "$E/$r" --data "$ND" --set "$s" --limit 16 --device "$DEV"; done
step "${r}_accum_check" "$PY" eval/accum_check.py "$E/$r" --base "$B" --old-data "$D" --new-data "$ND" --device "$DEV"
step "${r}_accum_exact" "$PY" eval/accum_exact.py "$E/$r" --base "$B" --old-data "$D" --new-data "$ND" --variant a --limit 16 --device "$DEV"
step "${r}_accum_groups" "$PY" eval/accum_groups.py "$E/$r" --base "$B" --old-data "$D" --new-data "$ND" --limit 16 --device "$DEV"
step "${r}_result" "$PY" analysis/s5_result.py "$E/$r" "$B" "$E/$r/result.json"
exit $fail
