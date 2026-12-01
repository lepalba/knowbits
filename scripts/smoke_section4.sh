#!/usr/bin/env bash
# Section 4 (docs/reproduce/4_bios_ru.md): "the commands run" -- not their numbers.
#   (1) the bioS-RU stand commands over a tiny bioS(1000) (the 80K stands take hours; the same commands, N, the pool and the epochs small);
#   (2) every training command with --smoke=True (50 steps; works without a GPU) on the real stands $KNOWBITS_DATA_ROOT/bios/N80000_s1_ru*;
#   (3) given a directory with finished runs (<dir>/out/<run key>), every evaluation on scratch copies of them (links to the checkpoints,
#       copies of the small files; the real runs are only read), with small limits. Needs the `ru` extra (pymorphy3, snowballstemmer).
#   KNOWBITS_DATA_ROOT=... KNOWBITS_OUT_ROOT=/tmp/smoke scripts/smoke_section4.sh [dir-with-out]
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
PY="${PYTHON:-python}"
O="$KNOWBITS_OUT_ROOT"
D="$KNOWBITS_DATA_ROOT/bios/N80000_s1"
RUNS="${1:-}"
DEV="${DEVICE:-cpu}"
mkdir -p "$O/logs"
fail=0
step() {     # name command... -> one line
  local n=$1 l="$O/logs/$1.log"; shift
  if "$@" > "$l" 2>&1; then echo "$n: ok"; else echo "$n: FAILED (see $l)"; fail=1; fi
}

# (1) the stand over bioS(1000)
T="$O/stand/N1000_s1"
rm -rf "$O/stand"
step stand_prepare "$PY" data/bios/prepare.py --N=1000 --seed=1 --out="$T"
step stand_compose "$PY" data/bios/compose_bounded.py --data "$T" --seed 1 --qa-frac 0.5 --pool 20000 --tokenize
step stand_ru_tokenizer "$PY" data/bios_ru/stand.py tokenizer "$T"
step stand_ru_build "$PY" data/bios_ru/stand.py build "$T" --f 0.25
step stand_ru_index "$PY" data/bios_ru/index_r1.py "${T}_ru25" --seed 1 --epochs 2 --workers 2 --df-max-rule language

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
for c in s6_RU0_N80k_s1 s6_RU5_N80k_s1 s6_RU25_N80k_s1 s6_RU25_N80k_s2 s6_RU25_N80k_s3; do
  if "$PY" executables/python/train.py "config/$c.py" --smoke=True > "$O/logs/train_$c.log" 2>&1; then summary "$c"
  else echo "$c: FAILED (see $O/logs/train_$c.log)"; fail=1; fi
done
[ -n "$RUNS" ] || exit $fail

# (3) evaluations on scratch copies of finished runs
E="$O/eval"
for r in s6_RU0_N80k_s1 s6_RU25_N80k_s1; do
  s="${D}_ru00"; [ "$r" = s6_RU25_N80k_s1 ] && s="${D}_ru25"
  rm -rf "$E/$r"; mkdir -p "$E/$r"
  for f in "$RUNS/out/$r"/ckpt*.pt; do ln -s "$f" "$E/$r/"; done
  cp "$RUNS/out/$r/config.json" "$RUNS/out/$r/bits.jsonl" "$E/$r/"
  step "${r}_eval_ru" "$PY" data/bios_ru/eval_ru.py "$E/$r" --data "$s" --limit 8 --device "$DEV"
  step "${r}_eval_ru_T4" "$PY" data/bios_ru/eval_ru.py "$E/$r" --data "$s" --loop-iters 4 --no-recall --limit 8 --device "$DEV"
  step "${r}_eval_rows" "$PY" data/bios_ru/eval_rows.py "$E/$r" --data "$s" --persons 8 --device "$DEV"
  step "${r}_eval_lang" "$PY" data/bios_ru/eval_lang.py "$E/$r" --data "$s" --n 16 --n-swap 8 --device "$DEV"
  step "${r}_gpu_resident" "$PY" analysis/gpu_resident.py "$E/$r" --device "$DEV"
  step "${r}_eval_keys" "$PY" data/bios_ru/eval_keys.py "$E/$r" --data "$s" --n 16 --device "$DEV"
  step "${r}_eval_cos" "$PY" data/bios_ru/eval_cos.py "$E/$r" --data "$s" --n 16 --device "$DEV"
done
step s6_RU25_N80k_s1_diag_swap "$PY" data/bios_ru/diag_swap.py "$E/s6_RU25_N80k_s1" --data "${D}_ru25" --n 16 --device "$DEV"
# the stem-miss table is written next to the script: run it on a copy of the repository and compare with the committed file
C="$O/stem_copy"; rm -rf "$C"; mkdir -p "$C"; cp -R data eval analysis wordkeys.py textindex.py "$C/" 2>/dev/null
step stem_table "$PY" "$C/data/bios_ru/stem_table.py" "$D"
if cmp -s "$C/data/bios_ru/data/stem_table.json" data/bios_ru/data/stem_table.json; then echo "stem_table: identical to the committed file"
else echo "stem_table: DIFFERS from the committed file"; fail=1; fi
exit $fail
