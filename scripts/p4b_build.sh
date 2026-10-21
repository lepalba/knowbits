#!/usr/bin/env bash
# Phase 4b, the stand (CPU): executables/python/p4b_build.py stage by stage -- scan (articles of the people), bpe (16K tokenizer), select (the
# text budget), tokenize, forms (name forms: the label, Wikidata aliases, redirects), count (mentions and attested facts, N_fact), split
# (test / QA entities, the mix), then the index, the alias table of M-std-al, R3 (PopQA words), candidates per position, the tables of the
# stand (attested facts, bucket sizes), and causal (N_fact counted causally, diagnostic (д)). A stage done before (marker <D>/.done_<stage>)
# is skipped, so a second call continues where the first stopped. Products and their sha256 -- manifests/phase4b.json.
#   KNOWBITS_DATA_ROOT=... scripts/p4b_build.sh [workers]
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
PY="${PYTHON:-python}"
W="${1:-16}"
D="$KNOWBITS_DATA_ROOT/phase4b"
log() { echo "$(date '+%F %T') $*"; }
run() {     # run NAME CMD...
  local n="$1"; shift
  [ -e "$D/.done_$n" ] && { log "stage $n -- skipped (done)"; return; }
  log "stage $n -- start"
  "$@" || { log "stage $n -- ERROR"; exit 1; }
  touch "$D/.done_$n"; log "stage $n -- done"
}
stage() { run "$1" "$PY" executables/python/p4b_build.py "$1" --raw "$D/raw" --out "$D" --workers "$W"; }
for s in scan bpe select tokenize forms count split; do stage "$s"; done
run index "$PY" data/phase4b/index.py "$D/mix" --tokenizer "$D/tokenizer_16k.json" --forms "$D/forms.json" --workers "$W"
stage alias
stage r3
run cand "$PY" data/phase4/cand_stats.py "$D/mix" --window 128 --out-name index_r1_cand_w128.json
run tables "$PY" analysis/p4b_tables.py "$D"
stage causal
log "phase 4b stand: done"
