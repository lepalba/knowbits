#!/usr/bin/env bash
# Phase 4b, the raw data (network and disk; fetched 2026-10-15; sizes and sha256 of what was fetched -- manifests/phase4b.json):
#   facts and name forms -- Wikidata through the QLever SPARQL endpoint (TSV): people (P31 = Q5) with an article in en.wikipedia, the label,
#     aliases, P569, P19, P27, P106, labels and aliases of the values (Wikidata5M has no literals -- no P569; the full JSON dump, ~140 GB,
#     did not fit the disk budget). The endpoint serves a live index, so a fetch today gives a later snapshot than the one in the manifest;
#   text -- HF wikimedia/wikipedia 20231101.en (parquet; revision in the manifest); redirects -- the enwiki dump (redirect + page, latest;
#     the dump's own completion time in the manifest).
#   KNOWBITS_DATA_ROOT=... scripts/p4b_fetch.sh
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
OUT="$KNOWBITS_DATA_ROOT/phase4b/raw"
mkdir -p "$OUT"
exec > >(tee -a "$OUT/fetch.log") 2>&1
log() { echo "$(date '+%F %T') $*"; }
EP="https://qlever.dev/api/wikidata"
PFX='PREFIX wd: <http://www.wikidata.org/entity/> PREFIX wdt: <http://www.wikidata.org/prop/direct/> PREFIX schema: <http://schema.org/>
PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#> PREFIX skos: <http://www.w3.org/2004/02/skos/core#>'
HUM='?p wdt:P31 wd:Q5 . ?a schema:about ?p ; schema:isPartOf <https://en.wikipedia.org/> .'
q() {   # name, query body
  [ -s "$OUT/$1.tsv" ] && { log "$1: already there"; return 0; }
  log "$1: query"
  curl -sSL --fail -m 3600 -G "$EP" --data-urlencode "query=$PFX $2" -H "Accept: text/tab-separated-values" -o "$OUT/$1.tsv.part" \
    && mv "$OUT/$1.tsv.part" "$OUT/$1.tsv" && log "$1: $(wc -l < "$OUT/$1.tsv") lines" || log "$1: ERROR"
}
q people   "SELECT ?p ?title ?label WHERE { $HUM ?a schema:name ?title . OPTIONAL { ?p rdfs:label ?label FILTER(LANG(?label) = \"en\") } }"
q aliases  "SELECT ?p ?alias WHERE { $HUM ?p skos:altLabel ?alias FILTER(LANG(?alias) = \"en\") }"
q p569     "SELECT ?p ?v WHERE { $HUM ?p wdt:P569 ?v }"
for P in P19 P27 P106; do
  q "$(echo $P | tr P p)" "SELECT ?p ?v WHERE { $HUM ?p wdt:$P ?v }"
done
q values   "SELECT ?v ?label WHERE { { SELECT DISTINCT ?v WHERE { $HUM ?p wdt:P19|wdt:P27|wdt:P106 ?v } } ?v rdfs:label ?label FILTER(LANG(?label) = \"en\") }"
q valalias "SELECT ?v ?alias WHERE { { SELECT DISTINCT ?v WHERE { $HUM ?p wdt:P19|wdt:P27|wdt:P106 ?v } } ?v skos:altLabel ?alias FILTER(LANG(?alias) = \"en\") }"
for f in redirect page; do
  [ -s "$OUT/enwiki-latest-$f.sql.gz" ] && { log "$f.sql.gz: already there"; continue; }
  log "enwiki $f: download"
  wget -q -c -O "$OUT/enwiki-latest-$f.sql.gz" "https://dumps.wikimedia.org/enwiki/latest/enwiki-latest-$f.sql.gz" && log "enwiki $f: done" \
    || log "enwiki $f: ERROR"
done
log "wikipedia 20231101.en: download (HF)"
python -c "
from huggingface_hub import snapshot_download
p = snapshot_download('wikimedia/wikipedia', repo_type='dataset', allow_patterns=['20231101.en/*'], local_dir='$OUT/wikipedia',
                      revision='b04c8d1ceb2f5cd4588862100d08de323dccfbaa')
print(p)" && log "wikipedia: done ($(du -sh "$OUT/wikipedia" | cut -f1))" || log "wikipedia: ERROR"
log "phase 4b raw data: end"
