"""
Phase 4b, section 6 item 1 (CPU): the build of the 4b stand, stage by stage; every stage writes its files into OUT and the next reads them.

    scan       titles and lengths of every article (pass 1)                                  -> scan.npz, titles.json
    bpe        the tokenizer slice (first 200M characters by rank), BPE 16K, chars per token -> tokenizer_16k.json, bpe.json
    select     train ≈ 1B tokens / val ≈ 10M tokens by rank; the stand's entities           -> select.npz, entities.json
    tokenize   per file: tokens of train / val articles; attestation of the entities         -> tok/<k>.npz, attest/<k>.json
    forms      forms of every person of the export (label, title, aliases, redirects), hubs, scored values -> forms.pkl, forms.json
    count      per file: mentions, N_ent, N_fact, N_hub (articles only)                       -> counts.pkl
    split      buckets, QA / test split, QA documents; the mix (train.bin, val.bin, docs.npz) -> mix/, split.json
Then: data/phase4b/index.py on mix/ (the admission); stage `alias` -- the alias table of M-std-al (mix/index_alias.npz); tables for the journal.

    python executables/python/p4b_build.py scan --raw $D/phase4b/raw --out $D/phase4b --workers 24
"""

from __future__ import annotations

import argparse
import glob
import json
import multiprocessing as mp
import os
import pickle
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

from data.phase4b import corpus, counts, facts, qa, wikidata                      # noqa: E402

TRAIN_TOKENS = 1_000_000_000
VAL_TOKENS = 10_000_000
SLICE_CHARS = 200_000_000
ATTRS = wikidata.ATTRS_4B
_G = {}


def parquets(raw):
    return sorted(glob.glob(os.path.join(raw, 'wikipedia', '20231101.en', '*.parquet')))


def read_rows(path, rows=None, columns=('title', 'text')):
    import pyarrow.parquet as pq
    t = pq.read_table(path, columns=list(columns))
    cols = [t.column(c).to_pylist() for c in columns]
    idx = range(len(cols[0])) if rows is None else rows
    return [(i, *[c[i] for c in cols]) for i in idx]


# ---------------------------------------------------------------- stages

def stage_scan(a, log):
    meta, titles = corpus.scan(parquets(a.raw))
    meta['rank'] = corpus.ranks(len(titles), seed=1)
    np.savez(os.path.join(a.out, 'scan.npz'), **meta)
    json.dump(titles, open(os.path.join(a.out, 'titles.json'), 'w'))
    log(f'статей {len(titles)}, символов {int(meta["chars"].sum()):,}')


def stage_bpe(a, log):
    from data.phase4.tokenizer import train
    m = np.load(os.path.join(a.out, 'scan.npz'))
    allm = np.ones(len(m['chars']), dtype=bool)
    sl = corpus.slice_rows(m['chars'], m['rank'], allm, SLICE_CHARS)    # the lowest ranks -- inside the train sample by construction
    paths = parquets(a.raw)
    texts = []
    for k in sorted(set(m['fidx'][sl].tolist())):
        rows = sorted(m['row'][sl][m['fidx'][sl] == k].tolist())
        texts.extend(t for _, _, t in read_rows(paths[k], rows))
    tok = train(texts, os.path.join(a.out, 'tokenizer_16k.json'))
    n_tok = sum(len(x) for x in tok.encode_batch(texts))
    n_ch = sum(len(t) for t in texts)
    info = {'slice_articles': int(len(sl)), 'slice_chars': n_ch, 'slice_tokens': n_tok, 'chars_per_token': n_ch / n_tok,
            'vocab': tok.vocab_size}
    json.dump(info, open(os.path.join(a.out, 'bpe.json'), 'w'), indent=1)
    log(json.dumps(info))


def stage_select(a, log):
    m = np.load(os.path.join(a.out, 'scan.npz'))
    cpt = json.load(open(os.path.join(a.out, 'bpe.json')))['chars_per_token']
    tr, va = corpus.choose(m['chars'], m['rank'], int(TRAIN_TOKENS * cpt), int(VAL_TOKENS * cpt))
    titles = json.load(open(os.path.join(a.out, 'titles.json')))
    d = wikidata.load(a.raw)
    ent = corpus.entities(d['people'], titles, tr)
    np.savez(os.path.join(a.out, 'select.npz'), train=tr, val=va)
    json.dump(ent, open(os.path.join(a.out, 'entities.json'), 'w'))
    log(f'train {int(tr.sum())} статей, val {int(va.sum())}; людей выгрузки {len(d["people"])}, сущностей стенда {len(ent)}')


def _tokenize(k):
    from data.phase4.tokenizer import P4Tokenizer
    a = _G['a']
    tok = P4Tokenizer(os.path.join(a.out, 'tokenizer_16k.json'))
    m, sel = _G['scan'], _G['select']
    here = np.flatnonzero(m['fidx'] == k)
    tr, va = here[sel['train'][here]], here[sel['val'][here]]
    by_row = {int(m['row'][i]): int(i) for i in np.concatenate([tr, va])}
    rows = read_rows(_G['paths'][k], sorted(by_row))
    ent_of = _G['ent_of']
    out = {'train_idx': [], 'train': [], 'val': []}
    att = {}
    for r, title, text in rows:
        gi = by_row[r]
        ids = np.array(tok.encode(text), dtype=np.uint16)
        if _G['select']['train'][gi]:
            out['train_idx'].append(gi)
            out['train'].append(ids)
            e = ent_of.get(gi)
            if e is not None:
                att[e] = facts.attest(text, {x: _G['facts'][x].get(e, []) for x in ATTRS}, _G['value_names'])
        else:
            out['val'].append(ids)
    lens = np.array([len(x) for x in out['train']], dtype=np.int64)
    np.savez(os.path.join(a.out, 'tok', f'{k:03d}.npz'), idx=np.array(out['train_idx'], dtype=np.int64), lens=lens,
             tokens=np.concatenate(out['train']) if out['train'] else np.zeros(0, np.uint16),
             val_lens=np.array([len(x) for x in out['val']], dtype=np.int64),
             val=np.concatenate(out['val']) if out['val'] else np.zeros(0, np.uint16))
    json.dump(att, open(os.path.join(a.out, 'attest', f'{k:03d}.json'), 'w'))
    return k, int(lens.sum()), len(att)


def stage_tokenize(a, log):
    os.makedirs(os.path.join(a.out, 'tok'), exist_ok=True)
    os.makedirs(os.path.join(a.out, 'attest'), exist_ok=True)
    d = wikidata.load(a.raw)
    ent = json.load(open(os.path.join(a.out, 'entities.json')))
    _G.update(a=a, scan=dict(np.load(os.path.join(a.out, 'scan.npz'))), select=dict(np.load(os.path.join(a.out, 'select.npz'))),
              paths=parquets(a.raw), ent_of={int(i): q for q, i in ent.items()}, facts=d['facts'], value_names=d['value_names'])
    tot = 0
    with mp.get_context('fork').Pool(a.workers) as pool:
        for k, n, ne in pool.imap_unordered(_tokenize, range(len(_G['paths']))):
            tot += n
            log(f'  файл {k}: токенов {n:,}, сущностей {ne}; всего {tot:,}')


def stage_forms(a, log):
    d = wikidata.load(a.raw)
    titles = [t for t, _ in d['people'].values()]
    red = wikidata.redirects(os.path.join(a.raw, 'enwiki-latest-page.sql.gz'), os.path.join(a.raw, 'enwiki-latest-redirect.sql.gz'), titles)
    forms_all = {q: facts.forms(t, lab, d['aliases'].get(q, []), red.get(t, [])) for q, (t, lab) in d['people'].items()}
    hubs = facts.hub_forms(forms_all)
    ent = json.load(open(os.path.join(a.out, 'entities.json')))
    att = {}
    for f in sorted(glob.glob(os.path.join(a.out, 'attest', '*.json'))):
        att.update(json.load(open(f)))
    scored = {e: {x: facts.scored(v[x]) for x in ATTRS} for e, v in att.items()}
    used = {v for s in scored.values() for x, v in s.items() if v is not None and x != 'p569'}
    value_forms = {v: sorted({facts.norm_words(nm) for nm in d['value_names'].get(v, []) if facts.norm_words(nm)}) for v in used}
    years = {s['p569'] for s in scored.values() if s.get('p569')}
    value_forms.update({y: [(y,)] for y in years})
    stand = {q: forms_all[q] for q in ent}
    labels = {q: facts.label_of(*d['people'][q]) for q in ent}
    empty = [q for q, lab in labels.items() if not facts.norm_words(lab)]
    if empty:                                            # owner 16.10: caught here, not at the evaluation of the smoke
        raise SystemExit(f'сущностей стенда без метки (и без заголовка): {len(empty)}, напр. {empty[:5]}')
    others = [f for q, fs in forms_all.items() if q not in ent for f in fs]
    with open(os.path.join(a.out, 'forms.pkl'), 'wb') as fh:
        pickle.dump({'stand': stand, 'others': others, 'hubs': hubs, 'value_forms': value_forms, 'scored': scored, 'attest': att,
                     'labels': labels, 'redirects_n': sum(len(v) for v in red.values())}, fh)
    info = {'people_export': len(forms_all), 'forms_export': sum(len(v) for v in forms_all.values()), 'hub_forms': len(hubs),
            'stand_entities': len(stand), 'stand_forms': sum(len(v) for v in stand.values()),
            'stand_forms_in_hubs': sum(1 for fs in stand.values() for f in fs if f in hubs),
            'redirect_titles': sum(len(v) for v in red.values()),
            'labels_from_title': sum(1 for q in ent if not (d['people'][q][1] or '').strip()),
            'attested': {x: sum(1 for s in scored.values() if s[x] is not None) for x in ATTRS},
            'p569_weak': sum(1 for v in att.values() if v['p569']['attested']),
            'p569_strict': sum(1 for v in att.values() if v['p569'].get('strict'))}
    json.dump(info, open(os.path.join(a.out, 'forms_info.json'), 'w'), indent=1)
    json.dump({'labels': {q: list(facts.norm_words(lab)) for q, lab in labels.items()},
               'names': [list(f) for fs in stand.values() for f in fs if f not in hubs],
               'values': [list(f) for fs in value_forms.values() for f in fs]}, open(os.path.join(a.out, 'forms.json'), 'w'))
    log(json.dumps(info))


def _count(k):
    from data.phase4.tokenizer import P4Tokenizer
    a = _G['a']
    tok = P4Tokenizer(os.path.join(a.out, 'tokenizer_16k.json'))
    m, sel = _G['scan'], _G['select']
    here = np.flatnonzero((m['fidx'] == k) & sel['train'])
    by_row = {int(m['row'][i]): int(i) for i in here}
    c = counts.Counters()
    for r, title, text in read_rows(_G['paths'][k], sorted(by_row)):
        gi = by_row[r]
        enc = tok.tk.encode(text, add_special_tokens=False)
        w, wt = counts.words_of(text, enc.offsets)
        own = _G['ent_of'].get(gi)
        att = [x for x in ATTRS if own is not None and _G['scored'].get(own, {}).get(x) is not None]
        c.add(counts.doc_counts(w, wt, _G['matcher'], _G['scored'], own=own, attested_own=att, labels=_G['labels']))
    return k, c


def stage_count(a, log):
    fm = pickle.load(open(os.path.join(a.out, 'forms.pkl'), 'rb'))
    ent = json.load(open(os.path.join(a.out, 'entities.json')))
    matcher = counts.HashedMatcher(fm['stand'], fm['hubs'], fm['value_forms'], others=fm['others'])
    _G.update(a=a, scan=dict(np.load(os.path.join(a.out, 'scan.npz'))), select=dict(np.load(os.path.join(a.out, 'select.npz'))),
              paths=parquets(a.raw), ent_of={int(i): q for q, i in ent.items()}, scored=fm['scored'], matcher=matcher,
              labels={e: facts.norm_words(lab) for e, lab in fm['labels'].items()})
    log(f'сопоставитель: форм {len(matcher.fh):,}, длиннее {matcher.L} слов — {matcher.too_long}')
    tot = counts.Counters()
    with mp.get_context('fork').Pool(a.workers) as pool:
        for k, c in pool.imap_unordered(_count, range(len(_G['paths']))):
            tot.merge(c)
            log(f'  файл {k}: документов {c.docs}; всего {tot.docs}')
    with open(os.path.join(a.out, 'counts.pkl'), 'wb') as fh:
        pickle.dump(tot, fh)
    log(f'упоминаний {tot.mentions:,} (через метку {tot.label_mentions:,}), через хабы {tot.hub_mentions:,}, отброшенных вложенных '
        f'{tot.dropped:,}')


def stage_causal(a, log):
    """ owner 17.10 (д): the counting pass again with N_fact_causal (the value within 128 tokens AFTER a mention) -> counts_causal.pkl
    ({'n_fact_causal', 'n_fact'}); counts.pkl is not touched (its n_fact must equal the one recounted here) """
    fm = pickle.load(open(os.path.join(a.out, 'forms.pkl'), 'rb'))
    ent = json.load(open(os.path.join(a.out, 'entities.json')))
    matcher = counts.HashedMatcher(fm['stand'], fm['hubs'], fm['value_forms'], others=fm['others'])
    _G.update(a=a, scan=dict(np.load(os.path.join(a.out, 'scan.npz'))), select=dict(np.load(os.path.join(a.out, 'select.npz'))),
              paths=parquets(a.raw), ent_of={int(i): q for q, i in ent.items()}, scored=fm['scored'], matcher=matcher,
              labels={e: facts.norm_words(lab) for e, lab in fm['labels'].items()})
    tot = counts.Counters()
    with mp.get_context('fork').Pool(a.workers) as pool:
        for k, c in pool.imap_unordered(_count, range(len(_G['paths']))):
            tot.merge(c)
            log(f'  файл {k}: документов {c.docs}; всего {tot.docs}')
    with open(os.path.join(a.out, 'counts_causal.pkl'), 'wb') as fh:
        pickle.dump({'n_fact_causal': tot.n_fact_causal, 'n_fact': tot.n_fact}, fh)
    old = pickle.load(open(os.path.join(a.out, 'counts.pkl'), 'rb')).n_fact
    log(f'N_fact пересчитан — совпадает с counts.pkl: {old == tot.n_fact}; пар с N_fact > 0: {len(tot.n_fact):,}, с causal > 0: '
        f'{sum(1 for v in tot.n_fact_causal.values() if v):,}')


def stage_split(a, log):
    from data.phase4.mix import write
    from data.phase4.tokenizer import P4Tokenizer
    tok = P4Tokenizer(os.path.join(a.out, 'tokenizer_16k.json'))
    fm = pickle.load(open(os.path.join(a.out, 'forms.pkl'), 'rb'))
    c = pickle.load(open(os.path.join(a.out, 'counts.pkl'), 'rb'))
    d = wikidata.load(a.raw)
    attested = sorted(e for e, s in fm['scored'].items() if any(v is not None for v in s.values()))
    nf = {(e, x): c.n_fact.get((e, x), 0) for e in attested for x in ATTRS if fm['scored'][e][x] is not None}
    qa_set, test_set = qa.split(attested, nf, ATTRS, seed=1)

    def value_label(x, v):
        return v if x == 'p569' else d['value_names'][v][0]
    no_name = sorted(e for e in qa_set | test_set if not facts.norm_words(fm['labels'].get(e) or ''))
    if no_name:                                          # owner 16.10: no QA document or evaluation prompt with an empty name
        raise SystemExit(f'QA / test без имени: {len(no_name)}, напр. {no_name[:5]}')
    docs = qa.qa_documents(qa_set, fm['labels'], fm['scored'], value_label)
    train, val = [], []
    for f in sorted(glob.glob(os.path.join(a.out, 'tok', '*.npz'))):
        z = dict(np.load(f))          # once per file: NpzFile re-reads (and keeps) the whole array on every z[key]
        off = np.concatenate([[0], np.cumsum(z['lens'])])
        train.extend(z['tokens'][off[i]:off[i + 1]] for i in range(len(z['lens'])))
        vo = np.concatenate([[0], np.cumsum(z['val_lens'])])
        val.extend(z['val'][vo[i]:vo[i + 1]] for i in range(len(z['val_lens'])))
    qs = [(np.array(tok.encode(t), dtype=np.uint16), -1, 0) for _, _, t in docs]
    total = write(os.path.join(a.out, 'mix'), tok, train, val, [], qs, 1)
    qa_tok = int(sum(len(q[0]) + 1 for q in qs))
    info = {'attested_entities': len(attested), 'qa': len(qa_set), 'test': len(test_set), 'qa_docs': len(docs), 'qa_tokens': qa_tok,
            'tokens_total': int(total), 'qa_share': qa_tok / total, 'val_tokens': int(sum(len(v) + 1 for v in val))}
    json.dump({'info': info, 'qa': sorted(qa_set), 'test': sorted(test_set)}, open(os.path.join(a.out, 'split.json'), 'w'))
    log(json.dumps(info))


def stage_alias(a, log):
    """ after data/phase4b/index.py on mix/: the alias table of M-std-al -> mix/index_alias.npz, mix/index_alias.json """
    from data.phase4b import index
    from wordkeys import Lexicon
    mix = os.path.join(a.out, 'mix')
    codes = np.load(os.path.join(mix, 'index_r1.npz'))['codes']
    lex = Lexicon.load(os.path.join(mix, 'index_r1_lex.npz'))
    fm = pickle.load(open(os.path.join(a.out, 'forms.pkl'), 'rb'))
    labels = {e: facts.norm_words(lab) for e, lab in fm['labels'].items()}
    remap, st = index.alias_remap(codes, lex, fm['stand'], fm['hubs'], labels)
    np.savez(os.path.join(mix, 'index_alias.npz'), remap=remap)
    json.dump(st, open(os.path.join(mix, 'index_alias.json'), 'w'), indent=1)
    log(json.dumps(st))


def stage_r3(a, log):
    """ R3 on the PopQA queries (owner 15.10: evaluation queries only): mix/r3_popqa.npz (token-tuple hash -> word id), mix/r3_popqa.json """
    from data.phase4.loader import Keys
    from data.phase4.tokenizer import P4Tokenizer
    from data.phase4b import r3
    from eval import popqa
    from wordkeys import Lexicon
    mix = os.path.join(a.out, 'mix')
    keys = Keys(mix)
    lex = Lexicon.load(os.path.join(mix, 'index_r1_lex.npz'))
    words, df = r3.admitted_words(keys, lex, np.load(os.path.join(mix, 'index_r1.npz'))['df_text'])
    log(f'допущенных однословных ключей {len(words):,}')
    corr = r3.Corrector(words, df)
    rows = popqa.load(a.popqa)
    entries, st = r3.query_entries(keys, P4Tokenizer(os.path.join(a.out, 'tokenizer_16k.json')), [f"Q: {r['question']} A:" for r in rows],
                                   corr, lex)
    np.savez(os.path.join(mix, 'r3_popqa.npz'), hash=np.array(list(entries), dtype=np.int64), id=np.array(list(entries.values()), dtype=np.int64))
    json.dump(st | {'questions': len(rows)}, open(os.path.join(mix, 'r3_popqa.json'), 'w'), indent=1)
    log(json.dumps(st))


STAGES = {'scan': stage_scan, 'bpe': stage_bpe, 'select': stage_select, 'tokenize': stage_tokenize, 'forms': stage_forms,
          'count': stage_count, 'causal': stage_causal, 'split': stage_split, 'alias': stage_alias, 'r3': stage_r3}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('stage', choices=list(STAGES))
    ap.add_argument('--raw', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--popqa', default=None, help='stage r3: a local PopQA test.tsv (else the HF hub)')
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    log = lambda m: print(f'[{time.time() - t0:7.0f} с] {a.stage}: {m}', flush=True)       # noqa: E731
    STAGES[a.stage](a, log)
    return 0


if __name__ == '__main__':
    sys.exit(main())
