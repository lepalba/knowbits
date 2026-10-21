"""
Phase 4a, the PHASE4 notes (not in this repository) section 1.1 (owner's clarifications, the project log, 11.10 10:05): the training stream -- documents mixed uniformly,
no domain prefixes, one epoch (every document once), EOT before every document.

    text       FineWeb-Edu documents in file / row order until `text_tokens` (whole documents); the next documents until
               `val_tokens` -- the held-out slice (val.bin)
    biographies every person of every class E: E biographies (data/phase4/stand.py)
    questions  every class: q_ratio x its biographies, pairs inside the class, in rounds; the `older` type with the first-token tag
               of the names in this tokenizer (compose.sample_pairs' rule)
    eval       held-out pairs over the bio-only people of every class (eval_pairs_<E>.jsonl, 5 000 each)

The order of the training documents is a permutation (seed). Written: train.bin / val.bin (uint16 tokens), docs.npz (per training
document in stream order: offset of its EOT, length with the EOT, source 0 text / 1 biography / 2 question, person (biography; -1
else), class E (biography, question; 0 for text)), mix.json (counts, tokens per source, biography lengths).

    python data/phase4/mix.py --stand $D/phase4/stand_4a --tokenizer $D/phase4/tokenizer_16k.json --text <parquet ...> --out $D/phase4/mix_4a
    python data/phase4/mix.py --stand $D/phase4/stand_0 ... --text-tokens 0 --val-tokens 0 --out $D/phase4/mix_0       (step 0: no text)
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

from data.phase4.stand import Stand                                     # noqa: E402
from data.phase4.tokenizer import P4Tokenizer, text_docs                # noqa: E402

TEXT, BIO, QUESTION = 0, 1, 2


def tokenize_text(tok, parquet_paths, text_tokens, val_tokens, batch=2048, extra_tokens=0):
    """ -> (train docs [np.uint16 arrays], val docs) in file / row order: train up to text_tokens, then val up to val_tokens, then (arm
    A-std-text, owner 19.10) `extra_tokens` more train documents AFTER the val slice -- so the first train documents and the val slice are
    those of a run without the extra """
    train, val, n_tr, n_val, n_ex = [], [], 0, 0, 0
    buf = []

    def flush():
        nonlocal n_tr, n_val, n_ex
        for ids in tok.encode_batch(buf):
            a = np.asarray(ids, dtype=np.uint16)
            if n_tr < text_tokens:
                train.append(a)
                n_tr += len(a)
            elif n_val < val_tokens:
                val.append(a)
                n_val += len(a)
            elif n_ex < extra_tokens:
                train.append(a)
                n_ex += len(a)
        buf.clear()

    if text_tokens + val_tokens + extra_tokens > 0:
        for t in text_docs(parquet_paths):
            buf.append(t)
            if len(buf) >= batch:
                flush()
                if n_tr >= text_tokens and n_val >= val_tokens and n_ex >= extra_tokens:
                    break
        if buf:
            flush()
    return train, val


def tokenize_bioS(tok, s, batch=4096, log=print, n_eval=5000):
    """ -> lists of (tokens, person, class) for biographies and (tokens, -1, class) for questions; eval pairs per class """
    tag = {p.name: tok.encode(' ' + p.name)[0] for p in s.people}
    bios, qs, rounds, evals = [], [], {}, {}
    texts, meta = [], []

    def flush(dst):
        for ids, m in zip(tok.encode_batch(texts), meta):
            dst.append((np.asarray(ids, dtype=np.uint16),) + m)
        texts.clear()
        meta.clear()

    for k, x, t in s.bios():
        texts.append(t)
        meta.append((k, int(s.E[k])))
        if len(texts) >= batch:
            flush(bios)
    flush(bios)
    log(f'биографий {len(bios)}')
    for e in s.classes():
        rows, rounds[e] = s.questions(e, tag=tag)
        for r in rows:
            texts.append(r['q'] + r['a'])
            meta.append((-1, e))
            if len(texts) >= batch:
                flush(qs)
        flush(qs)
        evals[e] = s.eval_pairs(e, n=n_eval, tag=tag)
        log(f'класс {e}: вопросов {len(rows)} ({rounds[e]} раундов)')
    return bios, qs, rounds, evals


def write(out, tok, text_tr, text_val, bios, qs, seed):
    os.makedirs(out, exist_ok=True)
    docs = [(a, TEXT, -1, 0) for a in text_tr] + [(a, BIO, k, e) for a, k, e in bios] + [(a, QUESTION, k, e) for a, k, e in qs]
    order = np.random.default_rng([seed, 61]).permutation(len(docs))
    lens = np.array([len(docs[i][0]) + 1 for i in order], dtype=np.int64)
    offs = np.concatenate([[0], np.cumsum(lens)[:-1]])
    total = int(lens.sum())
    mm = np.memmap(os.path.join(out, 'train.bin'), dtype=np.uint16, mode='w+', shape=(total,))
    for j, i in enumerate(order):
        a = docs[i][0]
        mm[offs[j]] = tok.eot_id
        mm[offs[j] + 1:offs[j] + 1 + len(a)] = a
    mm.flush()
    del mm
    np.savez(os.path.join(out, 'docs.npz'), offset=offs, length=lens,
             source=np.array([docs[i][1] for i in order], dtype=np.int8),
             person=np.array([docs[i][2] for i in order], dtype=np.int32),
             cls=np.array([docs[i][3] for i in order], dtype=np.int16))
    vl = [len(a) + 1 for a in text_val]
    vm = np.memmap(os.path.join(out, 'val.bin'), dtype=np.uint16, mode='w+', shape=(max(1, sum(vl)),))
    at = 0
    for a in text_val:
        vm[at] = tok.eot_id
        vm[at + 1:at + 1 + len(a)] = a
        at += len(a) + 1
    vm.flush()
    del vm
    return total


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--stand', default=None, help='the bioS stand; none -- a text-only mix (arm A-std-text, owner 19.10)')
    ap.add_argument('--tokenizer', required=True)
    ap.add_argument('--text', nargs='*', default=[])
    ap.add_argument('--text-tokens', type=int, default=750_000_000)
    ap.add_argument('--val-tokens', type=int, default=10_000_000)
    ap.add_argument('--extra-text-tokens', type=int, default=0, help='train text after the val slice (A-std-text: 4a train + val + extra)')
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--n-eval', type=int, default=5000)
    ap.add_argument('--out', required=True)
    a = ap.parse_args(argv)
    t0 = time.time()
    log = lambda m: print(f'[{time.time() - t0:7.0f} с] {m}', flush=True)
    tok = P4Tokenizer(a.tokenizer)
    s = Stand(a.stand) if a.stand else None
    text_tr, text_val = tokenize_text(tok, a.text, a.text_tokens, a.val_tokens, extra_tokens=a.extra_text_tokens)
    log(f'текст: {len(text_tr)} документов обучения, {len(text_val)} val')
    bios, qs, rounds, evals = tokenize_bioS(tok, s, log=log, n_eval=a.n_eval) if s is not None else ([], [], {}, {})
    total = write(a.out, tok, text_tr, text_val, bios, qs, a.seed)
    for e, rows in evals.items():
        with open(os.path.join(a.out, f'eval_pairs_{e}.jsonl'), 'w') as f:
            for r in rows:
                f.write(json.dumps(r) + '\n')
    tok_of = lambda xs: int(sum(len(x[0]) if isinstance(x, tuple) else len(x) for x in xs))
    bl = np.array([len(b[0]) for b in bios])
    info = {'stand': os.path.basename(os.path.normpath(a.stand)) if a.stand else None, 'extra_text_tokens': a.extra_text_tokens, 'tokenizer': os.path.basename(a.tokenizer), 'seed': a.seed,
            'tokens_total': total, 'docs': len(text_tr) + len(bios) + len(qs),
            'text': {'docs': len(text_tr), 'tokens': tok_of(text_tr)}, 'val': {'docs': len(text_val), 'tokens': tok_of(text_val)},
            'bios': {'docs': len(bios), 'tokens': tok_of(bios), 'mean_tokens': float(bl.mean()) if len(bl) else None,
                     'p10_p90': [float(np.quantile(bl, .1)), float(np.quantile(bl, .9))] if len(bl) else None},
            'questions': {'docs': len(qs), 'tokens': tok_of(qs), 'rounds': {str(e): r for e, r in rounds.items()}},
            'by_class': {str(e): {'bios': int(sum(1 for b in bios if b[2] == e)), 'questions': int(sum(1 for q in qs if q[2] == e))}
                         for e in (s.classes() if s is not None else [])},
            'seconds': round(time.time() - t0, 1)}
    json.dump(info, open(os.path.join(a.out, 'mix.json'), 'w'), indent=1)
    log(json.dumps(info, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    sys.exit(main())
