"""
Phase 4a, the PHASE4 notes (not in this repository) section 4 (owner, the project log, 11.10 10:05): PopQA closed-book -- record only, a check of the pipeline for 4b.

    data      akariasai/PopQA, test.tsv (14 267 questions; `possible_answers` -- the aliases; `s_pop` -- the popularity of the subject)
    prompt    "Q: {question} A:" after EOT; greedy, at most 16 tokens, cut at the first new line; the first token never blank (16.10)
    match     the standard of PopQA: a hit if any alias, normalized as SQuAD (lower case, no punctuation, no articles, single
              spaces), is contained in the normalized answer ("exact match" of the spec is read so -- the owner)
    report    accuracy overall and by quartile of s_pop (the quartile edges over the whole set)

    python eval/popqa.py out/<run> --tokenizer $D/phase4/tokenizer_16k.json [--limit n]
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import string
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

MAX_NEW = 16


def normalize(s):
    """ SQuAD: lower case, punctuation removed, articles removed, whitespace collapsed """
    s = s.lower()
    s = ''.join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r'\b(a|an|the)\b', ' ', s)
    return ' '.join(s.split())


def hit(answer, aliases):
    a = normalize(answer)
    return any(normalize(x) and normalize(x) in a for x in aliases)


def load(path=None):
    if path is None:
        from huggingface_hub import hf_hub_download
        path = hf_hub_download('akariasai/PopQA', 'test.tsv', repo_type='dataset')
    rows = []
    with open(path) as f:
        for r in csv.DictReader(f, delimiter='\t'):
            rows.append({'id': r['id'], 'question': r['question'], 'answers': json.loads(r['possible_answers']),
                         's_pop': int(r['s_pop'])})
    return rows


def quartiles(rows):
    pop = np.array([r['s_pop'] for r in rows])
    edges = np.quantile(pop, [0.25, 0.5, 0.75])
    return np.searchsorted(edges, pop, side='right'), edges


def generate(model, tok, prompts, device, batch_size=64, max_new=MAX_NEW):
    """ greedy continuations (strings), batched by prompt length; the decoding of eval/greedy.py (owner 16.10: the first token is never blank --
    before, answers began with a new line and were empty for 3 to 90 % of the questions by seed) """
    from eval.greedy import generate as g

    def f(x):
        logits, _ = model(x.to(device))
        return logits
    return g(f, [[tok.eot_id] + tok.encode(p) for p in prompts], tok, max_new, batch_size)


def evaluate(model, tok, rows, device, batch_size=64):
    q, _ = quartiles(rows)
    gen = generate(model, tok, [f"Q: {r['question']} A:" for r in rows], device, batch_size)
    hits = np.array([hit(g, r['answers']) for g, r in zip(gen, rows)])
    return {'n': len(rows), 'accuracy': float(hits.mean()),
            'by_quartile': {f'q{k + 1}': float(hits[q == k].mean()) if (q == k).any() else None for k in range(4)},
            'examples': [{'question': r['question'], 'answer': g, 'hit': bool(h)} for r, g, h in list(zip(rows, gen, hits))[:20]]}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('run_dir')
    ap.add_argument('--tokenizer', required=True)
    ap.add_argument('--ckpt', default='ckpt.pt')
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--data', default=None, help='a local test.tsv (else the HF hub)')
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    a = ap.parse_args(argv)
    from data.phase4.tokenizer import P4Tokenizer
    from eval.accum_check import load_model
    from eval.by_passes import write_atomic
    tok = P4Tokenizer(a.tokenizer)
    model, ck = load_model(os.path.join(a.run_dir, a.ckpt), a.device)
    rows = load(a.data)[:a.limit or None]
    res = evaluate(model, tok, rows, a.device) | {'ckpt': a.ckpt, 'at_iter': ck.get('iter_num')}
    path = os.path.join(a.run_dir, 'popqa.json')
    stored = json.load(open(path)) if os.path.exists(path) else {}
    stored[a.ckpt] = res
    write_atomic(path, stored)
    print(f"PopQA: {100 * res['accuracy']:.2f} % (n {res['n']}); по квартилям популярности "
          + ', '.join(f"{k} {100 * v:.2f}" for k, v in res['by_quartile'].items() if v is not None))
    return 0


if __name__ == '__main__':
    sys.exit(main())
