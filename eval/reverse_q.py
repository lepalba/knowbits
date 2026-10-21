"""
Step 4 (the INDEX notes (not in this repository) section 2): reverse questions on a checkpoint -- "Who was born in {city} on {date}?",
greedy answer, exact match of the full name (data/bios/reverse.py; record only, expectation ≈ 0 for a
checkpoint trained on forward questions only).

    python eval/reverse_q.py out/s4_Iatt_N80k_s1 --data $KNOWBITS_DATA_ROOT/bios/N80000_s1

Written atomically to reverse_q.json (one key per checkpoint) in the run directory.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from data.bios.loader import BiosData                     # noqa: E402
from data.bios.reverse import eval_people, rows_for       # noqa: E402
from eval.by_passes import write_atomic                   # noqa: E402
from eval.invariance import load                          # noqa: E402


@torch.no_grad()
def answer(model, data, rows, device, batch_size=128):
    tok = data.tok
    n_new = max(len(n) for n in data.name_ids) + 2
    prompts = [[tok.eot_id] + list(tok.encode_chunk(r['q'])) for r in rows]
    by_len = {}
    for k, p in enumerate(prompts):
        by_len.setdefault(len(p), []).append(k)
    out = [None] * len(rows)
    for _, ks in sorted(by_len.items()):
        for s in range(0, len(ks), batch_size):
            chunk = ks[s:s + batch_size]
            x = torch.tensor([prompts[k] for k in chunk], dtype=torch.long, device=device)
            w = x.shape[1]
            for _ in range(n_new):
                logits, _ = model(x)
                x = torch.cat([x, logits[:, -1, :].argmax(-1, keepdim=True)], dim=1)
            for k, g in zip(chunk, x[:, w:].tolist()):
                out[k] = tok.decode(g).split('.')[0].strip()
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('run_dir')
    ap.add_argument('--data', required=True)
    ap.add_argument('--ckpt', default='ckpt.pt')
    ap.add_argument('--persons', type=int, default=2000)
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    a = ap.parse_args(argv)
    t0 = time.time()
    model, at = load(os.path.join(a.run_dir, a.ckpt), a.device)
    data = BiosData(a.data, block_size=model.config.block_size)
    people, idx, n_sub = eval_people(a.data, a.persons)
    rows = rows_for(people, idx)
    got = answer(model, data, rows, a.device)
    hits = [g == people[r['i']].name for g, r in zip(got, rows)]
    names = {p.name for p in people}
    other = sum(g in names and not h for g, h in zip(got, hits))
    res = {'ckpt': a.ckpt, 'at_iter': at, 'n': len(rows), 'excluded_not_unique': n_sub - len(rows),
           'accuracy': sum(hits) / max(1, len(rows)), 'other_person': other / max(1, len(rows)),
           'examples': [{'q': r['q'], 'want': people[r['i']].name, 'got': g} for r, g in zip(rows[:5], got[:5])],
           'seconds': round(time.time() - t0, 1)}
    path = os.path.join(a.run_dir, 'reverse_q.json')
    stored = json.load(open(path)) if os.path.exists(path) else {}
    stored[a.ckpt] = res
    write_atomic(path, stored)
    print(f"{os.path.basename(os.path.normpath(a.run_dir))} {a.ckpt} (iter {at}): обратные вопросы — точность "
          f"{100 * res['accuracy']:.2f} % (n {res['n']}; другой человек стенда {100 * res['other_person']:.2f} %; "
          f"исключено неуникальных {res['excluded_not_unique']}) [{res['seconds']} с]")
    return 0


if __name__ == '__main__':
    sys.exit(main())
