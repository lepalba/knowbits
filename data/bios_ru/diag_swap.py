"""
Step 6, diagnostics of the row swap on a bioS-RU checkpoint (owner, the project log, 11.10 09:00), minutes:

(a) the read vector m_t of the memory (I-sum: the sum of the candidate rows, `e` of IndexMemory) at the FIRST position after the
    name -- EOT + name + one following word (' was'): X unswapped, X with X's name rows replaced by Y's (the map of
    eval_rows.NameRows, all name rows), and Y itself. The swap must give cos(m_X->Y, m_Y) ≈ 1. Per language (English names; Russian
    nominative names -- aliases of the same rows).
(c) the swap acts on ROW ids after the alias table, not on term ids: the rows of X's Russian name (every case) are the rows of X's
    English name (the name slots of eval_rows.NameRows); and the candidates of an evaluation forward come from the tokens (stage 1 in the module), never from the loader's
    precomputed events -- candidates_from_events is replaced by a function that raises, and the forward still runs.

    python data/bios_ru/diag_swap.py out/s6_RU25_N80k_s1 --data $D/bios/N80000_s1_ru25 [--n 500]
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

from data.bios_ru import lang                                           # noqa: E402
from data.bios_ru.eval_rows import NameRows, partners                   # noqa: E402
from data.bios_ru.stand import EN, RU, BiosRuData                       # noqa: E402
from eval.accum_check import load_model                                 # noqa: E402
from eval.by_passes import write_atomic                                 # noqa: E402


def read_vector(model, ids, at, remap=None):
    mem = model.memory
    mem.trace, mem.remap = [], remap
    try:
        model(torch.tensor([ids], device=mem.codes.device))
        tr = [t for t in mem.trace if t['it'] == 0]
    finally:
        mem.trace, mem.remap = None, None
    return tr[0]['q'][0, at].float()


def rows_of(model, ids):
    rows, _ = model.memory.candidates(torch.tensor([ids], device=model.memory.codes.device))
    return {int(r) for r in rows[0].tolist() if r >= 0}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('run_dir')
    ap.add_argument('--data', required=True)
    ap.add_argument('--ckpt', default='ckpt.pt')
    ap.add_argument('--n', type=int, default=500)
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    a = ap.parse_args(argv)
    d = BiosRuData(a.data)
    model, ck = load_model(os.path.join(a.run_dir, a.ckpt), a.device)
    mem = model.memory
    pool = [int(i) for i in d.bio.tolist()]
    xs = pool[:a.n]
    pairs = partners(d, xs, pool, 1, r1=True)
    nr = NameRows(model, d)
    follow = {EN: lambda p: list(nr.follow), RU: lambda p: list(nr.follow)}     # one following word; at the first position after
    # the name only the name's keys are active, whatever the word
    name_ids = {EN: lambda k: [int(t) for t in d.name_ids[k]], RU: lambda k: [int(t) for t in d.name_ids_ru['nom'][k]]}
    res = {'ckpt': a.ckpt, 'at_iter': ck.get('iter_num'), 'n': 0}
    cos = {EN: {'swap_vs_Y': [], 'X_vs_Y': [], 'swap_vs_X': []}, RU: {'swap_vs_Y': [], 'X_vs_Y': [], 'swap_vs_X': []}}
    alias_same, alias_cases = 0, 0
    with torch.no_grad():
        # (c) evaluation candidates never come from the loader's events
        def boom(*args, **kw):
            raise AssertionError('candidates_from_events called in an evaluation forward')
        orig = mem.candidates_from_events
        mem.candidates_from_events = boom
        try:
            for i in sorted(pairs):
                y = pairs[i]
                sx, sy = nr.slots(d.name_ids[i], True), nr.slots(d.name_ids[y], True)
                keep = [(sx[k], sy[k]) for k in sorted(sx) if k in sy]
                src = torch.tensor([[u for u, _ in keep]], dtype=torch.long)
                dst = torch.tensor([[v for _, v in keep]], dtype=torch.long)
                # (c) the rows of X's Russian name in every case are its English rows
                en_rows = set(nr.slots(d.name_ids[i], True).values())
                for case in lang.CASES:
                    ru_rows = set(nr.slots(d.name_ids_ru[case][i], True).values())
                    alias_cases += 1
                    alias_same += ru_rows == en_rows
                for language in (EN, RU):
                    px = [d.eot] + name_ids[language](i) + follow[language](d.people[i])
                    py = [d.eot] + name_ids[language](y) + follow[language](d.people[y])
                    tx, ty = len(name_ids[language](i)) + 1, len(name_ids[language](y)) + 1   # the first position after the name
                    mx, my = read_vector(model, px, tx), read_vector(model, py, ty)
                    ms = read_vector(model, px, tx, (src, dst))
                    c = lambda u, v: float(torch.nn.functional.cosine_similarity(u, v, dim=0))
                    cos[language]['swap_vs_Y'].append(c(ms, my))
                    cos[language]['X_vs_Y'].append(c(mx, my))
                    cos[language]['swap_vs_X'].append(c(ms, mx))
                res['n'] += 1
        finally:
            mem.candidates_from_events = orig
    summ = lambda v: {'mean': float(np.mean(v)), 'min': float(np.min(v)), 'p01': float(np.quantile(v, 0.01)),
                      'share_ge_0.999': float(np.mean(np.array(v) >= 0.999))}
    res['cos'] = {('en' if l == EN else 'ru'): {k: summ(v) for k, v in m.items()} for l, m in cos.items()}
    res['alias_rows_equal_share'] = alias_same / max(1, alias_cases)
    res['loader_events_used'] = False
    out = os.path.join(a.run_dir, 'diag_swap.json')
    stored = json.load(open(out)) if os.path.exists(out) else {}
    stored[a.ckpt] = res
    write_atomic(out, stored)
    for l, m in res['cos'].items():
        print(f"   {l}: cos(m после подмены, m_Y) {m['swap_vs_Y']['mean']:.4f} (мин {m['swap_vs_Y']['min']:.4f}, ≥ 0.999 у "
              f"{100 * m['swap_vs_Y']['share_ge_0.999']:.1f} %); cos(m_X, m_Y) {m['X_vs_Y']['mean']:.4f}; cos(после, m_X) "
              f"{m['swap_vs_X']['mean']:.4f}")
    print(f"   строки русского имени (все падежи) = строки английского: {100 * res['alias_rows_equal_share']:.1f} %; "
          f"события загрузчика в оценке не использованы (n = {res['n']})")
    return 0


if __name__ == '__main__':
    sys.exit(main())
