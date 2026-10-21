"""
Step 6 (the BIOS_RU notes (not in this repository) section 4): the diagnostic of the shared space -- for a person, the hidden state at the name position in
the English and in the Russian realisation: cos same / cos other and acc@1 (the Russian state of X retrieves X's English state
among the pool). Read point: the first token after the name in the canonical prompt (template 0 of birth_date) -- there the
name's R1 keys have activated. Points of eval/diag_step3.states: block 1 of pass 1, right after the memory read, ends of passes.
Spec: BI people; EN and RU people next to them for the record (their other-language form was never trained on).

    python data/bios_ru/eval_cos.py out/s6_RU25_N80k_s1 --data $D/bios/N80000_s1_ru25 [--n 2000]

Written atomically to eval_cos.json in the run directory.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

from data.bios_ru.stand import BI, CLASS_NAMES, EN, RU, BiosRuData           # noqa: E402
from eval.accum_check import load_model                                # noqa: E402
from eval.by_passes import write_atomic                                # noqa: E402
from eval.diag_step3 import states, vec_metrics                        # noqa: E402
from data.bios.loader import FIXED                                     # noqa: E402


def prompt(d, k, language):
    sk = (d.skeletons if language == EN else d.skeletons_ru)[('birth_date', 0, True, 0)]
    name = d.name_ids[k] if language == EN else d.name_ids_ru['nom'][k]
    tail = [i for kind, ids in sk[1:] if kind == FIXED for i in ids.tolist()]
    ids = [d.eot] + name.tolist() + tail
    return ids, 1 + len(name)                      # the first token after the name


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('run_dir')
    ap.add_argument('--data', required=True)
    ap.add_argument('--ckpt', default='ckpt.pt')
    ap.add_argument('--n', type=int, default=2000)
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    a = ap.parse_args(argv)
    d = BiosRuData(a.data)
    model, ck = load_model(os.path.join(a.run_dir, a.ckpt), a.device)
    res = {'ckpt': a.ckpt, 'at_iter': ck.get('iter_num')}
    with torch.no_grad():
        for c in (BI, EN, RU):
            idx = [i for i in d.bio.tolist() if int(d.lang[i]) == c][:a.n]
            if not idx:                                # f = 0: no BI people
                continue
            se, _ = states(model, [prompt(d, k, EN) for k in idx], a.device)
            sr, _ = states(model, [prompt(d, k, RU) for k in idx], a.device)
            res[CLASS_NAMES[c]] = {p: vec_metrics(se[p], sr[p]) for p in se}
    out = os.path.join(a.run_dir, 'eval_cos.json')
    stored = json.load(open(out)) if os.path.exists(out) else {}
    stored[a.ckpt] = res
    write_atomic(out, stored)
    for c in CLASS_NAMES:
        if c not in res:
            continue
        print(f"{c}: " + '; '.join(f"{p} acc@1 {m['acc1']:.3f} cos {m['cos_same']:.3f}/{m['cos_diff']:.3f}"
                                   for p, m in res[c].items()))
    return 0


if __name__ == '__main__':
    sys.exit(main())
