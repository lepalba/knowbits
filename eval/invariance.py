"""
Query invariance of the latent memory (the STEP3 notes (not in this repository) section 3.1) on the checkpoints at ¼, ½, ¾
and the full budget of a run.

    python eval/invariance.py out/rv_M1_s1 --data $KNOWBITS_DATA_ROOT/bios/N20000_s1

Pool: the 2000 bio-only people of the fixed recall subsample (seed 7), the same people as the
address swap test. Primary: acc@1 / slot-Jaccard / cos on birth_city and work_city (biography
<-> question); birth_date (the year in the answer to `older`) and university / major / employer
(biography <-> biography) are written as a record only (owner's decision of 02.10). For a
model that reads its memory on several passes (M2) every pass is measured and the primary
one is the pass with the largest mean α over the read points; which one is written down.

Written atomically to invariance.json, one key per checkpoint file.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from data.bios.loader import BiosData                    # noqa: E402
from eval import latent_probe as lp                      # noqa: E402
from eval.by_passes import write_atomic                  # noqa: E402
from eval.knowbits import BitsEvaluator                  # noqa: E402
from model import GPT, GPTConfig                         # noqa: E402

DEFAULT_CKPTS = ('ckpt_iter7000.pt', 'ckpt_iter14000.pt', 'ckpt_iter21000.pt', 'ckpt.pt')


def load(path, device):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = GPT(GPTConfig(**ckpt['model_args']))
    model.load_state_dict({k[len('_orig_mod.'):] if k.startswith('_orig_mod.') else k: v
                           for k, v in ckpt['model'].items()})
    return model.eval().to(device), ckpt.get('iter_num')


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('run_dir')
    ap.add_argument('--data', required=True)
    ap.add_argument('--ckpts', nargs='+', default=list(DEFAULT_CKPTS))
    ap.add_argument('--persons', type=int, default=2000)
    ap.add_argument('--batch-size', type=int, default=128)
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    a = ap.parse_args(argv)

    data = BiosData(a.data)
    bio_path = os.path.join(a.data, 'bio_only.npy')
    people = np.load(bio_path).tolist() if os.path.exists(bio_path) else None
    ev = BitsEvaluator(data, population=people, subsample=a.persons)
    probe = lp.build(data, ev.subsample)

    path = os.path.join(a.run_dir, 'invariance.json')
    out = json.load(open(path)) if os.path.exists(path) else {}
    for name in a.ckpts:
        f = os.path.join(a.run_dir, name)
        if not os.path.exists(f):
            print(f"{name}: нет файла — пропуск")
            continue
        model, at = load(f, a.device)
        # phase 3.5: the oracle memory of C, C′ too -- its 'query' is the row read (acc@1 by m); step 4: the
        # index memory -- the read m_t
        assert getattr(model.memory, 'key', None) in ('latent', 'person', 'index'), \
            'not a latent-memory model'
        r = lp.invariance(model, probe, a.device, a.batch_size)
        r.update(ckpt=name, at_iter=at, n_persons=len(ev.subsample))
        out[name] = r
        write_atomic(path, out)
        p = r['primary']
        print(f"{name} (iter {at}), проход {r['pass'] + 1}: acc@1 {p['acc1']:.3f}, Jaccard "
              f"{p['jaccard']:.3f}, cos {p['cos_same']:.3f} / {p['cos_diff']:.3f}   "
              + "  ".join(f"{k} {r['by_attr'][k]['acc1']:.3f}" for k in r['by_attr']))
    return 0


if __name__ == '__main__':
    sys.exit(main())
