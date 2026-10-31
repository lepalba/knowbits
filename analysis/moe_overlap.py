"""
MOE-38 (owner 30.10): the fragmentation of the reader -- do the tokens of the questions and of the biographies go to the same experts?
From the router shares of the diagnosis (analysis/p4_moe_diag.py --part router: `share` by layer and position kind), per layer: the set of
experts with a share >= 5 % of the question positions (A) and of the biography positions (B), Jaccard |A ∩ B| / |A ∪ B|; the shares of
layer 0 in full. No training, no evaluation -- the json of the diagnosis only.

    python analysis/moe_overlap.py out/p4_4c_MoE_512/moe_diag_router.json [--min 0.05]      # -> <run>/moe_overlap.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys


def overlap(share_q, share_b, thr):
    a = {i for i, v in enumerate(share_q) if v >= thr}
    b = {i for i, v in enumerate(share_b) if v >= thr}
    u = a | b
    return {'question': sorted(a), 'biography': sorted(b), 'jaccard': len(a & b) / len(u) if u else None}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('router_json')
    ap.add_argument('--min', type=float, default=0.05)
    ap.add_argument('--out', default=None)
    a = ap.parse_args(argv)
    d = json.load(open(a.router_json))
    res = {'source': os.path.basename(a.router_json), 'run': d.get('run'), 'min_share': a.min, 'by_class': {}}
    for e, cell in d['by_class'].items():
        sh = cell['positions']['router']['share']
        layers = [overlap(q, b, a.min) for q, b in zip(sh['question'], sh['biography'])]
        res['by_class'][e] = {'layers': layers, 'layer0_share': {'question': sh['question'][0], 'biography': sh['biography'][0]}}
        print(f"E = {e}: Jaccard по слоям " + ' '.join(f"{x['jaccard']:.2f}" for x in layers) + f"; слой 0 — вопрос {layers[0]['question']}, биография {layers[0]['biography']}")
    json.dump(res, open(a.out or os.path.join(os.path.dirname(a.router_json), 'moe_overlap.json'), 'w'), indent=1)
    return 0


if __name__ == '__main__':
    sys.exit(main())
