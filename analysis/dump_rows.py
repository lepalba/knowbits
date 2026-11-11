"""
Phase 5b, arms M-dump-ft and M₀-dump-lowE (owner 08.11): the initial vectors of the full-name rows from a frozen dense teacher -- for every person of
the stand, the mean output of the last block (before ln_f; a looped model -- its last pass) over ALL token positions of all the person's biographies
(one pass, each biography fed alone after an EOT; the EOT and the padding are not counted); a row shared by several people -- the mean over them;
every vector scaled to the norm 3 x the expected norm of an N(0, 0.02^2) row, 3 * 0.02 * sqrt(d) (owner). Writes an npz (rows int64, vecs float16) for train_p4 --mem_init_rows.

    python analysis/dump_rows.py $KNOWBITS_OUT_ROOT/out/p4_A_std --out $KNOWBITS_DATA_ROOT/phase4/mix_4a/dump_rows_A_std_960.npz
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


def person_full_rows(keys, tok, stand, people):
    """ {person: full-name row} (evaluate.name_slots, the slot of all the words of the name) """
    from data.phase4.evaluate import name_slots
    follow = tok.encode(' was')
    out = {}
    for k in people:
        name = stand.people[int(k)].name
        n = len(name.split())
        rows = [r for (_, m), r in name_slots(keys, tok, tok.encode(' ' + name), follow).items() if m == n]
        if rows:
            out[int(k)] = int(rows[0])
    return out


def doc_sums(model, feats, seqs, device, block_size):
    """ the sum of the last block's output over the document positions of each sequence ([EOT] + document) and their counts -> ((n, d), (n,)) """
    T = min(max(len(q) for q in seqs), block_size)
    eot = seqs[0][0]
    x = torch.full((len(seqs), T), eot, dtype=torch.long)
    keep = torch.zeros(len(seqs), T, dtype=torch.bool)
    for i, q in enumerate(seqs):
        n = min(len(q), T)
        x[i, :n] = torch.tensor(q[:n])
        keep[i, 1:n] = True                       # the document's tokens; not the leading EOT, not the padding
    with torch.no_grad(), torch.autocast('cuda' if str(device).startswith('cuda') else 'cpu', dtype=torch.bfloat16):
        model(x.to(device))
    h = feats['h'].float().cpu()
    return (h * keep[..., None]).sum(1).double(), keep.sum(1)


def main(argv=None):
    from data.phase4.evaluate import stand_of
    from data.phase4.loader import Keys
    from data.phase4.tokenizer import P4Tokenizer
    from model import GPT, GPTConfig
    ap = argparse.ArgumentParser()
    ap.add_argument('run', help='the dense run: ckpt.pt and config.json')
    ap.add_argument('--out', required=True)
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    ap.add_argument('--batch', type=int, default=256)
    ap.add_argument('--norm-mult', type=float, default=3.0)
    ap.add_argument('--limit', type=int, default=0, help='tests: the first N biographies only')
    a = ap.parse_args(argv)
    root = os.environ.get('KNOWBITS_DATA_ROOT', 'data')
    cfg = json.load(open(os.path.join(a.run, 'config.json')))
    mix = os.path.join(root, cfg['mix_dir'])
    tok = P4Tokenizer(os.path.join(root, cfg['tokenizer']))
    ck = torch.load(os.path.join(a.run, 'ckpt.pt'), map_location='cpu')
    model = GPT(GPTConfig(**ck['model_args']))
    model.load_state_dict(ck['model'])
    model.to(a.device).eval()
    d = model.config.n_embd
    feats = {}
    model.transformer.h[-1].register_forward_hook(lambda m, i, o: feats.__setitem__('h', o[0] if isinstance(o, tuple) else o))
    stand = stand_of(mix)
    z = np.load(os.path.join(mix, 'docs.npz'))
    off, ln, src, person = z['offset'], z['length'], z['source'], z['person']
    tr = np.memmap(os.path.join(mix, 'train.bin'), dtype=np.uint16, mode='r')
    bios = np.nonzero(src == 1)[0]
    if a.limit:
        bios = bios[:a.limit]
    acc = torch.zeros(len(stand.people), d, dtype=torch.float64)
    cnt = torch.zeros(len(stand.people), dtype=torch.long)
    eot = tok.eot_id
    for s in range(0, len(bios), a.batch):
        js = bios[s:s + a.batch]
        seqs = [[eot] + np.asarray(tr[int(off[j]) + 1:int(off[j] + ln[j])], dtype=np.int64).tolist() for j in js]
        sums, ns = doc_sums(model, feats, seqs, a.device, model.config.block_size)
        ks = torch.as_tensor(person[js].astype(np.int64))
        acc.index_add_(0, ks, sums)
        cnt.index_add_(0, ks, ns)
    people = np.nonzero(cnt.numpy() > 0)[0]                  # people with biographies in the pass
    pr = person_full_rows(Keys(mix, index=cfg.get('mem_index', 'index_r1.npz'), window=0), tok, stand, people)
    by_row = {}
    for k, r in pr.items():
        by_row.setdefault(r, []).append(acc[k] / cnt[k])
    target = a.norm_mult * 0.02 * math.sqrt(d)
    rows = np.array(sorted(by_row), dtype=np.int64)
    vecs = torch.stack([torch.stack(by_row[r]).mean(0) for r in rows]).float()
    vecs = vecs / vecs.norm(dim=-1, keepdim=True).clamp_min(1e-12) * target
    np.savez(a.out, rows=rows, vecs=vecs.numpy().astype(np.float16))
    info = {'run': a.run, 'biographies': int(len(bios)), 'people': int(len(people)), 'rows': int(len(rows)),
            'rows_shared': int(sum(len(v) > 1 for v in by_row.values())), 'norm': target, 'positions_mean': float(cnt[cnt > 0].float().mean())}
    json.dump(info, open(a.out + '.json', 'w'), indent=1)
    print(json.dumps(info, indent=1))
    return 0


if __name__ == '__main__':
    sys.exit(main())
