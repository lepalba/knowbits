"""
Step 5 (the INDEX notes (not in this repository) section 5): the old people after the accumulation -- checked, not assumed.

  (a) weights: every tensor of the accumulated checkpoint but the rows equals the base checkpoint's bitwise; the
      old rows (at their grown ids, by the codes) equal the base rows bitwise;
  (b) the index: how many new keys occur in the OLD documents (index_acc_s<seed>.json, `added_in_old_docs`) --
      only through them could an old document read a new row;
  (c) recall and bits on the old stand's bio-only people (all of them, the estimator of phase 0), by the base
      checkpoint and by the accumulated one, the same code; κ of the old held-out pairs is eval/compose.py on
      copies of the old sets in the new stand (`eval_pairs_old`, `eval_qa_old`), run by the chain.

    python eval/accum_check.py out/s5_acc_Isum_N80k_s1 --base out/s4_Isum_N80k_s1 \
        --old-data $D/bios/N80000_s1 --new-data $D/bios/N80000_s1_acc20k_p2

Written atomically to accum_check.json in the run directory.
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

from eval.by_passes import write_atomic                                 # noqa: E402

ROW_KEYS = ('memory.table', 'memory.keys')
INDEX_BUFS = ('memory.codes', 'memory.row_class', 'memory.n_cand_mean')


def strip(sd):
    return {k[len('_orig_mod.'):] if k.startswith('_orig_mod.') else k: v for k, v in sd.items()}


def compare_weights(base_sd, acc_sd, touched_codes=None):
    """ -> {'rest_equal', 'rest_differ': [names], 'old_rows_equal', 'old_rows': n, 'new_rows': n, 'old_rows_changed': n, ...};
    with `touched_codes` (the old keys that occur in the new documents -- the only rows that can get a gradient) also
    'old_rows_changed_untouched': changed old rows outside them -- must be 0, else the implementation leaks (owner, 10.10) """
    base_sd, acc_sd = strip(base_sd), strip(acc_sd)
    bc, ac = base_sd['memory.codes'].cpu().numpy(), acc_sd['memory.codes'].cpu().numpy()
    pos = np.searchsorted(ac, bc)
    assert (pos < len(ac)).all() and (ac[pos] == bc).all(), 'the grown index does not contain the base index'
    differ = sorted(k for k in base_sd if k not in ROW_KEYS + INDEX_BUFS
                    and not torch.equal(base_sd[k].cpu(), acc_sd[k].cpu()))
    extra = sorted(set(acc_sd) ^ set(base_sd))
    changed = torch.zeros(len(bc), dtype=torch.bool)
    for k in ROW_KEYS:
        if k in base_sd:
            changed |= (base_sd[k].cpu() != acc_sd[k].cpu()[torch.as_tensor(pos)]).any(-1)
    b, a = base_sd['memory.table'].cpu().float(), acc_sd['memory.table'].cpu().float()[torch.as_tensor(pos)]
    rel = ((a - b).norm(dim=-1) / b.norm(dim=-1).clamp_min(1e-12))[changed]
    return {'rest_equal': not differ and not extra, 'rest_differ': differ + extra, 'old_rows_equal': not bool(changed.any()),
            'old_rows': int(len(bc)), 'new_rows': int(len(ac) - len(bc)), 'old_rows_changed': int(changed.sum()),
            'old_rows_changed_rel_norm_median': float(rel.median()) if len(rel) else 0.0,
            'old_rows_changed_untouched': None if touched_codes is None else
            int((changed.numpy() & ~np.isin(bc, np.asarray(touched_codes))).sum()),
            'old_rows_touched': None if touched_codes is None else int(np.isin(bc, np.asarray(touched_codes)).sum())}


def load_model(path, device):
    from model import GPT, GPTConfig
    ck = torch.load(path, map_location='cpu', weights_only=False)
    m = GPT(GPTConfig(**ck['model_args']))
    m.load_state_dict(strip(ck['model']))
    return m.eval().to(device), ck


def bits_full(model, data, device):
    from eval.knowbits import BitsEvaluator
    pop = np.load(os.path.join(data.dir, 'bio_only.npy')).tolist()
    ev = BitsEvaluator(data, device=device, population=pop)
    rep = ev.evaluate(model, indices=pop)
    return {'n_persons': rep['n_persons'], 'acc_by_attr': rep['acc_by_attr'], 'acc_all': rep['acc_all'],
            'recall': min(rep['acc_by_attr'].values()),
            'recall_mean': sum(rep['acc_by_attr'].values()) / len(rep['acc_by_attr']),
            'bits_per_person': rep['bits_per_person']}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('run_dir')
    ap.add_argument('--base', required=True)
    ap.add_argument('--old-data', required=True)
    ap.add_argument('--new-data', required=True)
    ap.add_argument('--index', default='index_acc_s1.json')
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    a = ap.parse_args(argv)
    from data.bios.loader import BiosData
    acc, ck_acc = load_model(os.path.join(a.run_dir, 'ckpt.pt'), a.device)
    base, ck_base = load_model(os.path.join(a.base, 'ckpt.pt'), a.device)
    out = {'run': os.path.basename(os.path.normpath(a.run_dir)), 'base': os.path.basename(os.path.normpath(a.base)),
           'at_iter': ck_acc.get('iter_num'), 'base_iter': ck_base.get('iter_num')}
    new_df = os.path.join(a.new_data, os.path.splitext(a.index)[0] + '_df.npz')
    touched = np.load(new_df)['codes'] if os.path.exists(new_df) else None
    out['weights'] = compare_weights(ck_base['model'], ck_acc['model'], touched)
    meta = json.load(open(os.path.join(a.new_data, a.index)))
    out['added_in_old_docs'] = meta['added_in_old_docs']
    old = BiosData(a.old_data)
    with torch.no_grad():
        out['old_recall_base'] = bits_full(base, old, a.device)
        out['old_recall_acc'] = bits_full(acc, old, a.device)
    write_atomic(os.path.join(a.run_dir, 'accum_check.json'), out)
    w, rb, ra = out['weights'], out['old_recall_base'], out['old_recall_acc']
    old_s = '=' if w['old_rows_equal'] else (f"≠ у {w['old_rows_changed']:,} (медиана ‖Δ‖/‖v‖ "
                                             f"{w['old_rows_changed_rel_norm_median']:.3f})")
    print(f"веса: прочее побитово {'=' if w['rest_equal'] else '≠ ' + ', '.join(w['rest_differ'][:5])}; "
          f"старые строки ({w['old_rows']:,}) {old_s}; изменённых вне тронутых новыми документами "
          f"{w['old_rows_changed_untouched']} (тронуто {w['old_rows_touched']}); новых строк {w['new_rows']:,}; "
          f"новых ключей в старых документах {out['added_in_old_docs']['count']}")
    print(f"старые bio-only ({ra['n_persons']:,}): recall худший / средний — база {100 * rb['recall']:.2f} / "
          f"{100 * rb['recall_mean']:.2f}, после накопления {100 * ra['recall']:.2f} / {100 * ra['recall_mean']:.2f}; "
          f"бит/чел {rb['bits_per_person']:.2f} -> {ra['bits_per_person']:.2f}")
    return 0


if __name__ == '__main__':
    sys.exit(main())
