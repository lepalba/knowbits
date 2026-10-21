"""
Phase 4a, PopQA of the std arms by seed (owner 16.10): the PopQA run of train_p4 again (eval/popqa: "Q: … A:" after EOT, greedy 16 tokens, cut at
the first new line or EOT), with the raw continuations kept -> hits (must equal result.json), the length of the answer in tokens, the share of
empty answers (new line or EOT first), the share cut by the 16-token limit (no new line / EOT within 16), the first token of empty answers.
The memory reads as in training (window, rows of rows.pt).

    python analysis/p4_popqa_format.py out/p4_M_std out/p4_M_std_s2 out/p4_M_std_s3 --device cuda

`--fixed` (owner 16.10): the repaired decoding of eval/greedy.py -- the first new token never blank (new lines, spaces, EOT masked at the
first step) -> popqa_fixed.json (accuracy overall and by quartile of s_pop; the shares as above).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from analysis.p4_token_diff import load                                          # noqa: E402
from eval import popqa                                                           # noqa: E402


@torch.no_grad()
def raw_generate(f, tok, prompts, device, batch_size=64, max_new=popqa.MAX_NEW, ban=None):
    """ ban -- token ids masked at the first step (the repaired decoding, eval/greedy.blank_ids) """
    out = [None] * len(prompts)
    enc = [[tok.eot_id] + tok.encode(p) for p in prompts]
    by_len = {}
    for i, e in enumerate(enc):
        by_len.setdefault(len(e), []).append(i)
    for _, idx in sorted(by_len.items()):
        for s in range(0, len(idx), batch_size):
            ch = idx[s:s + batch_size]
            x = torch.tensor([enc[i] for i in ch], dtype=torch.long)
            w = x.shape[1]
            for t in range(max_new):
                last = f(x)[:, -1, :len(tok.vocab)].float().cpu()
                if t == 0 and ban is not None:
                    last[:, ban] = float('-inf')
                x = torch.cat([x, last.argmax(-1, keepdim=True)], 1)
            for i, row in zip(ch, x[:, w:].tolist()):
                out[i] = row
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('runs', nargs='+')
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--data', default=None)
    ap.add_argument('--fixed', action='store_true', help='the repaired decoding (eval/greedy.py) -> popqa_fixed.json')
    a = ap.parse_args()
    from eval.greedy import blank_ids
    from data.phase4.loader import Keys, localize
    from data.phase4.tokenizer import P4Tokenizer
    rows = popqa.load(a.data)
    root = os.environ.get('KNOWBITS_DATA_ROOT', 'data')
    ac = 'cuda' if a.device.startswith('cuda') else 'cpu'
    for run in a.runs:
        model, cfg, rows_fn = load(run, a.device)
        mix = os.path.join(root, cfg['mix_dir'])
        tok = P4Tokenizer(os.path.join(root, cfg['tokenizer']))
        keys = Keys(mix, index=cfg.get('mem_index', 'index_r1.npz'), window=cfg.get('mem_window', 0)) if rows_fn is not None else None

        def f(x):
            if keys is not None:
                ev_row, ev_pos, ev_end = keys.events(x)
                u, loc = localize(ev_row)
                model.memory.ext = (loc.to(a.device), ev_pos.to(a.device), rows_fn(u), None if ev_end is None else ev_end.to(a.device))
            try:
                with torch.autocast(ac, dtype=torch.bfloat16):
                    logits, _ = model(x.to(a.device))
            finally:
                if keys is not None:
                    model.memory.ext = None
            return logits
        gen = raw_generate(f, tok, [f"Q: {r['question']} A:" for r in rows], a.device,
                           ban=torch.tensor(blank_ids(tok)) if a.fixed else None)
        nl = set(i for i, v in enumerate(tok.vocab) if '\n' in v) | {tok.eot_id}
        lens, empty, cut, first = [], 0, 0, Counter()
        hits = []
        for r, g in zip(rows, gen):
            k = next((j for j, t in enumerate(g) if t in nl), None)
            ans = tok.decode(g).split('\n')[0].split('<|endoftext|>')[0]
            hits.append(popqa.hit(ans, r['answers']))
            if k is None:
                cut += 1
                lens.append(len(g))
            else:
                lens.append(k)
                if k == 0 or not ans.strip():
                    empty += 1
                    first[repr(tok.vocab[g[0]])] += 1
        n = len(rows)
        res = {'run': run, 'n': n, 'hits': int(sum(hits)), 'accuracy': float(np.mean(hits)), 'empty_share': empty / n, 'cut_share': cut / n,
               'len_tokens': {'mean': float(np.mean(lens)), 'median': float(np.median(lens)),
                              'hist': {str(k): int(v) for k, v in sorted(Counter(lens).items())}},
               'empty_first_token': dict(first.most_common(5)),
               'stored': json.load(open(os.path.join(run, 'result.json'))).get('popqa', {}).get('accuracy'), 'fixed': a.fixed}
        q, _ = popqa.quartiles(rows)
        h = np.array(hits)
        res['by_quartile'] = {f'q{k + 1}': float(h[q == k].mean()) if (q == k).any() else None for k in range(4)}
        json.dump(res | {'answers': [tok.decode(g) for g in gen]},
                  open(os.path.join(run, 'popqa_fixed.json' if a.fixed else 'popqa_format.json'), 'w'), indent=1)
        stored = '—' if res['stored'] is None or a.fixed else f"{100 * res['stored']:.2f} %"
        print(f"{os.path.basename(run)}: попаданий {res['hits']} из {n} ({100 * res['accuracy']:.2f} %; в result.json {stored}); "
              f"пустых {100 * res['empty_share']:.1f} %, обрезанных лимитом 16 {100 * res['cut_share']:.1f} %; длина ответа средн. "
              f"{res['len_tokens']['mean']:.1f} мед. {res['len_tokens']['median']:.0f}; первый токен пустых {res['empty_first_token']}", flush=True)
        del model


if __name__ == '__main__':
    main()
