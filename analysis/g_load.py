"""
The load of the name rows and κ by it (owner 05.11): G-std (keys R0 in the Engram form, hashed) against M-std s1 (the R1 index) as the control,
evaluation only. For every bio-only person of a class, over the person's key rows (G: the rows of every BPE n-gram inside the name,
evaluate.engram_slots; M: the rows of the admitted R1 keys of the name, evaluate.name_slots):
    (а) other people of the stand whose names contain the same n-gram (G: the same 64-bit code) / the same R1 key (M: the same row);
    (б) G only: foreign n-grams in the same rows -- distinct codes of the training stream other than the person's own, summed over the rows;
        the share of the rows with at least one (M: 0 by construction -- a row of R1 is one key);
    (в) text documents (docs.npz source 0) with the same n-gram, summed over the rows (M: df_text of the rows, index_r1.npz).
κ by load: the same 5 000 pairs of eval_pairs_<E>.jsonl re-evaluated with the greedy of eval/compose.evaluate and the person's choice of
compose.person_choice; the load of a pair is the larger of its two people's; bins at the 25 / 50 / 75 % quantiles of the pairs' loads (equal
loads in one bin: a pair is in bin b when its load is <= the b-th edge). Writes <run>/g_load.json.

    python analysis/g_load.py --g $KNOWBITS_OUT_ROOT/out/p4_G_std --m $KNOWBITS_OUT_ROOT/out/p4_M_std [--classes 100,300] [--part loads,pairs]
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

from analysis.p3_gate import kappa                                               # noqa: E402

LOADS_G = ('a', 'b', 'c')
LOADS_M = ('a', 'c')


def mem_available_gb():
    try:
        for l in open('/proc/meminfo'):
            if l.startswith('MemAvailable:'):
                return int(l.split()[1]) / 2 ** 20
    except OSError:
        pass
    return None


# --- the person's key rows ----------------------------------------------------------------------------------------------------------------
def name_ngrams_g(keys, tok, names):
    """ [[(code, row), ...] per person]: every BPE n-gram inside ' ' + name (as evaluate.engram_slots), its 64-bit code and row """
    out = []
    for nm in names:
        ids = [int(t) for t in tok.encode(' ' + nm)]
        codes, ok = keys.codes_of(torch.tensor([[tok.eot_id] + ids]))
        c, o = codes[0], ok[0]
        lst = []
        for e in range(len(ids)):
            for n in range(1, keys.nmax + 1):
                if e - n + 1 >= 0 and bool(o[e + 1, n - 1]):
                    code = int(c[e + 1, n - 1])
                    lst.append((code, code % keys.n_rows + keys.offset))
        out.append(lst)
    return out


def load_a(groups, targets=None):
    """ groups: [[key, ...] per person] -> (а) per person of `targets` (default all; others 0): distinct OTHER people sharing a key """
    by_key = {}
    for p, ks in enumerate(groups):
        for k in set(ks):
            by_key.setdefault(k, []).append(p)
    by_key = {k: np.array(v, dtype=np.int64) for k, v in by_key.items()}
    out = np.zeros(len(groups), dtype=np.int64)
    for p in (range(len(groups)) if targets is None else targets):
        ks = set(groups[p])
        if ks:
            u = np.unique(np.concatenate([by_key[k] for k in ks]))
            out[p] = len(u) - int(np.isin(p, u))
    return out


# --- one pass over the training stream (G) -------------------------------------------------------------------------------------------------
def doc_chunks(offsets, n_tokens, chunk):
    """ [(start, end)) chunks of the stream that begin at a document's start (its EOT): no n-gram crosses a chunk boundary """
    cuts = [0]
    while cuts[-1] + chunk < n_tokens:
        i = int(np.searchsorted(offsets, cuts[-1] + chunk, side='right')) - 1
        if offsets[i] <= cuts[-1]:
            break
        cuts.append(int(offsets[i]))
    cuts.append(n_tokens)
    return list(zip(cuts[:-1], cuts[1:]))


def stream_counts(stream, offsets, sources, keys, target_rows, chunk=1 << 24, guard_gb=8.0, log=print):
    """ over the stream (uint16 tokens; documents at `offsets`, `sources`: 0 text): for the n-grams whose row is in target_rows (bool mask)
    -> (pairs: unique (row, code) int64 (K, 2); text: (row, code, n_text_docs) (K', 3)) """
    pair_parts, text_parts = [], []
    n_tok = len(stream)
    for ci, (s, e) in enumerate(doc_chunks(offsets, n_tok, chunk)):
        av = mem_available_gb()
        if av is not None and av < guard_gb:
            raise SystemExit(f'MemAvailable {av:.1f} GB < {guard_gb} -- stopped (the guard of the run beside)')
        x = torch.as_tensor(np.asarray(stream[s:e], dtype=np.int64))[None]
        codes, ok = keys.codes_of(x)
        codes, ok = codes[0].numpy(), ok[0].numpy()
        rows = np.remainder(codes, keys.n_rows) + keys.offset
        sel = ok & target_rows[rows]
        t, n = np.nonzero(sel)
        r, c = rows[t, n], codes[t, n]
        pos = t + s
        d = np.searchsorted(offsets, pos, side='right') - 1
        pr = np.unique(np.stack([r, c], 1), axis=0)
        pair_parts.append(pr)
        tx = sources[d] == 0
        if tx.any():
            u = np.unique(np.stack([r[tx], c[tx], d[tx]], 1), axis=0)
            rc, cnt = np.unique(u[:, :2], axis=0, return_counts=True)
            text_parts.append(np.concatenate([rc, cnt[:, None]], 1))
        if ci % 8 == 0:
            log(f'  поток: {e / n_tok:.1%} ({ci + 1} частей), отобрано позиций {len(t):,}')
    pairs = np.unique(np.concatenate(pair_parts), axis=0) if pair_parts else np.zeros((0, 2), np.int64)
    if text_parts:
        tp = np.concatenate(text_parts)
        rc, inv = np.unique(tp[:, :2], axis=0, return_inverse=True)
        text = np.concatenate([rc, np.bincount(inv.ravel(), weights=tp[:, 2]).astype(np.int64)[:, None]], 1)
    else:
        text = np.zeros((0, 3), np.int64)
    return pairs, text


def loads_from_stream(person_ngrams, pairs, text):
    """ (б), (в) per person and the share of rows with a foreign code: person_ngrams [[(code, row)]], pairs unique (row, code), text
    (row, code, docs) """
    by_row = {}
    for r, c in pairs.tolist():
        by_row.setdefault(r, set()).add(c)
    tdocs = {(r, c): k for r, c, k in text.tolist()}
    b = np.zeros(len(person_ngrams), dtype=np.int64)
    cc = np.zeros(len(person_ngrams), dtype=np.int64)
    rows_total = rows_foreign = 0
    for p, lst in enumerate(person_ngrams):
        for code, row in lst:
            f = len(by_row.get(row, set()) - {code})
            b[p] += f
            cc[p] += tdocs.get((row, code), 0)
            rows_total += 1
            rows_foreign += f > 0
    return b, cc, rows_foreign / max(rows_total, 1), rows_total


# --- κ by bins -----------------------------------------------------------------------------------------------------------------------------
def bins_of(values):
    edges = np.quantile(values, [0.25, 0.5, 0.75])
    return np.searchsorted(edges, values, side='left'), edges


def kappa_by_bins(ok, pair_load):
    b, edges = bins_of(pair_load)
    out = {'edges': [float(x) for x in edges], 'bins': []}
    for k in range(4):
        m = b == k
        n = int(m.sum())
        out['bins'].append({'n': n, 'kappa': kappa(float(ok[m].mean())) if n else None,
                            'load_min': float(pair_load[m].min()) if n else None, 'load_max': float(pair_load[m].max()) if n else None})
    return out


# --- the re-evaluation of the pairs --------------------------------------------------------------------------------------------------------
def setup(run, device):
    """ the model of a run with its own keys (G: EngramKeys; M: the R1 index), as train_p4.Eval; the rows through mmap """
    from data.phase4.engram import EngramKeys
    from data.phase4.evaluate import stand_of
    from data.phase4.loader import Keys, localize
    from data.phase4.tokenizer import P4Tokenizer
    from model import GPT, GPTConfig
    root = os.environ.get('KNOWBITS_DATA_ROOT', 'data')
    cfg = json.load(open(os.path.join(run, 'config.json')))
    mix = os.path.join(root, cfg['mix_dir'])
    tok = P4Tokenizer(os.path.join(root, cfg['tokenizer']))
    ck = torch.load(os.path.join(run, 'ckpt.pt'), map_location='cpu')
    model = GPT(GPTConfig(**ck['model_args']))
    model.load_state_dict({k.replace('_orig_mod.', ''): v for k, v in ck['model'].items()})
    model.to(device).eval()
    rows = torch.load(os.path.join(run, 'rows.pt'), map_location='cpu', mmap=True)['rows']
    if cfg.get('mem_keys') == 'engram':
        keys = EngramKeys(cfg['mem_rows'], seed=cfg['mem_seed'])
    else:
        keys = Keys(mix, index=cfg.get('mem_index') or 'index_r1.npz', window=cfg.get('mem_window', 0), alias=cfg.get('mem_alias') or '')

    class Eval(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.config = model.config

        def forward(self, x, targets=None, loop_iters=None):
            ev_row, ev_pos, ev_end = keys.events(x.cpu())
            u, loc = localize(ev_row)
            model.memory.ext = (loc.to(device), ev_pos.to(device), rows[u.cpu()].to(device), None if ev_end is None else ev_end.to(device))
            try:
                return model(x, targets, loop_iters=loop_iters)
            finally:
                model.memory.ext = None
    return Eval(), cfg, mix, tok, stand_of(mix), keys


def pair_outcomes(model_eval, pairs, tok, device, batch_size=32):
    """ per pair: the right person chosen (bool) -- the loop of eval/compose.evaluate """
    from eval.compose import person_choice, split_answer
    from eval.generate import greedy
    budget = int(max(len(tok.encode_chunk(r['a'])) for r in pairs) * 1.5)
    prompts = [[tok.eot_id] + tok.encode_chunk(r['q']) for r in pairs]
    with torch.no_grad():
        outs, _ = greedy(model_eval, prompts, tok, budget, device, batch_size, None)
    ok = []
    for r, out in zip(pairs, outs):
        _, want = split_answer(r['a'])
        _, got = split_answer(tok.decode(out))
        ok.append(bool(person_choice(r['type'], got, want)))
    return np.array(ok)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--g', required=True)
    ap.add_argument('--m', required=True)
    ap.add_argument('--classes', default='100,300')
    ap.add_argument('--pairs', type=int, default=5000)
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    ap.add_argument('--threads', type=int, default=4)
    ap.add_argument('--chunk', type=int, default=1 << 24)
    a = ap.parse_args(argv)
    torch.set_num_threads(a.threads)
    classes = [int(e) for e in a.classes.split(',')]
    from data.phase4.evaluate import name_slots
    result = {}
    for arm, run in (('G', a.g), ('M', a.m)):
        model_eval, cfg, mix, tok, s, keys = setup(run, a.device)
        names = [p.name for p in s.people]
        if arm == 'G':
            ng = name_ngrams_g(keys, tok, names)
            targets = np.concatenate([s.members(e, 'bio') for e in classes])
            la = load_a([[c for c, _ in lst] for lst in ng], targets)
            mask = np.zeros(keys.n_rows + keys.offset, dtype=bool)
            for p in targets:
                for _, r in ng[p]:
                    mask[r] = True
            z = np.load(os.path.join(mix, 'docs.npz'))
            stream = np.memmap(os.path.join(mix, 'train.bin'), dtype=np.uint16, mode='r')
            print(f'G: строк bio-only людей классов {classes}: {int(mask.sum()):,}', flush=True)
            pairs_rc, text = stream_counts(stream, z['offset'], z['source'], keys, mask, chunk=a.chunk)
            lb_t, lc_t, share, n_rows_t = loads_from_stream([ng[p] for p in targets], pairs_rc, text)
            lb = np.zeros(len(names), np.int64); lc = np.zeros(len(names), np.int64)
            lb[targets], lc[targets] = lb_t, lc_t
            loads = {'a': la, 'b': lb, 'c': lc}
            extra = {'rows_of_targets': n_rows_t, 'share_rows_with_foreign': share, 'distinct_codes_in_target_rows': int(len(pairs_rc))}
            print(f'G: доля строк с чужим кодом {share:.3%} из {n_rows_t:,}', flush=True)
        else:
            follow = tok.encode(' was')
            ns = [name_slots(keys, tok, tok.encode(' ' + nm), follow) for nm in names]
            la = load_a([list(d.values()) for d in ns], np.concatenate([s.members(e, 'bio') for e in classes]))
            df_text = np.load(os.path.join(mix, cfg.get('mem_index') or 'index_r1.npz'))['df_text']
            lc = np.array([int(sum(df_text[r] for r in d.values())) for d in ns], dtype=np.int64)
            loads = {'a': la, 'c': lc}
            extra = {'b': 'по построению 0 (строка R1 — один ключ)'}
        ref = json.load(open(os.path.join(run, 'result.json')))
        out = {'run': os.path.basename(os.path.normpath(run)), 'extra': extra, 'by_class': {}}
        for e in classes:
            rows = [json.loads(x) for x in open(os.path.join(mix, f'eval_pairs_{e}.jsonl'))][:a.pairs]
            ok = pair_outcomes(model_eval, rows, tok, a.device)
            i = np.array([r['i'] for r in rows]); j = np.array([r['j'] for r in rows])
            cell = {'n': len(rows), 'kappa': kappa(float(ok.mean())), 'result_json': ref['by_class'][str(e)]['kappa'], 'loads': {}}
            bins = {}
            for k, v in loads.items():
                pl = np.maximum(v[i], v[j])
                cell['loads'][k] = kappa_by_bins(ok, pl)
                bins[k] = bins_of(pl)[0]
                cell['loads'][k]['person_quantiles'] = [float(x) for x in np.quantile(v[s.members(e, 'bio')], [0, .25, .5, .75, 1])]
            low = np.all([bins[k] == 0 for k in bins], axis=0)
            cell['min_all'] = {'n': int(low.sum()), 'kappa': kappa(float(ok[low].mean())) if low.any() else None}
            out['by_class'][str(e)] = cell
            print(f'{arm} E = {e}: κ {100 * cell["kappa"]:.2f} (result.json {100 * cell["result_json"]:.2f}); '
                  + '; '.join(f'({k}) ' + ' / '.join('—' if b["kappa"] is None else f'{100 * b["kappa"]:.1f}' for b in cell['loads'][k]['bins'])
                              for k in cell['loads'])
                  + f'; минимум по всем — n {cell["min_all"]["n"]}, κ ' + ('—' if cell['min_all']['kappa'] is None else f'{100 * cell["min_all"]["kappa"]:.1f}'),
                  flush=True)
        json.dump(out, open(os.path.join(run, 'g_load.json'), 'w'), ensure_ascii=False, indent=1)
        result[arm] = out
        del model_eval
        if a.device == 'cuda':
            torch.cuda.empty_cache()
    return 0


if __name__ == '__main__':
    sys.exit(main())
