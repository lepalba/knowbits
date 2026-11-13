"""
Phase 4a, diagnostic (в′) of 15.10 (owner): per-token losses of a run WITHOUT memory (A-std s1) and WITH memory (M-std s1) on the same held-out
documents, Δ = loss_A − loss_M (> 0: memory helps), aggregated by classes, and the NetDiff table (word -> memory gain).

Documents: FineWeb-Edu -- the first `--docs` documents of the mix's val.bin (never trained on); bioS -- a fresh rendering of the stand's own
generator, exposure number E (bio_text(k, E): the next, never trained exposure), bio-only people, `--per-class` per class E, seed 7. Each
document: EOT + its first block_size − 1 tokens. bf16 autocast, as in training; the memory reads as in training (window, rows of the run).

Position t predicts token t + 1. Axes (owner 15.10; operationalization -- the project log (not in this repository)):
  A (main)   the class of position t: index key_class of the LAST activated candidate (largest activation ≤ t; ties -- the longest n-gram),
             or `none` (no candidate at t)
  B (record) multi-label: t counts in every class among its candidates
  C          the word of token t + 1 (wordkeys.words) covered by an admitted key activated anywhere in the document: the class of the
             longest covering key, or `none`
  D (bioS)   token t + 1 in the name / a value / the template, by construction (generator parts, character offsets)
NetDiff: by the normalized word (wordkeys.normalize) of token t + 1: n, sum and mean Δ.

    python analysis/p4_token_diff.py out/p4_A_std out/p4_M_std --device cuda
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import wordkeys as wk                                                            # noqa: E402

KEY_CLASS = {-1: 'other', 0: 'bios_name', 1: 'bios_value', 2: 'bios_template', 3: 'text_entity', 4: 'text_lower'}


def load(run, device):
    from model import GPT, GPTConfig
    cfg = json.load(open(os.path.join(run, 'config.json')))
    ck = torch.load(os.path.join(run, 'ckpt.pt'), map_location='cpu')
    model = GPT(GPTConfig(**ck['model_args']))
    model.load_state_dict({k.replace('_orig_mod.', ''): v for k, v in ck['model'].items()})
    model.to(device).eval()
    rows_fn = None
    if cfg.get('mem_mode') == 'bus':
        from memory_bus import load_rows                         # phase 5a-0: bf16 or int8 rows.pt
        rows = load_rows(os.path.join(run, 'rows.pt'))
        rows_fn = lambda u: rows[u.cpu()].to(device)                             # noqa: E731
    elif cfg.get('mem_mode') == 'param':
        rows_fn = lambda u: model.memory.table[u.to(device)]                     # noqa: E731
    return model, cfg, rows_fn


def fineweb_docs(mix, n, block):
    v = np.memmap(os.path.join(mix, 'val.bin'), dtype=np.uint16, mode='r')
    ends = np.flatnonzero(v == 0)
    out, start = [], 0
    for e in ends:
        d = np.asarray(v[start:e], dtype=np.int64)
        start = e + 1
        if len(d):
            out.append({'ids': [0] + d[:block - 1].tolist()})
        if len(out) == n:
            break
    return out


def bios_docs(s, tok, per_class, block):
    from data.bios.generate import bio_parts, sample_plan
    out = []
    for e in s.classes():
        bio = s.members(e, 'bio')
        pick = np.random.default_rng(7).permutation(len(bio))[:per_class]
        for k in (int(bio[i]) for i in sorted(pick)):
            p = s.people[k]
            parts = bio_parts(p, sample_plan(np.random.default_rng([s.seed, 200, k, e])))
            text = ''.join(parts)
            kind, owner = [], []                      # per character: 0 template / 1 name / 2 value
            for part in parts:
                c = 1 if part == ' ' + p.name else 2 if part[1:] in p.values.values() and part.startswith(' ') else 0
                kind.extend([c] * len(part))
            enc = tok.tk.encode(text, add_special_tokens=False)
            span = [kind[max(b, a_e - 1)] if a_e > 0 else 0 for b, a_e in enc.offsets]
            ids = [0] + enc.ids[:block - 1]
            out.append({'ids': ids, 'part': [-1] + span[:block - 1], 'class': e, 'person': k})
    return out


@torch.no_grad()
def token_losses(model, x, device, ext=None):
    if ext is not None:
        model.memory.ext = ext
    try:
        logits, _ = model(x.to(device), x.to(device))           # targets: full logits (nanoGPT returns all positions with targets)
    finally:
        if ext is not None:
            model.memory.ext = None
    lp = F.cross_entropy(logits[:, :-1].float().transpose(1, 2), x[:, 1:].to(device), reduction='none')
    return lp.cpu()                                              # (B, T-1): loss at t predicting t+1


def axes(x, keys, key_class):
    """ per position t of one row (T,): A -- class of the last activated candidate (or None); B -- set of classes; C -- class of the
    longest admitted key covering the word of token t (index t, so C[t + 1] belongs to the prediction at t) """
    from data.phase4.loader import Keys            # noqa: F401  (keys is a Keys)
    T = x.shape[1]
    ev_row, ev_pos, ev_end = keys.events(x)
    rows, pos = ev_row[0], ev_pos[0]
    ends = ev_end[0] if ev_end is not None else torch.full_like(pos, T)
    n_of = torch.arange(rows.shape[0]) % keys.nmax + 1
    t = torch.arange(T)[:, None]
    cand = (rows >= 0)[None, :] & (pos[None, :] <= t) & (t < ends[None, :])                  # (T, E)
    cls = torch.where(rows >= 0, key_class[rows.clamp_min(0)], torch.full_like(rows, -9))
    rank = torch.where(cand, (pos * (keys.nmax + 1) + n_of)[None, :].expand(T, -1), torch.full((T, rows.shape[0]), -1))
    best = rank.argmax(1)
    has = cand.any(1)
    A = [int(cls[best[i]]) if bool(has[i]) else None for i in range(T)]
    present = {c: (cand & (cls == c)[None, :]).any(1) for c in KEY_CLASS}
    B = [{c for c in KEY_CLASS if bool(present[c][i])} for i in range(T)]
    # C: the words covered by admitted keys (every occurrence, with their slots)
    codes, slots, _ = wk.ngram_codes(x, keys.kinds, keys.lex_hash, keys.lex_id, keys.W, 0, keys.nmax, hashed=True, return_slots=True)
    w = wk.words(x, keys.kinds)
    wid = w['wid'][0]
    c = codes[0].reshape(-1)
    at = torch.searchsorted(keys.codes, c.clamp_min(0)).clamp_max(keys.n_rows - 1)
    adm = (c >= 0) & (keys.codes[at] == c)
    cover = {}                                    # word -> (n, class) of the longest covering admitted key
    sl = slots[0].reshape(-1)
    for e in torch.nonzero(adm).flatten().tolist():
        n = e % keys.nmax + 1
        j = int(sl[e])
        cls = int(key_class[int(at[e])])
        for ww in range(j - n + 1, j + 1):
            if ww not in cover or n > cover[ww][0]:
                cover[ww] = (n, cls)
    C = [cover[int(wid[t])][1] if int(wid[t]) >= 0 and int(wid[t]) in cover else None for t in range(T)]
    word_of = [int(wid[t]) for t in range(T)]
    return A, B, C, word_of, w


def agg(table, key, lA, lM):
    r = table.setdefault(key, [0, 0.0, 0.0])
    r[0] += 1
    r[1] += lA
    r[2] += lM


def finish(table):
    tot = sum(r[1] - r[2] for r in table.values())
    out = {}
    for k, (n, a, m) in sorted(table.items(), key=lambda kv: str(kv[0])):
        out[str(k)] = {'n': n, 'loss_A': a / n, 'loss_M': m / n, 'delta_mean': (a - m) / n, 'delta_sum': a - m,
                       'delta_share': (a - m) / tot if tot else float('nan')}
    return out


def name(c):
    return 'none' if c is None else KEY_CLASS.get(c, str(c))


def run_set(docs, A_model, M_model, rows_fn, keys, key_class, tok, device, ac, bios=False):
    from data.phase4.loader import localize
    tabs = {'A': {}, 'B': {}, 'C': {}, 'D': {}, 'all': {}}
    words = {}
    for d in docs:
        x = torch.tensor([d['ids']], dtype=torch.long)
        ev_row, ev_pos, ev_end = keys.events(x)
        u, loc = localize(ev_row)
        ext = (loc.to(device), ev_pos.to(device), rows_fn(u), None if ev_end is None else ev_end.to(device))
        with torch.autocast(ac, dtype=torch.bfloat16):
            la = token_losses(A_model, x, device)[0]
            lm = token_losses(M_model, x, device, ext)[0]
        Ax, Bx, Cx, word_of, w = axes(x, keys, key_class)
        ids = d['ids']
        for t in range(len(ids) - 1):
            a, m = float(la[t]), float(lm[t])
            agg(tabs['all'], 'all', a, m)
            agg(tabs['A'], name(Ax[t]), a, m)
            for c in (Bx[t] or {None}):
                agg(tabs['B'], name(c), a, m)
            agg(tabs['C'], name(Cx[t + 1]), a, m)
            if bios:
                agg(tabs['D'], {-1: 'eot', 0: 'template', 1: 'name', 2: 'value'}[d['part'][t + 1]], a, m)
            wi = word_of[t + 1]
            if wi >= 0:
                s_, e_ = int(w['w_start'][0, wi]), int(w['w_end'][0, wi])
                word = wk.normalize(tok.decode(ids[s_:e_ + 1]).strip())
                agg(words, word, a, m)
    return {k: finish(v) for k, v in tabs.items() if v}, words


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('run_a')
    ap.add_argument('run_m')
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--docs', type=int, default=512)
    ap.add_argument('--per-class', type=int, default=128)
    ap.add_argument('--out', default=None)
    a = ap.parse_args()
    from data.phase4.evaluate import stand_of
    from data.phase4.loader import Keys
    from data.phase4.tokenizer import P4Tokenizer
    root = os.environ.get('KNOWBITS_DATA_ROOT', 'data')
    A_model, cfg_a, _ = load(a.run_a, a.device)
    M_model, cfg, rows_fn = load(a.run_m, a.device)
    assert cfg_a['mix_dir'] == cfg['mix_dir'] and cfg_a['tokenizer'] == cfg['tokenizer']
    mix = os.path.join(root, cfg['mix_dir'])
    tok = P4Tokenizer(os.path.join(root, cfg['tokenizer']))
    keys = Keys(mix, index=cfg.get('mem_index', 'index_r1.npz'), window=cfg.get('mem_window', 0))
    key_class = torch.as_tensor(np.load(os.path.join(mix, cfg.get('mem_index', 'index_r1.npz')))['key_class'], dtype=torch.long)
    s = stand_of(mix)
    block = int(cfg['block_size'])
    ac = 'cuda' if a.device.startswith('cuda') else 'cpu'
    out = {'run_a': a.run_a, 'run_m': a.run_m}
    for nm, docs, bios in (('fineweb', fineweb_docs(mix, a.docs, block), False), ('bios', bios_docs(s, tok, a.per_class, block), True)):
        tabs, words = run_set(docs, A_model, M_model, rows_fn, keys, key_class, tok, a.device, ac, bios)
        out[nm] = {'docs': len(docs), **tabs}
        dest = a.out or a.run_m
        with open(os.path.join(dest, f'token_diff_netdiff_{nm}.csv'), 'w', newline='') as f:
            wr = csv.writer(f)
            wr.writerow(['word', 'n', 'loss_A', 'loss_M', 'delta_mean', 'delta_sum'])
            for word, (n, sa, sm) in sorted(words.items(), key=lambda kv: -(kv[1][1] - kv[1][2])):
                wr.writerow([word, n, f'{sa / n:.5f}', f'{sm / n:.5f}', f'{(sa - sm) / n:.5f}', f'{sa - sm:.4f}'])
        al = tabs['all']['all']
        print(f"{nm}: {len(docs)} документов, токенов {al['n']}; loss A {al['loss_A']:.4f}, M {al['loss_M']:.4f}, Δ {al['delta_mean']:+.4f}", flush=True)
        for ax in ('A', 'C', 'D'):
            for k, r in tabs.get(ax, {}).items():
                print(f"  ось {ax} {k:14s} n {r['n']:7d}  Δ средн. {r['delta_mean']:+.4f}  доля Δ {100 * r['delta_share']:6.1f} %", flush=True)
    json.dump(out, open(os.path.join(a.out or a.run_m, 'token_diff.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
