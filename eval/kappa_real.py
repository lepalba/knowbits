"""
κ-real (phase 4b, the PHASE4B notes (not in this repository) section 3): pairwise discrimination of single facts by likelihood. A NEW file -- the κ of bioS
(eval/compose.py) is not touched.

For attribute a and a bucket of entities: pairs (X, Y) from the bucket whose values of a differ (Y's value is not among X's values --
multi-valued attributes, owner 15.10); the query is a question about X (evaluation templates, never the training QA templates); the model
scores the summed log-probability of the value tokens under teacher forcing, log P(v_X | q_X) and log P(v_Y | q_X). Correct when the first
is larger; a tie counts one half. κ-real = 2·acc − 1 (as κ). The mean log-probability per token -- a record beside it.
κ-real@k (owner 16.10, the main measure): the pairwise choice has a ceiling (A-std at E = 10: 89 against recall 35) -- the value of X
against 63 distractors by frequency, chance-corrected (kappa_real_k). The greedy extraction -- eval/greedy.py.

The model enters as `logits_fn(x) -> logits` on a (B, T) long tensor -- with a memory the caller computes the events of x inside it.
"""

from __future__ import annotations

import numpy as np
import torch


def sample_pairs(entities, values, n, seed=1):
    """ entities: ids of one bucket; values: id -> list of values (values[i][0] -- the scored value). -> up to n pairs (x, y), x != y,
    values[y][0] not in values[x]; deterministic in seed. Entities without a value are skipped. """
    ents = [e for e in entities if values.get(e)]
    if len(ents) < 2:
        return []
    rng = np.random.default_rng(seed)
    out, tries = [], 0
    while len(out) < n and tries < 50 * n:
        tries += 1
        x, y = (ents[int(i)] for i in rng.integers(len(ents), size=2))
        if x == y or values[y][0] in values[x]:
            continue
        out.append((x, y))
    return out


@torch.no_grad()
def continuation_logprob(logits_fn, prompts, conts, device='cpu', batch_size=64, pad_id=0):
    """ sum of log P(cont | prompt) under teacher forcing, for every (prompt, cont) pair of token-id lists """
    out = [0.0] * len(prompts)
    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]) + len(conts[i]))
    for b in range(0, len(order), batch_size):
        idx = order[b:b + batch_size]
        seqs = [list(prompts[i]) + list(conts[i]) for i in idx]
        T = max(len(s) for s in seqs)
        x = torch.full((len(idx), T), pad_id, dtype=torch.long)
        for r, s in enumerate(seqs):
            x[r, :len(s)] = torch.tensor(s, dtype=torch.long)
        lp = torch.log_softmax(logits_fn(x.to(device)).float(), -1).cpu()
        for r, i in enumerate(idx):
            p, c = len(prompts[i]), len(conts[i])
            pos = torch.arange(p - 1, p + c - 1)
            out[i] = float(lp[r, pos, torch.tensor(conts[i], dtype=torch.long)].sum())
    return out


def kappa_real(logits_fn, pairs, prompt_of, value_ids, device='cpu', batch_size=64):
    """ pairs (x, y); prompt_of(x) -> token ids of the question about x (up to the value); value_ids(e) -> token ids of e's scored value.
    The verdict -- by the summed log-probability (owner 15.10); the mean per token -- a record, with the number of pairs whose verdicts
    differ between the two. -> {'n', 'acc', 'kappa', 'ties', 'acc_mean', 'kappa_mean', 'disagree'} """
    if not pairs:
        nan = float('nan')
        return {'n': 0, 'acc': nan, 'kappa': nan, 'ties': 0, 'acc_mean': nan, 'kappa_mean': nan, 'disagree': 0}
    prompts = [prompt_of(x) for x, _ in pairs]
    vx = [value_ids(x) for x, _ in pairs]
    vy = [value_ids(y) for _, y in pairs]
    lx = continuation_logprob(logits_fn, prompts, vx, device, batch_size)
    ly = continuation_logprob(logits_fn, prompts, vy, device, batch_size)
    win = np.array([1.0 if a > b else 0.5 if a == b else 0.0 for a, b in zip(lx, ly)])
    mx = [a / len(c) for a, c in zip(lx, vx)]
    my = [b / len(c) for b, c in zip(ly, vy)]
    win_m = np.array([1.0 if a > b else 0.5 if a == b else 0.0 for a, b in zip(mx, my)])
    acc, acc_m = float(win.mean()), float(win_m.mean())
    return {'n': len(pairs), 'acc': acc, 'kappa': 2 * acc - 1, 'ties': int((win == 0.5).sum()),
            'acc_mean': acc_m, 'kappa_mean': 2 * acc_m - 1, 'disagree': int((win != win_m).sum())}


# ---------------------------------------------------------------- κ-real@K (owner 16.10: the pairwise measure has a ceiling -- error of §3)

def sample_queries(entities, values, n, seed=1):
    """ up to n distinct entities with a value, without replacement, deterministic in seed """
    ents = sorted(e for e in entities if values.get(e))
    if len(ents) <= n:
        return ents
    idx = np.random.default_rng([seed, 64]).choice(len(ents), size=n, replace=False)
    return [ents[int(i)] for i in sorted(idx)]


def value_pool(scored):
    """ scored {entity: scored value} -> (pool of distinct values, their frequencies over the entities) """
    from collections import Counter
    c = Counter(v for v in scored.values() if v is not None)
    pool = sorted(c)
    return pool, np.array([c[v] for v in pool], dtype=np.float64)


def kappa_real_k(logits_fn, queries, prompt_of, ids_of_value, value_of, own_values, pool, freq, k=64, seed=1, device='cpu',
                 batch_size=64, per_query=False):
    """ κ-real@k: the scored value of X against k − 1 distractors -- distinct values of the attribute's pool (value_pool) drawn with probability
    ∝ frequency without replacement, every value of X (own_values) excluded; correct when the value of X has the largest summed log-probability (a tie at the top -- 1 / the number tied); κ = (acc − c) /
    (1 − c), c = the mean of 1 / (candidates of the query) -- 1/k when the pool is long enough. Per token -- a record (acc_mean, kappa_mean,
    disagree: queries whose top-1 differs between the two). -> {'n', 'acc', 'kappa', 'chance', 'ties', 'acc_mean', 'kappa_mean', 'disagree',
    'rank_median', 'cands_min', 'skipped'} -- a query without any other value in the pool is skipped (counted) """
    nan = float('nan')
    empty = {'n': 0, 'acc': nan, 'kappa': nan, 'chance': nan, 'ties': 0, 'acc_mean': nan, 'kappa_mean': nan, 'disagree': 0,
             'rank_median': nan, 'cands_min': 0, 'skipped': len(queries)}
    if per_query:
        empty = empty | {'queries': [], 'wins': [], 'cands': []}
    if not queries:
        return empty
    rng = np.random.default_rng([seed, k])
    ix = {v: i for i, v in enumerate(pool)}
    prompts, conts, owner = [], [], []
    ncand, skipped, used = [], 0, []
    for q, x in enumerate(queries):
        p = freq.copy()
        for v in own_values(x):
            if v in ix:
                p[ix[v]] = 0.0
        m = int(min(k - 1, (p > 0).sum()))
        if m == 0:                                         # no value besides X's: the query cannot discriminate -- skipped (record)
            skipped += 1
            continue
        ds = [pool[int(i)] for i in rng.choice(len(pool), size=m, replace=False, p=p / p.sum())]
        cands = [value_of(x)] + ds
        ncand.append(len(cands))
        used.append(x)
        pr = prompt_of(x)
        for v in cands:
            prompts.append(pr)
            conts.append(ids_of_value(v))
            owner.append(q)
    if not ncand:
        return empty
    lp = continuation_logprob(logits_fn, prompts, conts, device, batch_size)
    win, win_m, ranks, ties = [], [], [], 0
    at = 0
    for q, c in enumerate(ncand):
        s = np.array(lp[at:at + c])
        sm = s / np.array([len(conts[at + j]) for j in range(c)])
        at += c
        top = s.max()
        nt = int((s == top).sum())
        win.append(1.0 / nt if s[0] == top else 0.0)
        ties += int(s[0] == top and nt > 1)
        win_m.append(1.0 / int((sm == sm.max()).sum()) if sm[0] == sm.max() else 0.0)
        ranks.append(1 + int((s > s[0]).sum()))
    chance = float(np.mean([1.0 / c for c in ncand]))
    acc, acc_m = float(np.mean(win)), float(np.mean(win_m))
    extra = {'queries': list(used), 'wins': [float(w) for w in win], 'cands': ncand} if per_query else {}
    return extra | {'n': len(ncand), 'skipped': skipped, 'acc': acc, 'kappa': (acc - chance) / (1 - chance), 'chance': chance, 'ties': ties, 'acc_mean': acc_m,
            'kappa_mean': (acc_m - chance) / (1 - chance), 'disagree': int(sum((a > 0) != (b > 0) for a, b in zip(win, win_m))),
            'rank_median': float(np.median(ranks)), 'cands_min': int(min(ncand))}
