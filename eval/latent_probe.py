"""
Step 3 (the STEP3 notes (not in this repository)): probes with known positions and the query-invariance metrics of
section 3.1, for the latent memory (`memory.LatentMemory`).

Positions come from the generator -- an oracle for the METRIC only, never for the model:

    bio(X)        a full biography of X (EOT + six sentences, sample_plan seeded by (seed, X, r)),
                  rendered from the loader's token skeletons, so the ids are the training ids;
                  the read point of attribute a is the position whose NEXT token is the first
                  token of a's value;
    question(X,a) a stand question about X (first) and a partner Z on the attribute a, with the
                  answer cut after " X:" -- the read point is that ':' (the next token would be
                  the value). Questions exist for three attributes only (QUESTION_TYPE); the
                  other three are measured bio <-> bio, two biographies of X whose sentence on a
                  uses different templates (owner's decision of 02.10).

Metrics on (query in form 1, query in form 2) for the same pool of people:

    acc@1         the nearest (cosine) form-1 query of the pool to X's form-2 query is X's
    slot-Jaccard  |top-k(1) ∩ top-k(2)| / |top-k(1) ∪ top-k(2)|, mean over X
    cos same/diff mean cos(q1(X), q2(X)) against the mean over all Y != X of cos(q1(X), q2(Y))
"""

from __future__ import annotations

import numpy as np
import torch

from data.bios.compose import question_text
from data.bios.generate import ATTRS, sample_plan
from data.bios.loader import NAME, VALUE

QUESTION_TYPE = {'birth_city': 'same_birth', 'work_city': 'same_city', 'birth_date': 'older'}
PRIMARY = ('birth_city', 'work_city')            # bio <-> question, the number of the step
RECORD_Q = ('birth_date',)                       # bio <-> question, record only
RECORD_BB = ('university', 'major', 'employer')  # bio <-> bio, record only
OTHER, NAMEPOS, ATTRPOS = 0, 1, 2                # position types for the α log


def bio(data, i, plan):
    """ -> (ids with a leading EOT, {attr: read point}, [name positions]) """
    person = data.people[i]
    ids, read, names = [data.eot], {}, []
    for k, (attr, tidx) in enumerate(plan):
        for kind, piece in data.skeletons[(attr, tidx, k == 0, person.gender)]:
            if kind == NAME:
                piece = data.name_ids[i]
                names.extend(range(len(ids), len(ids) + len(piece)))
            elif kind == VALUE:
                read[attr] = len(ids) - 1
                piece = data.value_ids[i][attr]
            ids.extend(int(t) for t in piece)
    return ids, read, names


def plan_of(i, seed, r=0):
    return sample_plan(np.random.default_rng([seed, 2027, int(i), r]))


def other_plan(i, seed, attr, base):
    """ A second plan for X whose sentence on `attr` has a different template (and opening
    flag) than in `base`: the bio <-> bio pair of RECORD_BB. """
    want = {a: (t, k == 0) for k, (a, t) in enumerate(base)}[attr]
    r = 1
    while True:
        plan = plan_of(i, seed, r)
        got = {a: (t, k == 0) for k, (a, t) in enumerate(plan)}[attr]
        if got != want:
            return plan
        r += 1


def question(data, x, z, attr):
    """ -> (ids with a leading EOT, read point): the question about X and Z on `attr`, the
    answer cut after " X:". Checked against the tokenization of the full training row. """
    qtype = QUESTION_TYPE[attr]
    q, a = question_text(qtype, data.people[x], data.people[z])
    tok = data.tok
    head = tok.encode_chunk(q + f" {data.people[x].name}:")
    full = tok.encode_chunk(q + a)
    assert full[:len(head)] == head, (q, a)
    return [data.eot] + head, len(head)


def partners(people, seed=1):
    """ A random partner Z != X per X, from the same list (bio-only people). """
    g = np.random.default_rng([seed, 2028])
    out = {}
    for i in people:
        while True:
            z = int(people[g.integers(len(people))])
            if z != i:
                out[i] = z
                break
    return out


def build(data, people, seed=1):
    """ All probe sequences for a pool of people. -> dict with
        'bio':   [(ids, {attr: pos}, names)]  per X, plan r = 0
        'bio2':  {attr: [(ids, pos)]}          second biography for RECORD_BB
        'q':     {attr: [(ids, pos)]}          questions for QUESTION_TYPE """
    zs = partners(people, seed)
    out = {'people': list(people), 'name_ids': data.name_ids, 'bio': [],
           'bio2': {a: [] for a in RECORD_BB},
           'q': {a: [] for a in QUESTION_TYPE}}
    for i in people:
        base = plan_of(i, seed)
        out['bio'].append(bio(data, i, base))
        for a in RECORD_BB:
            ids, read, _ = bio(data, i, other_plan(i, seed, a, base))
            out['bio2'][a].append((ids, read[a]))
        for a in QUESTION_TYPE:
            out['q'][a].append(question(data, i, zs[i], a))
    return out


@torch.no_grad()
def trace_batch(model, seqs, device, ctx=None):
    """ Runs right-padded sequences through the model with the memory's trace on.
    -> list over memory calls (passes) of {'it', 'q' (B,T,d_k), 'idx' (B,T,k), 'alpha' (B,T)} """
    mem = model.memory
    width = max(len(s) for s in seqs)
    x = torch.full((len(seqs), width), seqs[0][0], dtype=torch.long)
    for r, s in enumerate(seqs):
        x[r, :len(s)] = torch.tensor(s, dtype=torch.long)
    mem.trace = []
    try:
        if ctx is None:
            model(x.to(device))
        else:
            with ctx:
                model(x.to(device))
        return mem.trace
    finally:
        mem.trace = None


def gather(model, seqs_pos, device, batch_size=128, ctx=None):
    """ seqs_pos: [(ids, pos)] -> per pass: (it, q (P,d_k) float, idx (P,k), alpha (P,)) at
    the read points, on CPU. """
    per = None
    for s in range(0, len(seqs_pos), batch_size):
        chunk = seqs_pos[s:s + batch_size]
        tr = trace_batch(model, [ids for ids, _ in chunk], device, ctx)
        rows = torch.arange(len(chunk))
        pos = torch.tensor([p for _, p in chunk])
        got = [(t['it'], t['q'][rows, pos].float().cpu(), t['idx'][rows, pos].cpu(),
                t['alpha'][rows, pos].float().cpu()) for t in tr]
        per = [list(g) for g in got] if per is None else \
            [[a[0]] + [torch.cat([a[j], b[j]]) for j in (1, 2, 3)] for a, b in zip(per, got)]
    return [tuple(p) for p in per]


def metrics(q1, q2, s1, s2):
    """ q1, q2: (P, D) queries of the same people in two forms; s1, s2: (P, k) slots. """
    a = torch.nn.functional.normalize(q1.float(), dim=-1)
    b = torch.nn.functional.normalize(q2.float(), dim=-1)
    cos = b @ a.t()                                   # row: form-2 query of X vs pool form 1
    P = cos.shape[0]
    acc1 = (cos.argmax(1) == torch.arange(P)).float().mean().item()
    diag = cos.diag()
    off = (cos.sum() - diag.sum()) / (P * (P - 1))
    jac = []
    for x, y in zip(s1.tolist(), s2.tolist()):
        x, y = set(x), set(y)
        jac.append(len(x & y) / len(x | y))
    return {'acc1': acc1, 'jaccard': float(np.mean(jac)), 'cos_same': diag.mean().item(),
            'cos_diff': off.item(), 'n': P}


def invariance(model, probe, device, batch_size=128, ctx=None):
    """ The section-3.1 table for one checkpoint: per attribute and per pass, plus the pass
    with the largest mean α over the read points of both forms (the primary one for M2). """
    bios = [(ids, read) for ids, read, _ in probe['bio']]
    out = {'by_attr': {}, 'alpha_by_pass': {}}
    alpha_sum, alpha_n = {}, {}

    def pairs(form1, form2):
        g1, g2 = gather(model, form1, device, batch_size, ctx), \
            gather(model, form2, device, batch_size, ctx)
        res = {}
        for (it, q1, s1, a1), (_, q2, s2, a2) in zip(g1, g2):
            res[it] = metrics(q1, q2, s1, s2) | {'alpha_1': a1.mean().item(),
                                                 'alpha_2': a2.mean().item()}
            alpha_sum[it] = alpha_sum.get(it, 0.0) + a1.sum().item() + a2.sum().item()
            alpha_n[it] = alpha_n.get(it, 0) + len(a1) + len(a2)
        return res

    for a in ATTRS:
        f1 = [(ids, read[a]) for ids, read in bios]
        f2 = probe['q'][a] if a in QUESTION_TYPE else probe['bio2'][a]
        out['by_attr'][a] = {'form2': 'question' if a in QUESTION_TYPE else 'bio',
                             'by_pass': pairs(f1, f2)}
    out['alpha_by_pass'] = {it: alpha_sum[it] / alpha_n[it] for it in alpha_sum}
    best = max(out['alpha_by_pass'], key=out['alpha_by_pass'].get)
    out['pass'] = best
    for a, r in out['by_attr'].items():
        r.update(r['by_pass'][best])
    prim = [out['by_attr'][a] for a in PRIMARY]
    out['primary'] = {k: float(np.mean([r[k] for r in prim]))
                      for k in ('acc1', 'jaccard', 'cos_same', 'cos_diff')}
    return out


def position_types(seq_len, read_points, names):
    t = np.zeros(seq_len, dtype=np.int64)
    t[list(names)] = NAMEPOS
    t[list(read_points)] = ATTRPOS
    return t


def alpha_by_type(model, probe, device, n=256, ctx=None, key='alpha'):
    """ Mean α per pass on name / attribute-read / other positions, over the first n
    biographies and their questions (the α log of section 1). `key` picks another per-position
    trace field (phase 3.5: 'contrib', ‖α·W_o m‖/‖h‖). NaN marks a position the memory does
    not read (the oracle memory of phase 3.5 before the first name) and is left out. """
    from eval.ablate_positional import NameSpans
    spans = NameSpans(probe['name_ids'], model.config.vocab_size, 'cpu')
    seqs, types = [], []
    for ids, read, names in probe['bio'][:n]:
        seqs.append(ids)
        types.append(position_types(len(ids), read.values(), names))
    for a in QUESTION_TYPE:
        for ids, pos in probe['q'][a][:n]:
            names = spans(torch.tensor([ids]))[0].nonzero().flatten().tolist()
            seqs.append(ids)
            types.append(position_types(len(ids), [pos], names))
    keys = [key] if isinstance(key, str) else list(key)     # step 4: several fields in one pass
    sums = {}
    for s in range(0, len(seqs), 128):
        tr = trace_batch(model, seqs[s:s + 128], device, ctx)
        for t in tr:
            for kk in keys:
                al = t[kk].float().cpu().numpy()
                for r, ty in enumerate(types[s:s + 128]):
                    for k in (OTHER, NAMEPOS, ATTRPOS):
                        sel = al[r, :len(ty)][ty == k]
                        sel = sel[~np.isnan(sel)]
                        acc = sums.setdefault(kk, {}).setdefault(t['it'], {}).setdefault(k, [0.0, 0])
                        acc[0] += float(sel.sum())
                        acc[1] += len(sel)
    names = {OTHER: 'other', NAMEPOS: 'name', ATTRPOS: 'attr'}
    res = {kk: {it: {names[k]: v[0] / max(1, v[1]) for k, v in d.items()} for it, d in sums.get(kk, {}).items()}
           for kk in keys}
    return res[key] if isinstance(key, str) else res


def slot_usage(traces, slots):
    """ traces: memory traces over some val batches -> per pass: share of slots hit at least
    once, entropy of the hit distribution (nats) and its ratio to log N. """
    out = {}
    for t in traces:
        idx = t['idx'] if 'valid' not in t else t['idx'][t['valid']]   # phase 3.5: read rows only
        c = torch.bincount(idx.flatten().cpu(), minlength=slots).double()
        acc = out.setdefault(t['it'], torch.zeros(slots, dtype=torch.float64))
        acc += c
    res = {}
    for it, c in out.items():
        p = c / c.sum()
        nz = p[p > 0]
        ent = float(-(nz * nz.log()).sum())
        res[it] = {'used': float((c > 0).double().mean()), 'entropy': ent,
                   'entropy_norm': ent / float(np.log(slots))}
    return res
