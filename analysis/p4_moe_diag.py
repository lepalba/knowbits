"""
MOE-38, the diagnostic of 29.10 (owner): κ ≠ recall of MoE-512 + memory -- on evaluation only, no training (the project log (not in this repository), the
operationalization recorded before the numbers). Parts:

    kappa    κ of eval/compose on the class's held-out pairs (eval_pairs_<E>.jsonl, the first n -- as data/phase4/evaluate.evaluate_all:
             batch 32, no autocast), overall and by question type (older / same_city / same_birth = birth date / work city / birth city);
             the overall κ is checked against result.json. The first check (owner 29.10): the tree's κ on M-std-512 (4c) = 66.48 ± 0.1 at E = 10
    qa       κ on pairs of the class's QA people (compose.sample_pairs, seed class_seed · 1000 + E + 700), the pairs of the class's training
             questions excluded (either order); the share excluded and κ on all pairs (record)
    router   per layer: the share of the chosen expert (argmax of the router) over the question positions (the κ prompt), the answer
             positions (the reference answer, teacher forcing) and the biography positions (probe biographies bio_text(k, 0) of bio-only
             people); the router's entropy by position kind
    alpha    the mean memory gate α over positions with candidates: question / answer / biography
    answers  (owner 29.10, (ж), (з)) the final labels of the answers of same_city / same_birth -- the same pairs and the same greedy
             generation as κ (eval/compose: prompts, budget, batch 32): the distribution of the parsed final label (unparsed apart)
             against the reference; on the class's held-out pairs and on the QA people's held-out pairs (as `qa`); the choice accuracy
             from here equals κ by type (check)
    probe    (owner 29.10, (е)) a linear probe on the rows: the row of a person's full-name key (R1, n = the words of the name, through the
             arm's Keys as evaluate.name_slots; people without it, and rows shared by several people, left out) -> QA person or bio-only;
             QA / bio-only balanced inside every class E (seed 7), split 70 / 30 by person stratified by (E, label) (seed 7); logistic
             regression with L2 (C = 1, sklearn's objective; LBFGS), features standardized on the train part; the held-out accuracy, pooled
             and by class; the same probe on the row norm alone (record)

    python analysis/p4_moe_diag.py out/p4_4c_M_512 --part kappa --classes 10            # -> <run>/moe_diag_kappa.json
    python analysis/p4_moe_diag.py out/p4_4c_MoE_M_512 --part kappa,qa,router,alpha --classes 10,30,100,300
    python analysis/p4_moe_diag.py out/p4_4c_MoE_M_512 --part probe --classes 10,30,100,300 --device cpu
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch

ROOT = os.environ.get('KB_CODE_ROOT') or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # KB_CODE_ROOT: model / eval / data from another tree (owner 29.10: the κ check in the tree of the runs)
sys.path.insert(0, ROOT)

from analysis.p3_gate import kappa                                               # noqa: E402

KINDS = ('question', 'answer', 'biography')


def setup(run, device):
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
    mem = getattr(model, 'memory', None) is not None and cfg.get('mem_mode', 'none') != 'none'
    keys = rows_fn = None
    if mem:
        if cfg['mem_mode'] in ('bus', 'cardstore'):
            rows = torch.load(os.path.join(run, 'rows.pt'), map_location='cpu', mmap=True)['rows']
            rows_fn = lambda u: rows[u.cpu()].to(device)                         # noqa: E731
        else:
            rows_fn = lambda u: model.memory.table[u.to(device)]                 # noqa: E731
        keys = Keys(mix, index=cfg.get('mem_index', 'index_r1.npz'), window=cfg.get('mem_window', 0), alias=cfg.get('mem_alias', ''))

    class Eval(torch.nn.Module):
        """ as train_p4.Eval: the rows of the table come in per call """

        def __init__(self):
            super().__init__()
            self.config = model.config

        def forward(self, x, targets=None, loop_iters=None):
            if mem:
                ev_row, ev_pos, ev_end = keys.events(x.cpu())
                u, loc = localize(ev_row)
                model.memory.ext = (loc.to(device), ev_pos.to(device), rows_fn(u), None if ev_end is None else ev_end.to(device))
            try:
                return model(x, targets, loop_iters=loop_iters)
            finally:
                if mem:
                    model.memory.ext = None
    return model, Eval(), cfg, mix, tok, stand_of(mix), mem


def kappa_rows(model_eval, rows, tok, device):
    from eval.compose import evaluate
    with torch.no_grad():
        rep = evaluate(model_eval, rows, tok, device, 32)
    out = {'n': rep['n'], 'kappa': kappa(rep.get('choice_accuracy', rep['accuracy'])), 'facts_accuracy': rep['facts_accuracy'],
           'unparsed_rate': rep['unparsed_rate'], 'by_type': {}}
    for t, b in rep['by_type'].items():
        if b['n']:
            out['by_type'][t] = {'n': b['n'], 'kappa': kappa(b['choice_accuracy']), 'facts_accuracy': b['facts_accuracy']}
    return out


def answers(model_eval, rows, tok, device, types=('same_city', 'same_birth')):
    from eval.compose import person_choice, split_answer
    from eval.generate import greedy
    budget = int(max(len(tok.encode_chunk(r['a'])) for r in rows) * 1.5)
    prompts = [[tok.eot_id] + tok.encode_chunk(r['q']) for r in rows]
    with torch.no_grad():
        outs, _ = greedy(model_eval, prompts, tok, budget, device, 32)
    out = {}
    for t in types:
        got, want, ok = {}, {}, 0
        n = 0
        for r, o in zip(rows, outs):
            if r['type'] != t:
                continue
            n += 1
            g = split_answer(tok.decode(o))[1]
            w = split_answer(r['a'])[1]
            got[str(g)] = got.get(str(g), 0) + 1
            want[str(w)] = want.get(str(w), 0) + 1
            ok += person_choice(t, g, w)
        top = max(got.values()) / n if n else None
        out[t] = {'n': n, 'got': got, 'want': want, 'top_share': top, 'kappa': kappa(ok / n) if n else None}
    return out


def qa_pairs(s, e, n):
    """ held-out pairs of the class's QA people: the training questions' pairs (either order) excluded """
    from data.bios import compose
    train, _ = s.questions(e)
    seen = {frozenset((int(r['i']), int(r['j']))) for r in train}
    triples, _ = compose.sample_pairs(s.people, n * 3, seed=s.seed * 1000 + e + 700, allowed=s.members(e, 'qa'))
    rows = compose.render(s.people, triples, seed=s.seed)
    held = [r for r in rows if frozenset((int(r['i']), int(r['j']))) not in seen]
    return held[:n], rows[:n], 1 - len(held) / max(1, len(rows))


def position_batches(s, tok, e, n_pairs, n_bio):
    """ -> [(ids, kinds)] : the κ prompts with their reference answers (question / answer positions) and probe biographies """
    mix_rows = [json.loads(x) for x in open(os.path.join(MIX[0], f'eval_pairs_{e}.jsonl'))][:n_pairs]
    out = []
    for r in mix_rows:
        q = [tok.eot_id] + tok.encode_chunk(r['q'])
        a = tok.encode_chunk(r['a'])
        out.append((q + a, [0] * len(q) + [1] * len(a)))
    bio = s.members(e, 'bio')
    pick = np.random.default_rng(7).permutation(len(bio))[:n_bio]
    for k in (int(bio[i]) for i in sorted(pick)):
        ids = [tok.eot_id] + tok.encode(s.bio_text(k, 0))
        out.append((ids, [2] * len(ids)))
    return out


MIX = [None]


@torch.no_grad()
def forward_positions(model, model_eval, batches, device, want_router, want_alpha, batch_size=32):
    """ teacher-forced forwards over the position batches; -> router counts (layer, kind, expert), router entropy sums, α sums """
    blocks = [b for b in model.transformer.h]
    moe = [b.mlp for b in blocks if hasattr(b.mlp, 'router')]
    L, Ex = len(moe), (moe[0].E if moe else 0)
    counts = np.zeros((L, 3, Ex)) if moe else None
    ent = np.zeros((L, 3)) if moe else None
    ntok = np.zeros(3)
    a_sum, a_n = np.zeros(3), np.zeros(3)
    cur = {}

    def hook(li):
        def pre(mod, args, kwargs):
            if kwargs.get('record', True) is False:          # the memory-free shadow of arm "router before the injection" (30.10): not routing
                return
            x = kwargs.get('router_x')
            x = args[0] if x is None else x                   # the router's own input (that arm: the shadow's state)
            pr = torch.softmax((x.reshape(-1, x.shape[-1]) @ mod.router.to(x.dtype)).float(), -1)
            idx = pr.argmax(-1).cpu().numpy()
            h = (-(pr * pr.clamp_min(1e-12).log()).sum(-1)).cpu().numpy()
            k = cur['kinds'].reshape(-1)
            for kind in range(3):
                m = k == kind
                if m.any():
                    counts[li, kind] += np.bincount(idx[m], minlength=Ex)
                    ent[li, kind] += h[m].sum()
        return pre
    hs = [m.register_forward_pre_hook(hook(i), with_kwargs=True) for i, m in enumerate(moe)] if want_router and moe else []
    try:
        order = sorted(range(len(batches)), key=lambda i: len(batches[i][0]))
        for b0 in range(0, len(order), batch_size):
            ch = [batches[i] for i in order[b0:b0 + batch_size]]
            T = max(len(x) for x, _ in ch)
            x = torch.zeros(len(ch), T, dtype=torch.long)
            kinds = np.full((len(ch), T), -1)
            for r, (ids, kd) in enumerate(ch):
                x[r, :len(ids)] = torch.tensor(ids)
                kinds[r, :len(ids)] = kd
            cur['kinds'] = kinds
            for kind in range(3):
                ntok[kind] += (kinds == kind).sum()
            if want_alpha:
                model.memory.trace = []
            model_eval(x.to(device))
            if want_alpha:
                for tr in model.memory.trace:
                    al = tr['alpha'].float().cpu().numpy()
                    for kind in range(3):
                        v = al[kinds == kind]
                        v = v[~np.isnan(v)]
                        a_sum[kind] += v.sum()
                        a_n[kind] += len(v)
                model.memory.trace = None
    finally:
        for h in hs:
            h.remove()
    out = {'tokens': {KINDS[i]: int(ntok[i]) for i in range(3)}}
    if want_router and moe:
        sh = counts / counts.sum(-1, keepdims=True).clip(1)
        out['router'] = {'share': {KINDS[i]: sh[:, i].tolist() for i in range(3)},
                         'entropy_nats': {KINDS[i]: (ent[:, i] / max(1, ntok[i])).tolist() for i in range(3)},
                         'tv_question_biography': [0.5 * float(np.abs(sh[l, 0] - sh[l, 2]).sum()) for l in range(L)],
                         'tv_answer_biography': [0.5 * float(np.abs(sh[l, 1] - sh[l, 2]).sum()) for l in range(L)]}
    if want_alpha:
        out['alpha'] = {KINDS[i]: (a_sum[i] / a_n[i] if a_n[i] else None) for i in range(3)} | {'positions_with_candidates': {KINDS[i]: int(a_n[i]) for i in range(3)}}
    return out


def logreg(X, y, C=1.0, iters=200):
    """ L2 logistic regression, sklearn's objective C · Σ logloss + ½ ‖w‖² (the bias not penalized), LBFGS in double """
    X, y = torch.as_tensor(X, dtype=torch.float64), torch.as_tensor(y, dtype=torch.float64)
    w = torch.zeros(X.shape[1], dtype=torch.float64, requires_grad=True)
    b = torch.zeros(1, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([w, b], lr=1, max_iter=iters, line_search_fn='strong_wolfe', tolerance_grad=1e-9, tolerance_change=1e-12)

    def closure():
        opt.zero_grad()
        z = X @ w + b
        loss = C * torch.nn.functional.binary_cross_entropy_with_logits(z, y, reduction='sum') + 0.5 * (w * w).sum()
        loss.backward()
        return loss
    opt.step(closure)
    return w.detach(), b.detach()


def probe_rows(s, tok, cfg, mix, run, classes, seed=7):
    from data.phase4.evaluate import name_slots
    from data.phase4.loader import Keys
    keys = Keys(mix, index=cfg.get('mem_index', 'index_r1.npz'), window=cfg.get('mem_window', 0), alias=cfg.get('mem_alias', ''))
    rows = torch.load(os.path.join(run, 'rows.pt'), map_location='cpu', mmap=True)['rows']
    follow = tok.encode(' was')
    qa = set(int(i) for i in s.qa)
    people, row_of = [], {}
    n_all = n_nokey = 0
    for e in classes:
        for k in s.members(e):
            k = int(k)
            n_all += 1
            nw = len(s.people[k].name.split())
            r = name_slots(keys, tok, tok.encode(' ' + s.people[k].name), follow).get((0, nw)) if nw <= 3 else None
            if r is None:
                n_nokey += 1
                continue
            people.append((k, e, int(k in qa)))
            row_of.setdefault(r, []).append(k)
    shared = {k for ks in row_of.values() if len(ks) > 1 for k in ks}
    rk = {k: r for r, ks in row_of.items() for k in ks}
    people = [p for p in people if p[0] not in shared]
    rng = np.random.default_rng(seed)
    bal = []
    for e in classes:
        g = [[p for p in people if p[1] == e and p[2] == lab] for lab in (0, 1)]
        m = min(len(g[0]), len(g[1]))
        for lab in (0, 1):
            bal += [g[lab][i] for i in sorted(rng.permutation(len(g[lab]))[:m])]
    tr, te = [], []
    for e in classes:
        for lab in (0, 1):
            g = [p for p in bal if p[1] == e and p[2] == lab]
            perm = rng.permutation(len(g))
            cut = int(round(0.7 * len(g)))
            tr += [g[i] for i in perm[:cut]]
            te += [g[i] for i in perm[cut:]]
    feat = lambda ps: rows[torch.tensor([rk[p[0]] for p in ps])].float().numpy().astype(np.float64)
    Xtr, Xte = feat(tr), feat(te)
    ytr, yte = np.array([p[2] for p in tr]), np.array([p[2] for p in te])
    out = {'people_all': n_all, 'no_full_name_key': n_nokey, 'shared_row_people': len(shared), 'balanced': len(bal), 'train': len(tr), 'test': len(te)}
    for nm, f in (('rows', lambda X: X), ('norm', lambda X: np.linalg.norm(X, axis=1, keepdims=True))):
        A, B = f(Xtr), f(Xte)
        mu, sd = A.mean(0), A.std(0) + 1e-12
        w, b = logreg((A - mu) / sd, ytr)
        pred = (((torch.as_tensor((B - mu) / sd) @ w + b) > 0).numpy()).astype(int)
        acc = {'pooled': float((pred == yte).mean())}
        for e in classes:
            m = np.array([p[1] == e for p in te])
            if m.any():
                acc[str(e)] = float((pred[m] == yte[m]).mean())
        out[nm] = acc
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('run')
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--part', default='kappa', help='kappa,qa,router,alpha')
    ap.add_argument('--classes', default='10')
    ap.add_argument('--pairs', type=int, default=5000, help='kappa: the first n eval pairs (5 000 as result.json)')
    ap.add_argument('--qa-pairs', type=int, default=2000)
    ap.add_argument('--pos-pairs', type=int, default=1000, help='router / alpha: κ prompts per class')
    ap.add_argument('--pos-bio', type=int, default=500, help='router / alpha: probe biographies per class')
    ap.add_argument('--out', default=None)
    a = ap.parse_args(argv)
    parts = a.part.split(',')
    model, model_eval, cfg, mix, tok, s, mem = setup(a.run, a.device)
    MIX[0] = mix
    res_path = os.path.join(a.run, 'result.json')
    ref = json.load(open(res_path)) if os.path.exists(res_path) else {}
    out = {'run': os.path.basename(os.path.normpath(a.run)), 'parts': parts, 'by_class': {}}
    if 'probe' in parts:
        out['probe'] = probe_rows(s, tok, cfg, mix, a.run, [int(c) for c in a.classes.split(',')])
        print(f"проб по строкам: {out['probe']['rows']}; по норме: {out['probe']['norm']}; людей {out['probe']['balanced']} (тест {out['probe']['test']})", flush=True)
    for e in (int(c) for c in a.classes.split(',')):
        cell = {}
        if 'kappa' in parts:
            rows = [json.loads(x) for x in open(os.path.join(mix, f'eval_pairs_{e}.jsonl'))][:a.pairs]
            cell['kappa'] = kappa_rows(model_eval, rows, tok, a.device)
            r0 = ref.get('by_class', {}).get(str(e), {}).get('kappa')
            cell['kappa']['result_json'] = r0
            print(f"E = {e}: κ {100 * cell['kappa']['kappa']:.2f} (result.json {'—' if r0 is None else f'{100 * r0:.2f}'}); по типам "
                  + ', '.join(f"{t} {100 * v['kappa']:.2f}" for t, v in cell['kappa']['by_type'].items()), flush=True)
        if 'qa' in parts:
            held, allp, excl = qa_pairs(s, e, a.qa_pairs)
            cell['qa'] = {'held_out': kappa_rows(model_eval, held, tok, a.device), 'all_pairs': kappa_rows(model_eval, allp, tok, a.device),
                          'excluded_share': excl}
            print(f"E = {e}: κ на QA-людях {100 * cell['qa']['held_out']['kappa']:.2f} (n {cell['qa']['held_out']['n']}; исключено {100 * excl:.1f} %), "
                  f"на всех парах {100 * cell['qa']['all_pairs']['kappa']:.2f}", flush=True)
        if 'answers' in parts:
            rows = [json.loads(x) for x in open(os.path.join(mix, f'eval_pairs_{e}.jsonl'))][:a.pairs]
            held, _, _ = qa_pairs(s, e, a.qa_pairs)
            cell['answers'] = {'bio': answers(model_eval, rows, tok, a.device), 'qa': answers(model_eval, held, tok, a.device)}
            for part_, r_ in cell['answers'].items():
                print(f"E = {e}: ответы {part_}: " + '; '.join(f"{t} {v['got']} (эталон {v['want']}; κ {'—' if v['kappa'] is None else f"{100 * v['kappa']:.2f}"})" for t, v in r_.items()), flush=True)
        if 'router' in parts or 'alpha' in parts:
            pb = position_batches(s, tok, e, a.pos_pairs, a.pos_bio)
            cell['positions'] = forward_positions(model, model_eval, pb, a.device, 'router' in parts, 'alpha' in parts and mem)
            if 'router' in cell['positions']:
                tv = cell['positions']['router']['tv_question_biography']
                print(f"E = {e}: роутер, TV(вопрос, биография) по слоям {np.round(tv, 3).tolist()}", flush=True)
            if 'alpha' in cell['positions']:
                print(f"E = {e}: α {cell['positions']['alpha']}", flush=True)
        out['by_class'][str(e)] = cell
    p = a.out or os.path.join(a.run, f"moe_diag_{'_'.join(parts)}.json")
    json.dump(out, open(p, 'w'), indent=1)
    return 0


if __name__ == '__main__':
    sys.exit(main())
