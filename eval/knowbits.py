"""
The bit estimator (the DESIGN notes (not in this repository) section 2): how many bits of the dataset's knowledge a
model actually stores.

For person i and attribute j with diversity D_j,

    bits_ij = max(0, log2(D_j) - nll_ij / ln 2)

where nll_ij is the summed NLL (nats) of the tokens of the true value, conditioned on the
*canonical prompt*: [EOT] + the full name + template 0 of that attribute up to the value
slot.  A model that knows nothing has nll = ln D_j and scores 0; a model that knows the
value scores log2 D_j.  The prompt is in distribution: every biography opens with the full
name and one of the prefix-free frames, in a random attribute order, so the canonical
prompt is what the model sees in 1/6 of the exposures.

Names are scored the same way against log2(N0): a model that has learned exactly which N
of the 160M name triples exist scores log2(N0/N) per person.

Gender is not scored (it is spread over the pronouns of the whole biography), so the
target is 46.6 bits per person plus the name bits; `target_bits` in the report says so.

The second, independent metric is greedy exact-match accuracy of the value from the same
prompt, reported per attribute.
"""

from __future__ import annotations

import math

import torch

from data.bios.generate import ATTRS, DIVERSITY, N0
from data.bios.loader import FIXED, NAME, VALUE

LN2 = math.log(2.0)

class BitsEvaluator:
    """ Holds the canonical prompts; call evaluate(model) as often as you like. """

    def __init__(self, data, device='cpu', batch_size=256, subsample=2000, seed=7,
                 population=None):
        """ population: индексы людей, на которых вообще считать (None -- все).

        Нужно для стендов с разделением людей (Фаза 3, правка 18.09): ворота знания обязаны
        считаться на тех, о ком в обучении были одни биографии, иначе канонический промпт
        спрашивает о том, что лежит в формате вопроса. """
        self.data = data
        self.device = device
        self.batch_size = batch_size
        self.eot = data.tok.eot_id
        self.population = (list(range(len(data.people))) if not population
                           else list(population))
        n = len(self.population)
        g = torch.Generator().manual_seed(seed)
        pick = torch.randperm(n, generator=g)[:min(subsample, n)].sort().values.tolist()
        self.subsample = [self.population[i] for i in pick]
        # canonical prompt = [EOT] + name + the fixed piece of template 0 before the value
        self.prompt_tail = {}
        for a in ATTRS:
            items = data.skeletons[(a, 0, True, 0)]
            kinds = [k for k, _ in items]
            assert kinds[0] == NAME and kinds[-1] == VALUE, (a, kinds)
            self.prompt_tail[a] = [i for k, ids in items[1:-1] for i in ids.tolist()]
        self.value_ids = {a: [data.tok.encode_chunk(' ' + p.values[a]) for p in data.people]
                          for a in ATTRS}
        self.max_value_len = {a: max(len(v) for v in self.value_ids[a]) for a in ATTRS}

    # ---------------------------------------------------------------- prompts

    def prompt(self, person_index, attr):
        return ([self.eot] + self.data.name_ids[person_index].tolist()
                + self.prompt_tail[attr])

    def name_prompt(self, person_index):
        return [self.eot], self.data.name_ids[person_index].tolist()

    # ---------------------------------------------------------------- scoring

    @torch.no_grad()
    def _nll(self, model, items):
        """ items: [(prompt_ids, target_ids), ...] -> summed NLL of each target, in nats.
        Sequences are right padded, which a causal model cannot see. """
        out = []
        for start in range(0, len(items), self.batch_size):
            batch = items[start:start + self.batch_size]
            seqs = [p + t for p, t in batch]
            width = max(len(s) for s in seqs)
            x = torch.full((len(batch), width), self.eot, dtype=torch.long)
            mask = torch.zeros((len(batch), width - 1), dtype=torch.bool)
            for r, ((p, t), s) in enumerate(zip(batch, seqs)):
                x[r, :len(s)] = torch.tensor(s, dtype=torch.long)
                mask[r, len(p) - 1:len(s) - 1] = True  # positions predicting the target
            x = x.to(self.device)
            logits, _ = model(x, x)  # targets given -> logits at every position
            logp = torch.log_softmax(logits[:, :-1, :].float(), dim=-1)
            tgt = x[:, 1:].unsqueeze(-1)
            nll = -logp.gather(-1, tgt).squeeze(-1)
            nll = (nll * mask.to(self.device)).sum(dim=1)
            out.extend(nll.tolist())
        return out

    @torch.no_grad()
    def _greedy(self, model, prompts, n_new):
        """ Greedy continuations, batched over prompts of equal length. """
        out = [None] * len(prompts)
        by_len = {}
        for i, p in enumerate(prompts):
            by_len.setdefault(len(p), []).append(i)
        for length, idxs in by_len.items():
            for start in range(0, len(idxs), self.batch_size):
                chunk = idxs[start:start + self.batch_size]
                x = torch.tensor([prompts[i] for i in chunk], dtype=torch.long,
                                 device=self.device)
                for _ in range(n_new):
                    logits, _ = model(x)
                    nxt = logits[:, -1, :].argmax(dim=-1, keepdim=True)
                    x = torch.cat([x, nxt], dim=1)
                for r, i in enumerate(chunk):
                    out[i] = x[r, length:].tolist()
        return out

    # ---------------------------------------------------------------- the report

    @torch.no_grad()
    def evaluate(self, model, indices=None, accuracy=True):
        """ indices=None uses the fixed subsample (the during-training setting);
        pass range(N) for the final, full-dataset number. """
        was_training = model.training
        model.eval()
        idxs = list(self.subsample if indices is None else indices)
        n = len(idxs)
        rep = {'n_persons': n, 'bits_by_attr': {}, 'nll_by_attr': {}, 'acc_by_attr': {}}

        bits_total = 0.0
        for a in ATTRS:
            cap = math.log2(DIVERSITY[a])
            items = [(self.prompt(i, a), self.value_ids[a][i]) for i in idxs]
            nll = self._nll(model, items)
            bits = [max(0.0, cap - v / LN2) for v in nll]
            rep['bits_by_attr'][a] = sum(bits)
            rep['nll_by_attr'][a] = sum(nll) / n
            bits_total += sum(bits)

        name_items = [(([self.eot]), self.data.name_ids[i].tolist()) for i in idxs]
        name_nll = self._nll(model, name_items)
        cap_name = math.log2(N0)
        bits_name = [max(0.0, cap_name - v / LN2) for v in name_nll]
        rep['bits_name'] = sum(bits_name)
        rep['nll_name'] = sum(name_nll) / n
        bits_total += rep['bits_name']

        if accuracy:
            correct_all = [True] * n
            for a in ATTRS:
                prompts = [self.prompt(i, a) for i in idxs]
                gen = self._greedy(model, prompts, self.max_value_len[a] + 1)
                ok = 0
                for k, (i, ids) in enumerate(zip(idxs, gen)):
                    text = self.data.tok.decode(ids).split('.')[0].strip()
                    hit = text == self.data.people[i].values[a]
                    ok += hit
                    correct_all[k] &= hit
                rep['acc_by_attr'][a] = ok / n
            rep['acc_all'] = sum(correct_all) / n

        n_dataset = len(self.data.people)
        target_per_person = (self.data.meta['bits_per_person']
                             + math.log2(N0 / n_dataset))
        rep['bits_total'] = bits_total
        rep['bits_per_person'] = bits_total / n
        rep['target_bits_per_person'] = target_per_person
        rep['target_bits_total'] = target_per_person * n
        rep['fraction_of_target'] = bits_total / (target_per_person * n)
        # the numbers the phase-0 criterion is read off: scale the subsample up to all N
        rep['bits_dataset'] = rep['bits_per_person'] * n_dataset
        if was_training:
            model.train()
        return rep

# the counts a ratio is meaningful for: the criteria are read on `backbone`, `total` is
# there for comparability with the paper, `nonembedding` is the budget phase 1 holds equal,
# and `memory` is bits per table parameter. Ratios against the embedding table or the
# memory projections would only invite reading them as an attribution, which they are not:
# phase 1 gets the marginal capacity of a table from the *slope* across runs, not from a
# per-run ratio.
RATIO_KEYS = ('backbone', 'total', 'nonembedding', 'memory')

def add_ratios(rep, params):
    """ R = bits per parameter (the DESIGN notes (not in this repository) section 2).
    `params` comes from flops.param_counts(model). """
    rep = dict(rep)
    rep['params'] = dict(params)
    for key in RATIO_KEYS:
        if params.get(key):
            rep['R_' + key] = rep['bits_dataset'] / params[key]
    return rep

def format_report(rep):
    lines = [f"bits: {rep['bits_dataset']:.3e} over the dataset "
             f"({rep['bits_per_person']:.2f} of {rep['target_bits_per_person']:.2f} "
             f"bits/person = {rep['fraction_of_target']*100:.1f}%), "
             f"measured on {rep['n_persons']} people"]
    if 'R_backbone' in rep:
        order = ['R_backbone', 'R_total', 'R_nonembedding', 'R_memory']
        shown = [k for k in order if k in rep] + [k for k in rep
                                                  if k.startswith('R_') and k not in order]
        lines.append("  R = " + ", ".join(f"{k[2:]} {rep[k]:.3f}" for k in shown)
                     + " bits/param (backbone is the count the criteria are read on)")
    per = {a: rep['bits_by_attr'][a] / rep['n_persons'] for a in rep['bits_by_attr']}
    lines.append("  bits/person by attribute: "
                 + ", ".join(f"{a} {v:.2f}" for a, v in per.items())
                 + f", name {rep['bits_name'] / rep['n_persons']:.2f}")
    if rep.get('acc_by_attr'):
        lines.append("  accuracy: "
                     + ", ".join(f"{a} {v*100:.1f}%" for a, v in rep['acc_by_attr'].items())
                     + f", all six {rep['acc_all']*100:.1f}%")
    return "\n".join(lines)
