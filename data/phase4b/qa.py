"""
Phase 4b (the PHASE4B notes (not in this repository) section 1.1, choice 7 accepted 15.10): the QA / test split of the attested entities and the QA documents.

Split: the attested entities are halved stratified by buckets and attributes -- the stratum of an entity is the tuple of the N_fact bucket
of each attribute ('-' when the attribute is not attested); inside a stratum the entities are shuffled (seed) and dealt alternately, so
every stratum and every (attribute, bucket) margin is halved up to one entity per stratum.
QA documents: per QA entity and attested attribute, one document per TRAINING template (3), the entity's label in the question, the
scored value in the answer. Test entities appear only through the text. The EVALUATION templates (2 per attribute) never occur in training.
"""

from __future__ import annotations

import numpy as np

from data.phase4b.counts import bucket

TRAIN = {
    'p569': ('When was {x} born?', 'In which year was {x} born?', 'What year was {x} born in?'),
    'p19': ('Where was {x} born?', 'What is the birthplace of {x}?', 'In which place was {x} born?'),
    'p27': ('What is the citizenship of {x}?', 'Which country is {x} a citizen of?', 'What country does {x} hold citizenship of?'),
    'p106': ('What is the occupation of {x}?', 'What did {x} do for a living?', 'What was the profession of {x}?'),
}
EVAL = {
    'p569': ('{x} was born in which year?', 'What is the birth year of {x}?'),
    'p19': ('{x} was born in which place?', 'What is the place of birth of {x}?'),
    'p27': ('{x} is a citizen of which country?', 'Of which country was {x} a citizen?'),
    'p106': ('{x} worked as what?', 'What kind of work did {x} do?'),
}


def qa_doc(template, name, value):
    return f'Q: {template.format(x=name)}\nA: {value}.'


def eval_prompt(template, name):
    """ the κ-real query: the question up to the answer; the value follows as ' ' + value """
    return f'Q: {template.format(x=name)}\nA:'


def split(entities, n_fact, attrs, seed=1):
    """ entities -- attested ids; n_fact {(e, a): count} (0 / missing -- not attested). -> (qa set, test set) """
    strata = {}
    for e in entities:
        key = tuple(bucket(n_fact.get((e, a), 0)) if n_fact.get((e, a), 0) else '-' for a in attrs)
        strata.setdefault(key, []).append(e)
    rng = np.random.default_rng(seed)
    qa, test = set(), set()
    flip = 0
    for key in sorted(strata):
        es = sorted(strata[key])
        for k, i in enumerate(rng.permutation(len(es))):
            (qa if (k + flip) % 2 == 0 else test).add(es[int(i)])
        flip += len(es) % 2                              # alternate the odd one out between strata
    return qa, test


def qa_documents(qa, label, scored, value_label):
    """ qa -- QA entity ids; label {e: name}; scored {e: {attr: value or None}}; value_label(attr, value) -> answer text.
    -> list of (entity, attr, text) """
    out = []
    for e in sorted(qa):
        for a, v in scored.get(e, {}).items():
            if v is None:
                continue
            for t in TRAIN[a]:
                out.append((e, a, qa_doc(t, label[e], value_label(a, v))))
    return out
