""" data/phase4b/qa.py: stratified halving, no test entity in QA documents, train and eval templates disjoint """
from collections import Counter

from data.phase4b.counts import bucket
from data.phase4b.qa import EVAL, TRAIN, eval_prompt, qa_documents, split

ATTRS = ('p569', 'p19', 'p27', 'p106')


def test_templates_disjoint():
    for a in ATTRS:
        assert len(TRAIN[a]) == 3 and len(EVAL[a]) == 2 and not set(TRAIN[a]) & set(EVAL[a])
    assert eval_prompt(EVAL['p19'][0], 'Ann Lee') == 'Q: Ann Lee was born in which place?\nA:'


def test_split_and_docs():
    ents = list(range(1000))
    nf = {}
    for e in ents:
        nf[(e, 'p569')] = 1 + e % 7
        if e % 3:
            nf[(e, 'p19')] = 1 + (e * 7) % 150
    qa, test = split(ents, nf, ATTRS, seed=1)
    assert qa | test == set(ents) and not qa & test and abs(len(qa) - len(test)) <= 1
    for a in ('p569', 'p19'):                            # every (attribute, bucket) margin halved
        cq = Counter(bucket(nf[(e, a)]) for e in qa if (e, a) in nf)
        ct = Counter(bucket(nf[(e, a)]) for e in test if (e, a) in nf)
        for b in set(cq) | set(ct):
            assert abs(cq[b] - ct[b]) <= 25, (a, b, cq[b], ct[b])
    assert split(ents, nf, ATTRS, seed=1) == (qa, test)
    scored = {e: {'p569': '1950', 'p19': 'Q1' if e % 3 else None} for e in ents}
    docs = qa_documents(qa, {e: f'Person {e}' for e in ents}, scored, lambda a, v: 'Paris' if a == 'p19' else v)
    ids = {e for e, _, _ in docs}
    assert ids <= qa and not ids & test
    assert len(docs) == sum(3 * (1 + (e % 3 != 0)) for e in qa)
    assert docs[0][2].startswith('Q: ') and '\nA: ' in docs[0][2]


def test_bucket_merge_scheme():
    import importlib.util
    import os
    spec = importlib.util.spec_from_file_location('lc', os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                                                     'analysis', 'p4b_launch_check.py'))
    lc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(lc)
    names = lc.NAMES
    full = {b: {'test': 5000} for b in names}
    g, ok = lc.merge_scheme({'p19': full, 'p27': full})
    assert ok and g == [[b] for b in names]
    short = dict(full) | {'>100': {'test': 1500}}
    g, ok = lc.merge_scheme({'p19': full, 'p27': short})
    assert ok and g[-1] == ['31-100', '>100'] and len(g) == len(names) - 1
    bad = dict(full) | {'1': {'test': 10}}
    assert not lc.merge_scheme({'p19': bad})[1]


def test_launch_precheck_main_measure():
    """ owner 16.10: κ-real@64 if it passes, else the greedy extraction, else condition 1 not met """
    import importlib.util
    import os
    spec = importlib.util.spec_from_file_location('lc', os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                                                     'analysis', 'p4b_launch_check.py'))
    lc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(lc)

    def m(ok):
        return {'monotone_A': True, 'monotone_M': True, 'gap_M_minus_A': {'10': 0.3 if ok else 0.1}, 'gap_all_ge_0': True, 'pass': ok}
    assert lc.precheck({'k64': m(True), 'greedy': m(True)})['main'] == 'k64'
    r = lc.precheck({'k64': m(False), 'greedy': m(True)})
    assert r['main'] == 'greedy' and r['pass']
    r = lc.precheck({'k64': m(False), 'greedy': m(False)})
    assert r['main'] is None and not r['pass']


def test_owner_bucket_scheme_1610(tmp_path):
    """ owner 16.10: 1 / 2-3 / 4+ with 2 000 / 2 000 / 1 000 test entities per attribute; bins.json names the merged bucket """
    import importlib.util
    import json
    import os
    spec = importlib.util.spec_from_file_location('lc', os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                                                     'analysis', 'p4b_launch_check.py'))
    lc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(lc)
    p569 = {'1': {'test': 128267}, '2-3': {'test': 24685}, '4-10': {'test': 1283}, '11-30': {'test': 130}, '31-100': {'test': 77},
            '>100': {'test': 63}}
    g, ok = lc.owner_scheme({'p569': p569})
    assert ok and g == [['1'], ['2-3'], ['4-10', '11-30', '31-100', '>100']]                  # 4+ = 1 553 >= 1 000
    assert not lc.owner_scheme({'p569': p569 | {'4-10': {'test': 500}}})[1]                  # 4+ = 770
    assert not lc.owner_scheme({'p569': p569 | {'2-3': {'test': 1999}}})[1]
    (tmp_path / 'tables.json').write_text(json.dumps({'by_attr': {'p569': p569}}))
    assert lc.main(['--build', str(tmp_path), '--out-root', str(tmp_path), '--bins-only']) == 0
    b = json.load(open(tmp_path / 'bins.json'))
    assert b['name']['>100'] == b['name']['4-10'] == '4-10+11-30+31-100+>100' and b['name']['2-3'] == '2-3'


def test_alias_gate_rule_1710():
    """ owner 17.10: ratio <= 2x OR absolute <= 1e-3 nats; a bus–card difference growing faster than card–card -- a stop """
    import importlib.util
    import os
    import numpy as np
    spec = importlib.util.spec_from_file_location('g', os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                                                    'bench', 'p4b_alias_gate.py'))
    g = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(g)
    rng = np.random.default_rng(0)
    lc = np.linspace(10, 7, 50)
    lc2 = lc * (1 + 1e-5 * rng.standard_normal(50))
    flat = lc * (1 + 6e-5 * np.sign(rng.standard_normal(50)))               # 5x the card noise, flat: passes by the absolute bound
    v = g.verdict(flat, lc, lc2)
    assert not v['ratio_pass'] and v['abs_pass'] and not v['grows_faster'] and v['pass'] and len(v['series']['rel_bc']) == 50
    grow = lc * (1 + 2e-6 * np.arange(50))                                  # tiny but growing with the steps: a stop
    v = g.verdict(grow, lc, lc2)
    assert v['abs_pass'] and v['grows_faster'] and not v['pass']
    big = lc * (1 + 1e-3)                                                   # 7-10 mnat: neither bound
    assert not g.verdict(big, lc, lc2)['pass']


def test_row_stats_summary():
    """ owner 17.10 (а): updates and norms of label rows; the share near the init norm (× 1.5) """
    import importlib.util
    import os
    import numpy as np
    spec = importlib.util.spec_from_file_location('rs', os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                                                     'analysis', 'p4b_row_stats.py'))
    rs = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rs)
    v = rs.summarize(np.array([0, 1, 1, 7]), np.array([0.62, 0.5, 0.95, 2.0]), 0.62)
    assert v['n'] == 4 and v['updates_le1_share'] == 0.75 and v['updates_zero_share'] == 0.25 and v['near_init_share'] == 0.5
    assert rs.summarize(np.array([]), np.array([]), 0.62) == {'n': 0}
