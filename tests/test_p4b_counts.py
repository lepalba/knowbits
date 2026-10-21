""" data/phase4b/counts.py: longest match, hubs to nobody, N_fact window, own article, buckets """
from data.phase4b.counts import Counters, Matcher, bucket, doc_counts, find, longest_wins, words_of
from data.phase4b.facts import forms, hub_forms


def _offsets(text):
    """ one token per character -- token index = character index """
    return [(i, i + 1) for i in range(len(text))]


def test_longest_wins_and_find():
    table = {('john', 'smith'): 'A', ('john', 'smith', 'jr'): 'B', ('smith',): 'C'}
    c = find(['john', 'smith', 'jr', 'x'], table, 3)
    kept, dropped = longest_wins(c)
    assert kept == [(0, 3, 'B')] and dropped == 2


def test_doc_counts_hub_window_own():
    fo = {'Q1': forms('John Smith (footballer)', 'John Smith', ['Johnny Smith'], []),
          'Q2': forms('John Smith (politician)', 'John Smith', ['Senator Smith'], []),
          'Q3': forms('Ann Lee', 'Ann Lee', [], [])}
    m = Matcher(fo, hub_forms(fo), {'Q350': [('cambridge',)], 'Q84': [('london',)]})
    text = 'Johnny Smith was born in Cambridge. John Smith left. ' + 'z' * 300 + ' Ann Lee lived in London, far from Cambridge.'
    w, t = words_of(text, _offsets(text))
    r = doc_counts(w, t, m, {'Q1': {'p19': 'Q350'}, 'Q2': {'p19': 'Q84'}, 'Q3': {'p19': 'Q350'}}, own='Q2', attested_own=('p19',))
    assert r['ent'] == {'Q1', 'Q2', 'Q3'} and r['hub'] == {'Q1', 'Q2'} and r['hub_mentions'] == 1
    assert ('Q1', 'p19') in r['fact']                     # Cambridge 25 characters (tokens) after "Johnny Smith"
    assert ('Q2', 'p19') in r['fact']                     # own article
    assert ('Q3', 'p19') in r['fact']                     # Cambridge within 128 of "Ann Lee"
    r2 = doc_counts(w, t, m, {'Q3': {'p19': 'Q350'}}, window=10)
    assert ('Q3', 'p19') not in r2['fact']
    c = Counters()
    c.add(r)
    c.add(r2)
    assert c.n_ent['Q3'] == 2 and c.n_hub['Q1'] == 2 and c.n_fact[('Q1', 'p19')] == 1 and c.docs == 2


def test_buckets():
    assert [bucket(n) for n in (0, 1, 2, 3, 4, 10, 11, 30, 31, 100, 101, 5000)] == \
        ['0', '1', '2-3', '2-3', '4-10', '4-10', '11-30', '11-30', '31-100', '31-100', '>100', '>100']


def test_hashed_matcher_equals_dict_matcher():
    from data.phase4b.counts import HashedMatcher
    fo = {'Q1': forms('John Smith (footballer)', 'John Smith', ['Johnny Smith'], []),
          'Q2': forms('John Smith (politician)', 'John Smith', ['Senator Smith'], []),
          'Q3': forms('Ann Lee', 'Ann Lee', [], [])}
    vf = {'Q350': [('cambridge',)], 'Q84': [('london',)], 'Q85': [('london',)]}
    text = 'Johnny Smith was born in Cambridge. John Smith left London. ' + 'z' * 300 + ' Ann Lee Jones lived in London.'
    w, t = words_of(text, _offsets(text))
    sc = {'Q1': {'p19': 'Q350'}, 'Q2': {'p19': 'Q84'}, 'Q3': {'p19': 'Q85'}}
    a = doc_counts(w, t, Matcher(fo, hub_forms(fo), vf), sc)
    hm = HashedMatcher(fo, hub_forms(fo), vf)
    b = doc_counts(w, t, hm, sc)
    assert a == b and ('Q3', 'p19') in b['fact']
    lab = doc_counts(w, t, hm, sc, labels={'Q1': ('john', 'smith'), 'Q3': ('ann', 'lee')})
    assert lab['label_mentions'] == 1 and lab['mentions'] == 2               # Johnny Smith (alias of Q1), Ann Lee (label of Q3)
    c = doc_counts(w, t, HashedMatcher(fo, hub_forms(fo), vf, others=[('ann', 'lee', 'jones')]), sc)
    assert 'Q3' not in c['ent'] and c['dropped'] == b['dropped'] + 1          # the longer outside form wins over "Ann Lee"


def test_fact_causal_counts_only_values_after_a_mention():
    """ owner 17.10 (д): N_fact_causal -- the value within the window AFTER the end of a mention; before it -- N_fact only """
    fo = {'Q3': forms('Ann Lee', 'Ann Lee', [], []), 'Q4': forms('Bob Ray', 'Bob Ray', [], [])}
    m = Matcher(fo, hub_forms(fo), {'Q350': [('cambridge',)], 'Q84': [('london',)]})
    text = 'In Cambridge lived Ann Lee. Bob Ray was born in London.'
    w, t = words_of(text, _offsets(text))
    r = doc_counts(w, t, m, {'Q3': {'p19': 'Q350'}, 'Q4': {'p19': 'Q84'}})
    assert ('Q3', 'p19') in r['fact'] and ('Q3', 'p19') not in r['fact_causal']        # Cambridge BEFORE "Ann Lee"
    assert ('Q4', 'p19') in r['fact'] and ('Q4', 'p19') in r['fact_causal']            # London after "Bob Ray"
    own = doc_counts(w, t, m, {'Q3': {'p19': 'Q350'}}, own='Q3', attested_own=('p19',))
    assert ('Q3', 'p19') in own['fact_causal']                                         # the own article -- as in N_fact
    c = Counters()
    c.add(r)
    assert c.n_fact_causal[('Q4', 'p19')] == 1 and c.n_fact_causal[('Q3', 'p19')] == 0
