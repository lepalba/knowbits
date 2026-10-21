""" data/phase4b/facts.py: attestation (weak / strict P569), scored values, forms and the hub rule """
from data.phase4b.facts import alias_table, attest, contains, forms, hub_forms, norm_words, scored


def test_norm_words_and_contains():
    assert norm_words("Jean-Paul Sartre's  École") == ('jeanpaul', "sartres", 'école')
    assert contains(norm_words('He was born in New York City.'), norm_words('new york'))
    assert not contains(norm_words('He was born in Newark.'), norm_words('New York'))


def test_attest_weak_strict_and_multivalued():
    text = ('Douglas Adams (11 March 1952 – 2001) was an English author. ' + 'x ' * 200 +
            'He lived in Cambridge and was a citizen of the UK. He was born in 1953 too.')
    facts = {'p569': ['1950', '1952'], 'p19': ['Q350', 'Q84'], 'p27': ['Q174193', 'Q145'], 'p106': ['Q36180']}
    names = {'Q350': ['Cambridge'], 'Q84': ['London'], 'Q145': ['United Kingdom', 'UK'], 'Q174193': ['United Kingdom of Great Britain and Ireland'],
             'Q36180': ['writer', 'author']}
    a = attest(text, facts, names)
    assert a['p569'] == {'attested': ['1952'], 'strict': True, 'n_values': 2}
    assert a['p19']['attested'] == ['Q350'] and a['p27']['attested'] == ['Q145'] and a['p106']['attested'] == ['Q36180']
    assert scored(a['p27']) == 'Q145' and scored({'attested': []}) is None
    late = attest('x ' * 200 + 'born 1952', {'p569': ['1952']}, {})
    assert late['p569'] == {'attested': ['1952'], 'strict': False, 'n_values': 1}
    assert attest('in 19521 and 11952', {'p569': ['1952']}, {})['p569']['attested'] == []


def test_forms_and_hubs():
    f1 = forms('John Smith (footballer)', 'John Smith', ['Johnny Smith'], ['J. Smith'])
    assert f1 == sorted({('john', 'smith'), ('johnny', 'smith'), ('j', 'smith')})
    f2 = forms('John Smith (politician)', 'John Smith', [], ['John Q. Smith'])
    hubs = hub_forms({'Q1': f1, 'Q2': f2})
    assert hubs == {('john', 'smith'): ['Q1', 'Q2']}
    t = alias_table({'Q1': f1, 'Q2': f2})
    assert ('john', 'smith') not in t and t[('johnny', 'smith')] == 'Q1' and t[('john', 'q', 'smith')] == 'Q2'


def test_alias_remap_merges_forms_to_the_label_row():
    import numpy as np
    from data.phase4b.index import alias_remap, form_codes
    from wordkeys import Lexicon
    lex = Lexicon([11, 12, 13, 14], [0, 1, 2, 3], ['ann', 'annie', 'lee', 'smith'])
    fc = form_codes([('ann', 'lee'), ('annie', 'lee'), ('lee',), ('smith',)], lex)
    codes = np.sort(np.array(list(fc.values()), dtype=np.int64))
    row = {f: int(np.searchsorted(codes, c)) for f, c in fc.items()}
    remap, st = alias_remap(codes, lex, {'Q1': [('ann', 'lee'), ('annie', 'lee'), ('lee',)], 'Q2': [('smith',)]},
                            {('lee',): ['Q1', 'Q9']}, {'Q1': ('ann', 'lee'), 'Q2': ('smith',)})
    assert remap[row[('annie', 'lee')]] == row[('ann', 'lee')]
    assert remap[row[('lee',)]] == row[('lee',)] and remap[row[('smith',)]] == row[('smith',)]   # a hub stays its own row
    assert st == {'entities_with_rows': 2, 'admitted_forms': 3, 'rows_merged': 1}


def test_label_of_falls_back_to_the_title():
    """ owner 16.10: the English label, else the article title without the trailing parenthetical """
    from data.phase4b.facts import label_of
    assert label_of('John Smith (footballer)', 'John Smith') == 'John Smith'
    assert label_of('Sadio Camara (footballer, born 1997)', '') == 'Sadio Camara'
    assert label_of('Ron Artest III', '  ') == 'Ron Artest III'
