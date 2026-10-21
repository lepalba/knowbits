""" data/phase4b/index.py: df only over the articles, k_min 1 for multi-word entity keys and 4 otherwise, df_max 2 %, classes """
import json

import numpy as np
import pytest

pytestmark = pytest.mark.slow                 # builds a tokenizer and runs the index workers

pytest.importorskip('tokenizers')


def test_index_4b(tmp_path):
    from data.phase4.mix import QUESTION, write
    from data.phase4.tokenizer import train
    from data.phase4b import index
    arts = [f'The river number {i} is long and wide, said the clerk.' for i in range(200)]
    arts[0] += ' Yesterday Ann Lee visited the museum. Ann Lee left.'          # multi-word entity key, 2 occurrences in 1 document -> admitted
    arts[9] += ' Yesterday Carl Moe visited the museum.'                      # multi-word entity key seen once -> not admitted (16.10 21:38)
    for i in (1, 2, 3):
        arts[i] += ' The zorbl was found.'                          # lower key, df 3 -> not admitted
    for i in (4, 5, 6, 7):
        arts[i] += ' The quux was found.'                           # lower key, df 4 -> admitted
    for i in (8,):
        arts[i] += ' They went to Paris today.'                                 # one-word entity key, df 1 -> not admitted
    qa = ['Q: Where was Bob Ray born?\nA: Paris.'] * 5               # QA only -> df 0 over the articles -> not admitted
    tok = train(arts + qa, str(tmp_path / 'tok.json'), vocab=400)
    write(str(tmp_path / 'mix'), tok, [np.array(tok.encode(a), dtype=np.uint16) for a in arts],
          [np.array(tok.encode('val text'), dtype=np.uint16)], [], [(np.array(tok.encode(q), dtype=np.uint16), -1, 0) for q in qa], 1)
    d = np.load(tmp_path / 'mix' / 'docs.npz')
    assert (d['source'] == QUESTION).sum() == 5
    json.dump({'labels': {'Q1': ['ann', 'lee'], 'Q2': ['bob', 'ray']}, 'names': [['ann', 'lee'], ['bob', 'ray']], 'values': [['paris']]},
              open(tmp_path / 'forms.json', 'w'))
    assert index.main([str(tmp_path / 'mix'), '--tokenizer', str(tmp_path / 'tok.json'), '--forms', str(tmp_path / 'forms.json'),
                       '--workers', '2', '--chunk-tokens', '5000']) == 0
    info = json.load(open(tmp_path / 'mix' / 'index_r1.json'))
    z = np.load(tmp_path / 'mix' / 'index_r1.npz')
    from wordkeys import Lexicon
    lex = Lexicon.load(str(tmp_path / 'mix' / 'index_r1_lex.npz'))
    codes = index.form_codes([('ann', 'lee'), ('bob', 'ray'), ('zorbl',), ('quux',), ('paris',), ('river',), ('carl', 'moe')], lex)
    adm = set(z['codes'].tolist())
    assert codes[('ann', 'lee')] in adm and codes[('quux',)] in adm
    assert codes[('zorbl',)] not in adm and codes[('paris',)] not in adm and codes[('river',)] not in adm   # river: df 200 > 2 %
    assert codes.get(('bob', 'ray')) not in adm and codes[('carl', 'moe')] not in adm
    assert info['m_ent'] == 2 and info['k_other'] == 4 and info['rule'] == 'occurrences' and info['tried'][0]['m_ent'] == 2
    assert info['labels_with_full_row'] == 1 and info['n_qa_docs'] == 5 and info['m_ent'] == 2
    assert info['by_class']['names'] >= 1 and info['entity_multi_rows_df1'] >= 1


def test_form_codes_maps_the_lexicon_once():
    """ 16.10: alias_remap calls form_codes per entity -- the word -> id map of the lexicon must be built once, not per call """
    from data.phase4b import index

    class Lex:
        reads = 0

        @property
        def strings(self):
            Lex.reads += 1
            return ['ann', 'lee', 'bob']
    lex = Lex()
    a = index.form_codes([('ann', 'lee')], lex)
    b = index.form_codes([('ann', 'lee'), ('bob',), ('zed',)], lex)
    assert Lex.reads == 1 and a[('ann', 'lee')] == b[('ann', 'lee')] and ('zed',) not in b and ('bob',) in b


def test_admission_by_occurrences_owner_1610():
    """ owner 16.10 21:38: multi-word entity keys by occurrences in the articles (>= 2, then 3), others by df (4 -> 8 -> 16 -> 32);
    the steps record rows and the labels losing their row """
    import numpy as np
    from data.phase4 import index as p4
    from data.phase4b import index
    # 4 multi-word entity keys: df 1 with 1 / 2 / 3 / 5 occurrences; 4 lower one-word keys: df 5, 10, 20, 40
    codes = np.array([(i << 2) | 2 for i in range(4)] + [((10 + i) << 2) | 1 for i in range(4)], dtype=np.int64)
    shape = np.array([p4.SHAPE_ENTITY] * 4 + [p4.SHAPE_LOWER] * 4)
    df = np.array([1, 1, 1, 1, 5, 10, 20, 40])
    occ = np.array([1, 2, 3, 5, 9, 19, 39, 79])
    kcls = np.array([3] * 4 + [4] * 4)
    ent = (shape == p4.SHAPE_ENTITY) & ((codes & 3) >= 2)
    labels = [codes[0], codes[1], codes[1]]                              # three stand entities; two share a label
    m, ko, ok, tried = index.choose_admission(codes, df, occ, shape, 10_000, kcls, ent, labels, max_rows=7)
    assert (m, ko) == (2, 4) and ok.sum() == 7 and not ok[0] and tried[0]['labels_losing_row'] == 1      # the once-seen pair -- out
    m, ko, ok, tried = index.choose_admission(codes, df, occ, shape, 10_000, kcls, ent, labels, max_rows=5)
    assert (m, ko) == (2, 16) and ok.sum() == 5 and [t['k_other'] for t in tried] == [4, 8, 16]
    m, ko, ok, tried = index.choose_admission(codes, df, occ, shape, 10_000, kcls, ent, labels, max_rows=3)
    assert (m, ko) == (3, 32) and ok.sum() == 3 and tried[-1]['labels_losing_row'] == 3 and tried[-1]['by_class']['lower'] == 1
