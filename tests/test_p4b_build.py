""" executables/python/p4b_build.py end to end on a tiny raw directory in the real formats (parquet, QLever TSV, enwiki SQL) """
import gzip
import json
import os
import pickle
import sys

import numpy as np
import pytest

pytestmark = pytest.mark.slow
pa = pytest.importorskip('pyarrow')
pytest.importorskip('tokenizers')
import pyarrow.parquet as pq                                            # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'executables', 'python'))
E = 'http://www.wikidata.org/entity/'


def _tsv(path, header, rows):
    path.write_text(header + '\n' + ''.join('\t'.join(r) + '\n' for r in rows), encoding='utf-8')


def _raw(tmp):
    raw = tmp / 'raw'
    wp = raw / 'wikipedia' / '20231101.en'
    wp.mkdir(parents=True)
    people = [(f'Q{100 + i}', f'Person{chr(65 + i % 26)} Surname{i}') for i in range(40)]
    arts = []
    for i, (q, name) in enumerate(people):
        arts.append((name, f'{name} (born {1900 + i}) was a writer from Cambridge. ' + ' '.join(f'Filler{j}' for j in range(30)) +
                     f' {name} lived in Cambridge.'))
    for j in range(160):
        mention = people[j % 7][1]
        arts.append((f'Topic {j}', f'The topic {j} is discussed. Here {mention} wrote about it near Cambridge. ' +
                     ' '.join(f'word{j}x{k}' for k in range(40))))
    half = len(arts) // 2
    for k, part in enumerate((arts[:half], arts[half:])):
        pq.write_table(pa.table({'id': [str(i) for i in range(len(part))], 'url': ['u'] * len(part),
                                 'title': [t for t, _ in part], 'text': [x for _, x in part]}), str(wp / f'train-{k:05d}-of-00002.parquet'))
    _tsv(raw / 'people.tsv', '?p\t?title\t?label', [[f'<{E}{q}>', f'"{n}"@en', '' if i % 10 == 3 else f'"{n}"@en']   # no label: title (16.10)
                                                     for i, (q, n) in enumerate(people)])
    _tsv(raw / 'aliases.tsv', '?p\t?alias', [[f'<{E}{people[0][0]}>', '"PA Zero"@en']])
    _tsv(raw / 'p569.tsv', '?p\t?v', [[f'<{E}{q}>', f'{1900 + i}-01-01T00:00:00Z'] for i, (q, _) in enumerate(people)])
    _tsv(raw / 'p19.tsv', '?p\t?v', [[f'<{E}{q}>', f'<{E}Q350>'] for q, _ in people])
    _tsv(raw / 'p27.tsv', '?p\t?v', [])
    _tsv(raw / 'p106.tsv', '?p\t?v', [[f'<{E}{q}>', f'<{E}Q36180>'] for q, _ in people])
    _tsv(raw / 'values.tsv', '?v\t?label', [[f'<{E}Q350>', '"Cambridge"@en'], [f'<{E}Q36180>', '"writer"@en']])
    _tsv(raw / 'valalias.tsv', '?v\t?alias', [])
    with gzip.open(raw / 'enwiki-latest-page.sql.gz', 'wt') as f:
        f.write("INSERT INTO `page` VALUES (900,0,'P_Zero','',1,0,0.1,'x','x',1,2,'wikitext',NULL);\n")
    with gzip.open(raw / 'enwiki-latest-redirect.sql.gz', 'wt') as f:
        f.write(f"INSERT INTO `redirect` VALUES (900,0,'{people[0][1].replace(' ', '_')}','','');\n")
    return raw


def test_build_end_to_end(tmp_path, monkeypatch):
    import p4b_build as b
    raw = _raw(tmp_path)
    out = tmp_path / 'p4b'
    monkeypatch.setattr(b, 'TRAIN_TOKENS', 15_000)
    monkeypatch.setattr(b, 'VAL_TOKENS', 500)
    monkeypatch.setattr(b, 'SLICE_CHARS', 20_000)
    import data.phase4.mix as mixmod
    roots = set()
    write = mixmod.write

    def spy(out_, tok, text_tr, *rest):
        for x in text_tr:
            while x.base is not None:
                x = x.base
            roots.add(id(x))
        return write(out_, tok, text_tr, *rest)
    monkeypatch.setattr(mixmod, 'write', spy)
    for st in ('scan', 'bpe', 'select', 'tokenize', 'forms', 'count', 'split'):
        assert b.main([st, '--raw', str(raw), '--out', str(out), '--workers', '2']) == 0, st
    assert 0 < len(roots) <= len(list((out / 'tok').glob('*.npz')))    # one token array per file, not one per document (OOM 16.10)
    sel = np.load(out / 'select.npz')
    assert sel['train'].sum() > 0 and sel['val'].sum() > 0 and not (sel['train'] & sel['val']).any()
    ent = json.load(open(out / 'entities.json'))
    assert ent                                                         # some people's articles fell into the sample
    c = pickle.load(open(out / 'counts.pkl', 'rb'))
    assert all(c.n_ent[e] >= 1 for e in ent)                           # the own article counts
    assert b.main(['causal', '--raw', str(raw), '--out', str(out), '--workers', '2']) == 0          # owner 17.10 (д)
    cc = pickle.load(open(out / 'counts_causal.pkl', 'rb'))
    assert cc['n_fact'] == c.n_fact and all(cc['n_fact_causal'][k] <= v for k, v in c.n_fact.items())
    fm = pickle.load(open(out / 'forms.pkl', 'rb'))
    some = next(iter(ent))
    assert fm['scored'][some]['p569'] is not None and fm['scored'][some]['p19'] == 'Q350'
    assert all(fm['labels'][e].strip() for e in ent)                   # owner 16.10: no stand entity without a label
    nolab = [e for e in ent if (int(e[1:]) - 100) % 10 == 3]
    assert json.load(open(out / 'forms_info.json'))['labels_from_title'] == len(nolab) > 0
    for e in nolab:                                                    # no Wikidata label -> the article title
        i = int(e[1:]) - 100
        assert fm['labels'][e] == f'Person{chr(65 + i % 26)} Surname{i}'
    sp = json.load(open(out / 'split.json'))
    assert set(sp['qa']).isdisjoint(sp['test']) and sp['info']['qa_docs'] > 0
    from data.phase4.tokenizer import P4Tokenizer
    from data.phase4b import qa as qam
    docs = qam.qa_documents(set(sp['qa']), fm['labels'], fm['scored'], lambda x, v: v)
    assert docs and not any('  ' in t or '? \n' in t or ' ?' in t for _, _, t in docs)  # no QA document with an empty name
    d = np.load(out / 'mix' / 'docs.npz')
    assert (d['source'] == 2).sum() == sp['info']['qa_docs']
    from data.phase4b import index
    assert index.main([str(out / 'mix'), '--tokenizer', str(out / 'tokenizer_16k.json'), '--forms', str(out / 'forms.json'),
                       '--workers', '2', '--chunk-tokens', '20000']) == 0
    info = json.load(open(out / 'mix' / 'index_r1.json'))
    assert info['rows'] > 0 and info['n_qa_docs'] == sp['info']['qa_docs'] and info['labels'] == len(ent)
    assert b.main(['alias', '--raw', str(raw), '--out', str(out)]) == 0
    remap = np.load(out / 'mix' / 'index_alias.npz')['remap']
    assert len(remap) == info['rows'] and (remap[remap] == remap).all()            # one hop to the canonical row
    from data.phase4.loader import Keys
    k0, k1 = Keys(str(out / 'mix')), Keys(str(out / 'mix'), alias='index_alias.npz')
    import torch
    from data.phase4.tokenizer import P4Tokenizer
    tok = P4Tokenizer(str(out / 'tokenizer_16k.json'))
    x = torch.tensor([[0] + tok.encode('Here PersonA Surname0 wrote and PA Zero came.')])
    r0, r1 = k0.events(x)[0], k1.events(x)[0]
    assert ((r1 >= 0) == (r0 >= 0)).all() and torch.equal(r1[r1 >= 0], torch.as_tensor(remap)[r0[r0 >= 0]])
    import importlib.util                    # bench/ by path: executables/python/bench.py shadows the package name here
    spec = importlib.util.spec_from_file_location('p4b_alias_gate', os.path.join(ROOT, 'bench', 'p4b_alias_gate.py'))
    gate = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gate)
    small_index = gate.small_index
    si = small_index(str(out), rows=max(2, info['rows'] // 2))
    zs = np.load(out / 'mix' / 'index_r1_small.npz')
    assert si['rows'] == len(zs['codes']) <= info['rows'] and (np.diff(zs['codes']) > 0).all()
    assert len(np.load(out / 'mix' / 'index_alias_small.npz')['remap']) == len(zs['codes'])
    Keys(str(out / 'mix'), index='index_r1_small.npz', alias='index_alias_small.npz').events(x)
    tsv = tmp_path / 'popqa.tsv'
    tsv.write_text('id\tquestion\tpossible_answers\ts_pop\n1\tWhat is PersonA Surnam0 known for?\t["writing"]\t5\n'
                   '2\tWhere was PersonB Surname1 born?\t["Cambridge"]\t7\n')
    assert b.main(['r3', '--raw', str(raw), '--out', str(out), '--popqa', str(tsv)]) == 0
    st = json.load(open(out / 'mix' / 'r3_popqa.json'))
    assert st['questions'] == 2 and st['out_of_lexicon'] >= 1 and st['corrected'] <= st['out_of_lexicon']
    z = np.load(out / 'mix' / 'r3_popqa.npz')
    k2 = Keys(str(out / 'mix'))
    n0 = len(k2.lex_hash)
    k2.install(dict(zip(z['hash'].tolist(), z['id'].tolist())))
    assert len(k2.lex_hash) == n0 + len(z['hash'])
    sys.path.insert(0, os.path.join(ROOT, 'analysis'))
    import p4b_tables
    assert p4b_tables.main([str(out)]) == 0
    tb = json.load(open(out / 'tables.json'))
    assert tb['attested']['p569']['attested'] == tb['p569']['weak'] and tb['attested']['p27']['with_wikidata_fact'] == 0
    assert sum(v['n'] for k, v in tb['by_person'].items() if k != 'no_attested_fact') + tb['by_person']['no_attested_fact'] == tb['entities']
    lr = tb['label_row_by_person_bucket']                              # owner 16.10 21:38: stand entities with / without the full-label row
    assert sum(sum(v.values()) for v in lr.values()) == sum(v['n'] for k, v in tb['by_person'].items() if k != 'no_attested_fact')


def test_train_and_eval_4b(tmp_path, monkeypatch):
    """ the 4b mix trains with train_p4 (eval_bios False: val only) for A and M-std-al, and analysis/p4b_eval.py evaluates both """
    import subprocess
    import p4b_build as b
    raw = _raw(tmp_path)
    out = tmp_path / 'p4b'
    monkeypatch.setattr(b, 'TRAIN_TOKENS', 15_000)
    monkeypatch.setattr(b, 'VAL_TOKENS', 500)
    monkeypatch.setattr(b, 'SLICE_CHARS', 20_000)
    for st in ('scan', 'bpe', 'select', 'tokenize', 'forms', 'count', 'split'):
        assert b.main([st, '--raw', str(raw), '--out', str(out), '--workers', '2']) == 0, st
    from data.phase4b import index
    assert index.main([str(out / 'mix'), '--tokenizer', str(out / 'tokenizer_16k.json'), '--forms', str(out / 'forms.json'),
                       '--workers', '2', '--chunk-tokens', '20000']) == 0
    assert b.main(['alias', '--raw', str(raw), '--out', str(out)]) == 0
    env = dict(os.environ, KNOWBITS_OUT_ROOT=str(tmp_path), CUDA_VISIBLE_DEVICES='')
    common = dict(mix_dir=str(out / 'mix'), tokenizer=str(out / 'tokenizer_16k.json'), n_layer=1, loop_iters=1, n_embd=32, n_head=2,
                  block_size=128, vocab_size=16384, batch_tokens=256, micro_batch=2, max_steps=2, log_every=1, eval_bios=False, popqa=False,
                  save_ckpt=True)
    for name, kw in (('A', dict(mem_mode='none')), ('Mal', dict(mem_mode='param', mem_alias='index_alias.npz'))):
        args = common | kw | {'out_dir': name}
        cmd = [sys.executable, os.path.join(ROOT, 'executables/python/train_p4.py')] + [f'--{k}={v}' for k, v in args.items()]
        p = subprocess.run(cmd, capture_output=True, text=True, env=env, cwd=ROOT)
        assert p.returncode == 0, p.stdout[-2000:] + p.stderr[-3000:]
        r = json.load(open(tmp_path / name / 'result.json'))
        assert r['val_loss'] is not None and 'by_class' not in r
        p = subprocess.run([sys.executable, os.path.join(ROOT, 'analysis/p4b_eval.py'), str(tmp_path / name), '--build', str(out),
                            '--raw', str(raw), '--device', 'cpu', '--pairs', '20', '--swap-pairs', '5', '--records', '--queries', '4',
                            '--k', '8'],
                           capture_output=True, text=True, env=env, cwd=ROOT)
        assert p.returncode == 0, p.stdout[-2000:] + p.stderr[-3000:]
        ev = json.load(open(tmp_path / name / 'p4b_eval.json'))
        assert ev['test']['n_fact'] and 'cloze' in ev['test']
        for part, tab in (('test', 'n_fact'), ('test', 'n_ent'), ('qa', 'n_fact'), ('test', 'cloze'), ('test', 'form_surname')):
            for cells in ev[part][tab].values():                        # both new measures in every table (owner 16.10)
                for r in cells.values():
                    k = r['k64']
                    assert k['n'] + k['skipped'] == r['greedy']['n'] <= 4 and 0 <= r['greedy']['acc'] <= 1      # pairwise -- if pairs exist
                    assert k['n'] == 0 or k['chance'] >= 1 / 8
        assert ev['measures']['k'] == 8 and ev['measures']['queries'] == 4
        assert ('swap' in ev['test']) == (name == 'Mal')
        if name == 'A':                                                  # owner 29.10: p27 on the unchanged attestation (the build against itself: all; the tiny stand may have none -- the selection is tested apart, test_p4b_p27same)
            p = subprocess.run([sys.executable, os.path.join(ROOT, 'analysis/p4b_eval.py'), str(tmp_path / name), '--build', str(out),
                                '--raw', str(raw), '--device', 'cpu', '--pairs', '20', '--queries', '4', '--k', '8', '--p27-same', str(out)],
                               capture_output=True, text=True, env=env, cwd=ROOT)
            assert p.returncode == 0, p.stdout[-2000:] + p.stderr[-3000:]
            s27 = json.load(open(tmp_path / name / 'p4b_eval_p27same.json'))['p27_same']
            assert s27['entities'] == s27['test_p27_scored'] and set(s27['test']) == {'n_fact', 'cloze'}
            assert set(s27['test']['n_fact']) <= {'p27'} and sum(s27['by_bucket'].values()) == s27['entities']
        if name == 'Mal':                                                # owner 17.10 (б): the row swap on the QA entities only
            p = subprocess.run([sys.executable, os.path.join(ROOT, 'analysis/p4b_eval.py'), str(tmp_path / name), '--build', str(out),
                                '--raw', str(raw), '--device', 'cpu', '--swap-pairs', '5', '--swap-part', 'qa'],
                               capture_output=True, text=True, env=env, cwd=ROOT)
            assert p.returncode == 0, p.stdout[-2000:] + p.stderr[-3000:]
            json.dump({'groups': [['1'], ['2-3'], ['4-10', '11-30', '31-100', '>100']], 'name': {}}, open(out / 'bins.json', 'w'))
            p = subprocess.run([sys.executable, os.path.join(ROOT, 'analysis/p4b_strata.py'), str(tmp_path / 'A'), str(tmp_path / name),
                                '--build', str(out), '--raw', str(raw), '--device', 'cpu', '--queries', '3', '--swap-pairs', '2'],
                               capture_output=True, text=True, env=env, cwd=ROOT)                # owner 17.10 (г)
            assert p.returncode == 0, p.stdout[-2000:] + p.stderr[-3000:]
            stj = json.load(open(tmp_path / name / 'strata.json'))
            assert stj['cells'] and all(set(v) == {'A', 'M'} and v['A']['queries'] == v['M']['queries'] for v in stj['cells'].values())
            assert 'swap_t3' in stj
            sys.path.insert(0, os.path.join(ROOT, 'analysis'))
            import p4b_causal                                            # owner 17.10 (д)
            if not (out / 'counts_causal.pkl').exists():
                import p4b_build as bb
                assert bb.main(['causal', '--raw', str(raw), '--out', str(out), '--workers', '2']) == 0
            assert p4b_causal.main(['--build', str(out), '--strata', str(tmp_path / name / 'strata.json')]) == 0
            cz = json.load(open(out / 'causal.json'))
            assert set(cz['by_attr']) and 'gap_by_causal' in cz
            p = subprocess.run([sys.executable, os.path.join(ROOT, 'analysis/p4b_value_diff.py'), str(tmp_path / 'A'), str(tmp_path / name),
                                '--build', str(out), '--raw', str(raw), '--device', 'cpu', '--per-bucket', '4', '--block', '256'],
                               capture_output=True, text=True, env=env, cwd=ROOT)                # owner 17.10 (е)
            assert p.returncode == 0, p.stdout[-2000:] + p.stderr[-3000:]
            vd = json.load(open(tmp_path / name / 'value_diff.json'))
            cell = next(iter(vd['by_bucket'].values()))
            assert cell['value']['n'] > 0 and cell['window']['n'] > 0 and sum(cell[k]['n'] for k in ('value', 'window', 'outside')) == cell['tokens']
            sq = json.load(open(tmp_path / name / 'p4b_swap_qa.json'))
            assert sq['part'] == 'qa' and sq['swap'] and all(0 <= v['row_share'] <= 1 or v['n'] == 0 for c in sq['swap'].values() for v in c.values())
