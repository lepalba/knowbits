"""
executables/python/train_p4.py on the CPU, a tiny stand: the modes none / param / cardstore (delay 0 and 1) train and evaluate; a
memory run is deterministic (the same losses twice); the delayed update gives different losses from the exact one. The bus itself
(host store, side stream) needs a card -- the identity test (a) runs on a GPU.
"""

import json
import os
import subprocess
import sys

import pytest

pytestmark = pytest.mark.slow                 # integration run: full suite only (pytest tests/ -m ""), owner 15.10

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

pytest.importorskip('tokenizers')
pa = pytest.importorskip('pyarrow')
import pyarrow.parquet as pq                                            # noqa: E402

from data.phase4 import index, mix                                       # noqa: E402
from data.phase4.stand import Stand, write_people                        # noqa: E402
from data.phase4.tokenizer import train                                  # noqa: E402


@pytest.fixture(scope='module')
def built(tmp_path_factory):
    tmp = tmp_path_factory.mktemp('p4t')
    texts = [f'Document {i} says that the Amazon River and photosynthesis matter; the river is long.' for i in range(400)]
    pq.write_table(pa.table({'text': texts}), str(tmp / 't.parquet'))
    write_people(str(tmp / 'stand'), ((10, 60), (30, 40)))
    s = Stand(str(tmp / 'stand'))
    train(texts + [t for _, _, t in list(s.bios())[:300]], str(tmp / 'tok.json'), vocab=700)
    mix.main(['--stand', str(tmp / 'stand'), '--tokenizer', str(tmp / 'tok.json'), '--text', str(tmp / 't.parquet'),
              '--text-tokens', '3000', '--val-tokens', '600', '--n-eval', '10', '--out', str(tmp / 'mix')])
    index.main([str(tmp / 'mix'), '--stand', str(tmp / 'stand'), '--tokenizer', str(tmp / 'tok.json'), '--workers', '2',
                '--chunk-tokens', '20000'])
    return tmp


def run(built, name, **kw):
    args = dict(mix_dir=str(built / 'mix'), tokenizer=str(built / 'tok.json'), out_dir=name, n_layer=1, loop_iters=2, n_embd=64,
                n_head=2, block_size=64, vocab_size=704, batch_tokens=256, micro_batch=2, max_steps=3, log_every=1,
                n_eval_pairs=6, eval_at_end=False, save_ckpt=False, popqa=False, eval_loop_iters=(2,)) | kw
    cmd = [sys.executable, os.path.join(ROOT, 'executables/python/train_p4.py')] + [f'--{k}={v}' for k, v in args.items()]
    env = dict(os.environ, KNOWBITS_OUT_ROOT=str(built), CUDA_VISIBLE_DEVICES='')
    p = subprocess.run(cmd, capture_output=True, text=True, env=env, cwd=ROOT)
    assert p.returncode == 0, p.stdout[-2000:] + p.stderr[-3000:]
    return json.load(open(built / name / 'result.json'))


def test_modes(built):
    a = run(built, 'none', mem_mode='none', max_steps=2)
    p = run(built, 'param', mem_mode='param', eval_at_end=True, n_swap=5, block_size=256, batch_tokens=512, max_steps=2)
    c1 = run(built, 'card1', mem_mode='cardstore', eval_at_end=True, n_swap=5, block_size=256, batch_tokens=1024)
    c2 = run(built, 'card2', mem_mode='cardstore', block_size=256, batch_tokens=1024)
    d1 = run(built, 'delay', mem_mode='cardstore', mem_row_delay=1, block_size=256, batch_tokens=1024)
    assert len(a['losses']) == 2 and all(x == x for x in a['losses'])
    assert c1['losses'] == c2['losses']                     # deterministic
    assert d1['losses'][:2] == c1['losses'][:2] and d1['losses'] != c1['losses']
    assert set(c1['by_class']) == {'10', '30'} and 'kappa_by_T' in c1['by_class']['10']
    import csv
    log = list(csv.DictReader(open(built / 'card1' / 'log.csv')))
    assert log[0]['m_norm_bios'] != '' and log[0]['alpha_bios'] != ''       # the diagnostics of M (owner 11.10)
    for r in (c1, p):
        sw = r['by_class']['10']['swap']
        assert sw['swapped_per_person'] > 0 and abs(sum(sw['all'].values()) - 1) < 1e-6


def test_engram_keys_arm(built):
    """ arm G (owner 13.10): the same training with the R0 keys in the Engram form instead of the index trains and evaluates, with the R0
    swap over the BPE n-grams inside the name (the bus determinism -- test_modes) """
    g = run(built, 'g1', mem_mode='cardstore', mem_keys='engram', mem_rows=997, eval_at_end=True, n_swap=5, block_size=256,
            batch_tokens=1024)
    assert all(x == x for x in g['losses'])
    assert set(g['by_class']) == {'10', '30'} and all('swap' in v for v in g['by_class'].values())


def test_r1_plus_engram_arm(built):
    """ arm M+G (owner 15.10): both key sets, one gate; trains, logs the R1 / G parts, evaluates with the three swaps """
    g = run(built, 'mg', mem_mode='cardstore', mem_keys='r1+engram', mem_rows=997, eval_at_end=True, n_swap=5, block_size=256,
            batch_tokens=1024)
    assert all(x == x for x in g['losses'])
    cell = g['by_class']['10']
    assert {'swap', 'swap_r1', 'swap_g'} <= set(cell)
    import csv
    rows = list(csv.DictReader(open(built / 'mg' / 'log.csv')))
    assert rows[0]['g_share_bios'] != '' and 0.0 <= float(rows[0]['g_share_bios']) <= 1.0


def test_param_row_recipe_and_dv(built):
    """ the 2x2 of the row recipe x d_v (owner 15.10): 'param' with d_v = 16 < n_embd, rows N(0, 1), lr x5 on the backbone's schedule """
    import torch
    r = run(built, 'p2x2', mem_mode='param', mem_dim=16, mem_init_std=1.0, mem_row_lr_mult=5.0, eval_at_end=True, n_swap=5,
            block_size=256, batch_tokens=512, max_steps=2, save_ckpt=True)
    assert all(x == x for x in r['losses'])
    cfg = json.load(open(built / 'p2x2' / 'config.json'))
    assert cfg['mem_dim'] == 16 and cfg['mem_row_lr_mult'] == 5.0
    ck = torch.load(built / 'p2x2' / 'ckpt.pt', map_location='cpu', weights_only=False)
    t = [v for k, v in ck['model'].items() if k.endswith('memory.table')][0]
    assert t.shape[1] == 16 and ck['model_args']['mem_dim'] == 16
    assert r['by_class']['10']['swap']['swapped_per_person'] > 0


def test_token_diff(built):
    """ diagnostic (в′): per-token losses of a run without and with memory on held-out FineWeb and fresh bioS renderings, by axes """
    run(built, 'tdA', mem_mode='none', block_size=256, batch_tokens=512, max_steps=2, save_ckpt=True)
    run(built, 'tdM', mem_mode='param', block_size=256, batch_tokens=512, max_steps=2, save_ckpt=True)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='')
    p = subprocess.run([sys.executable, os.path.join(ROOT, 'analysis/p4_token_diff.py'), str(built / 'tdA'), str(built / 'tdM'),
                        '--device', 'cpu', '--docs', '4', '--per-class', '2'], capture_output=True, text=True, env=env, cwd=ROOT)
    assert p.returncode == 0, p.stdout[-2000:] + p.stderr[-3000:]
    r = json.load(open(built / 'tdM' / 'token_diff.json'))
    for nm in ('fineweb', 'bios'):
        al = r[nm]['all']['all']
        assert al['n'] > 0 and abs(al['delta_mean'] - (al['loss_A'] - al['loss_M'])) < 1e-9
        assert sum(v['n'] for v in r[nm]['A'].values()) == al['n'] == sum(v['n'] for v in r[nm]['C'].values())
        assert abs(sum(v['delta_share'] for v in r[nm]['A'].values()) - 1) < 1e-6
    assert set(r['bios']['D']) <= {'template', 'name', 'value'} and {'name', 'value'} <= set(r['bios']['D'])
    assert os.path.getsize(built / 'tdM' / 'token_diff_netdiff_fineweb.csv') > 0


def test_kreal_precheck(built):
    """ phase 4b: the κ-real pre-check runs on a run without and with memory (param) and writes the verdict fields """
    run(built, 'krA', mem_mode='none', block_size=256, batch_tokens=512, max_steps=2, save_ckpt=True, eval_at_end=True, n_swap=2)
    run(built, 'krM', mem_mode='param', block_size=256, batch_tokens=512, max_steps=2, save_ckpt=True, eval_at_end=True, n_swap=2)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='')
    p = subprocess.run([sys.executable, os.path.join(ROOT, 'analysis/p4b_kreal_precheck.py'), str(built / 'krA'), str(built / 'krM'),
                        '--device', 'cpu', '--pairs', '20'], capture_output=True, text=True, env=env, cwd=ROOT)
    assert p.returncode == 0, p.stdout[-2000:] + p.stderr[-3000:]
    r = json.load(open(built / 'krM' / 'kreal_precheck.json'))
    assert set(r['verdict']) >= {'monotone_A', 'monotone_M', 'gap10_ge_20', 'gap_all_ge_0'}
    c = r['A']['by_class']['10']
    assert -1 <= c['bio']['kappa'] <= 1 and c['bio']['n'] > 0 and 'recall_mean' in c and 'qa' in c


def test_popqa_format(built, tmp_path):
    """ PopQA by seed (owner 16.10): raw continuations, hits, empty / cut shares on a run with memory """
    run(built, 'pqM', mem_mode='param', block_size=256, batch_tokens=512, max_steps=2, save_ckpt=True)
    tsv = tmp_path / 'p.tsv'
    tsv.write_text('id\tquestion\tpossible_answers\ts_pop\n1\tWhat is the Amazon?\t["river"]\t5\n2\tWho is X?\t["y"]\t7\n')
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='')
    p = subprocess.run([sys.executable, os.path.join(ROOT, 'analysis/p4_popqa_format.py'), str(built / 'pqM'), '--device', 'cpu',
                        '--data', str(tsv)], capture_output=True, text=True, env=env, cwd=ROOT)
    assert p.returncode == 0, p.stdout[-2000:] + p.stderr[-3000:]
    r = json.load(open(built / 'pqM' / 'popqa_format.json'))
    assert r['n'] == 2 and len(r['answers']) == 2 and 0 <= r['empty_share'] <= 1 and 0 <= r['cut_share'] <= 1
    p = subprocess.run([sys.executable, os.path.join(ROOT, 'analysis/p4_popqa_format.py'), str(built / 'pqM'), '--device', 'cpu',
                        '--data', str(tsv), '--fixed'], capture_output=True, text=True, env=env, cwd=ROOT)
    assert p.returncode == 0, p.stdout[-2000:] + p.stderr[-3000:]
    r = json.load(open(built / 'pqM' / 'popqa_fixed.json'))
    assert r['fixed'] and r['n'] == 2 and set(r['by_quartile']) == {'q1', 'q2', 'q3', 'q4'}
    assert r['empty_share'] == 0                                         # the first new token is never blank (owner 16.10)


def test_kreal_precheck_k64(built):
    """ owner 16.10: the pre-check with κ-real@k and the greedy extraction; the verdict per measure and the main measure """
    for r, mode in (('krA', 'none'), ('krM', 'param')):
        if not os.path.exists(built / r / 'result.json'):
            run(built, r, mem_mode=mode, block_size=256, batch_tokens=512, max_steps=2, save_ckpt=True, eval_at_end=True, n_swap=2)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='')
    p = subprocess.run([sys.executable, os.path.join(ROOT, 'analysis/p4b_kreal_precheck.py'), str(built / 'krA'), str(built / 'krM'),
                        '--device', 'cpu', '--pairs', '0', '--k', '8', '--queries', '3'], capture_output=True, text=True, env=env, cwd=ROOT)
    assert p.returncode == 0, p.stdout[-2000:] + p.stderr[-3000:]
    r = json.load(open(built / 'krM' / 'kreal_precheck_k64.json'))
    v = r['verdict']
    assert v['k'] == 8 and {'k64', 'greedy', 'main', 'pass'} <= set(v) and v['main'] in ('k64', 'greedy', None)
    assert v['pass'] == (v['main'] is not None) and (v['main'] == 'k64') == v['k64']['pass']
    assert v['k64']['pass'] or (v['main'] == 'greedy') == v['greedy']['pass']
    c = r['A']['by_class']['10']['bio']
    assert -1 <= c['k64'] <= 1 and 0 <= c['greedy'] <= 1 and c['n_queries'] == 18 and 'kappa' not in c


def test_wgrad_arm(built):
    """ owner 17.10, arm M-std-al-w: w ≡ 1 -- bitwise the arm without w; w ≡ 0 -- the rows are not updated; the real w trains """
    import torch
    kw = dict(mem_mode='cardstore', block_size=256, batch_tokens=1024, save_ckpt=True)
    base = run(built, 'w_base', **kw)
    one = run(built, 'w_one', mem_wgrad=True, mem_wgrad_const=1.0, **kw)
    assert one['losses'] == base['losses']
    zero3 = run(built, 'w_zero3', mem_wgrad=True, mem_wgrad_const=0.0, **kw)
    zero1 = run(built, 'w_zero1', mem_wgrad=True, mem_wgrad_const=0.0, **(kw | {'max_steps': 1}))
    r3, r1, rb = (torch.load(built / n / 'rows.pt')['rows'] for n in ('w_zero3', 'w_zero1', 'w_base'))
    assert torch.equal(r3, r1) and not torch.equal(r3, rb)                      # no update with w ≡ 0; the arm without w moves its rows
    # the owner's parameters of 18.10: weight 0.02 (the top-k scaled to the tiny vocabulary of 704: 8000 would make every token rare)
    real = run(built, 'w_real', mem_wgrad=True, mem_wgrad_low=0.02, mem_wgrad_top=200, **kw)
    assert real['losses'][0] == base['losses'][0] and real['losses'] != base['losses'] and len(zero3['losses']) == 3
    cfg = json.load(open(built / 'w_real' / 'config.json'))
    assert cfg['mem_wgrad'] and cfg['mem_wgrad_low'] == 0.02 and cfg['mem_wgrad_top'] == 200


def test_entity_cover(built):
    """ Keys.entity_cover: tokens inside an admitted ENTITY key occurrence (a stand name is admitted -- its tokens are covered) """
    import numpy as np
    import torch
    from data.phase4.loader import Keys
    from data.phase4.tokenizer import P4Tokenizer
    from data.phase4.stand import Stand
    tok = P4Tokenizer(str(built / 'tok.json'))
    k = Keys(str(built / 'mix'))
    name = Stand(str(built / 'stand')).people[0].name
    ids = [0] + tok.encode('Yesterday ' + name + ' came, and the river is long.')
    cov = k.entity_cover(torch.tensor([ids]))[0]
    n_ids = len(tok.encode(' ' + name))
    start = len(tok.encode('Yesterday'))
    assert cov[1 + start:1 + start + n_ids].all() and not cov[0] and cov.shape == (len(ids),)
    assert not cov[-3:].any()                                                    # "is long." -- lower case / punctuation
    del np


def test_wgrad_on_rows_only(built):
    """ owner 18.10, arm M-std-al-wm: the mask only on the gradient into the sum of rows -- w ≡ 1 bitwise the arm without w; w ≡ 0 -- the
    rows are not updated while W_o and the gate are """
    import torch
    kw = dict(mem_mode='cardstore', block_size=256, batch_tokens=1024, save_ckpt=True)
    base = run(built, 'wm_base', **kw)
    one = run(built, 'wm_one', mem_wgrad=True, mem_wgrad_at='e', mem_wgrad_const=1.0, **kw)
    assert one['losses'] == base['losses']
    run(built, 'wm_zero3', mem_wgrad=True, mem_wgrad_at='e', mem_wgrad_const=0.0, **kw)
    run(built, 'wm_zero1', mem_wgrad=True, mem_wgrad_at='e', mem_wgrad_const=0.0, **(kw | {'max_steps': 1}))
    r3, r1 = (torch.load(built / n / 'rows.pt')['rows'] for n in ('wm_zero3', 'wm_zero1'))
    assert torch.equal(r3, r1)                                                   # rows frozen
    s3, s1 = (torch.load(built / n / 'ckpt.pt')['model'] for n in ('wm_zero3', 'wm_zero1'))
    wo = [k for k in s3 if k.endswith('memory.w_o.weight')][0]
    wg = [k for k in s3 if k.endswith('memory.w_g.weight')][0]
    assert s3[wo].abs().sum() > 0 and not torch.equal(s3[wo], s1[wo]) and not torch.equal(s3[wg], s1[wg])    # the reader learns
    real = run(built, 'wm_real', mem_wgrad=True, mem_wgrad_at='e', mem_wgrad_low=0.02, mem_wgrad_top=200, **kw)
    assert real['losses'][0] == base['losses'][0] and real['losses'] != base['losses']
    assert json.load(open(built / 'wm_real' / 'config.json'))['mem_wgrad_at'] == 'e'


def test_text_only_mix_trains(built):
    """ owner 19.10, arm A-std-text: train_p4 on a text-only mix (no stand) -- val only """
    mix.main(['--tokenizer', str(built / 'tok.json'), '--text', str(built / 't.parquet'), '--text-tokens', '2500', '--val-tokens', '600',
              '--extra-text-tokens', '500', '--out', str(built / 'mix_text')])
    r = run(built, 'atext', mix_dir=str(built / 'mix_text'), mem_mode='none', eval_at_end=True, eval_bios=False, block_size=64,
            batch_tokens=256, max_steps=2)
    assert r['val_loss'] is not None and 'by_class' not in r and len(r['losses']) == 2


def test_wrap_epochs(built):
    """ owner 20.10, A-std-text-750: wrap_epochs -- max_steps beyond one epoch, the stream repeats; without it -- capped at one epoch """
    mix.main(['--tokenizer', str(built / 'tok.json'), '--text', str(built / 't.parquet'), '--text-tokens', '1200', '--val-tokens', '300',
              '--out', str(built / 'mix_wrap')])
    kw = dict(mix_dir=str(built / 'mix_wrap'), mem_mode='none', eval_at_end=False, block_size=64, batch_tokens=256)
    one = run(built, 'wrap0', max_steps=50, **kw)
    many = run(built, 'wrap1', max_steps=50, wrap_epochs=True, **kw)
    assert len(one['losses']) < 50 and len(many['losses']) == 50
    assert many['losses'][0] == one['losses'][0]                              # the same data; the schedule differs with n_steps


def test_smoke_flag(built):
    """ release (owner 21.10): smoke -- 50 steps of one sequence, val on 4 batches, out_dir + '_smoke'; the bus falls back to the card store
    on a machine without a GPU """
    try:
        run(built, 'sm', mem_mode='bus', smoke=True, block_size=64)            # the run writes to sm_smoke, not sm
    except FileNotFoundError:
        pass
    r = json.load(open(built / 'sm_smoke' / 'result.json'))
    assert len(r['losses']) == 50 and r['val_loss_smoke'] == r['val_loss_smoke'] and os.path.exists(built / 'sm_smoke' / 'result.json')
    cfg = json.load(open(built / 'sm_smoke' / 'config.json'))
    assert cfg['smoke'] and cfg['mem_mode'] == 'cardstore'


def test_stop_after(built):
    """ release reproducibility check (owner 21.10): stop_after cuts the SAME run -- its losses are a bitwise prefix of the full run's (the
    schedule over n_steps unchanged), no checkpoint, out_dir + '_repro' """
    full = run(built, 'sa_full', mem_mode='cardstore', max_steps=6, block_size=256, batch_tokens=1024)
    try:
        run(built, 'sa', mem_mode='cardstore', max_steps=6, block_size=256, batch_tokens=1024, stop_after=3)
    except FileNotFoundError:      # run() reads <name>/result.json; the cut run writes <name>_repro
        pass
    r = json.load(open(built / 'sa_repro' / 'result.json'))
    assert r['stopped_after'] == 3 and r['steps'] == 6 and r['losses'] == full['losses'][:3]
    assert not os.path.exists(built / 'sa_repro' / 'ckpt.pt') and not os.path.exists(built / 'sa')


def test_moe_single_expert_equals_dense(built):
    """ MOE-38 (owner 28.10): train_p4 with moe_experts = 1 is the dense arm bit for bit over 50 steps (the logged loss is the LM loss;
    the balance loss of one expert is a constant without gradient) """
    kw = dict(mem_mode='none', max_steps=50, block_size=64, batch_tokens=256)
    d = run(built, 'moe_dense', **kw)
    m = run(built, 'moe_e1', moe_experts=1, **kw)
    assert len(d['losses']) == 50 and d['losses'] == m['losses']
    assert m['moe']['experts'] == 1 and m['moe']['run']['share'][0] == [1.0]
    e3 = run(built, 'moe_e3', moe_experts=3, max_steps=5, block_size=64, batch_tokens=256, mem_mode='none')
    assert len(e3['moe']['run']['share'][0]) == 3 and abs(sum(e3['moe']['run']['share'][0]) - 1) < 1e-6
    assert e3['moe']['params_total'] > e3['moe']['params_active_per_token']


def test_moe_diag(built):
    """ analysis/p4_moe_diag.py (owner 29.10): on a MoE arm with memory the κ part reproduces result.json exactly (the same pairs, batch,
    precision -- the check of the tree on M-std-512); the QA, router and α parts run and are shaped as recorded """
    from analysis import p4_moe_diag as md
    r = run(built, 'moe_mem', mem_mode='cardstore', moe_experts=3, block_size=256, batch_tokens=1024, max_steps=3, save_ckpt=True,
            eval_at_end=True, n_eval_pairs=8)
    d = r['by_class']['10']
    assert md.main([str(built / 'moe_mem'), '--device', 'cpu', '--part', 'kappa,qa,router,alpha', '--classes', '10', '--pairs', '8',
                    '--qa-pairs', '4', '--pos-pairs', '3', '--pos-bio', '2']) == 0
    o = json.load(open(built / 'moe_mem' / 'moe_diag_kappa_qa_router_alpha.json'))['by_class']['10']
    assert o['kappa']['kappa'] == d['kappa'] and o['kappa']['result_json'] == d['kappa']
    assert sum(v['n'] for v in o['kappa']['by_type'].values()) == 8
    rt = o['positions']['router']
    assert len(rt['share']['question']) == 1 and abs(sum(rt['share']['biography'][0]) - 1) < 1e-9 and len(rt['tv_question_biography']) == 1
    assert set(o['positions']['alpha']) >= {'question', 'answer', 'biography'} and 0 <= o['qa']['excluded_share'] <= 1
    assert md.main([str(built / 'moe_mem'), '--device', 'cpu', '--part', 'kappa,answers', '--classes', '10', '--pairs', '8', '--qa-pairs', '4']) == 0
    an = json.load(open(built / 'moe_mem' / 'moe_diag_kappa_answers.json'))['by_class']['10']
    for t, v in an['answers']['bio'].items():                        # the same generation as κ: κ by type equals
        if v['n']:
            assert abs(v['kappa'] - an['kappa']['by_type'][t]['kappa']) < 1e-12 and sum(v['got'].values()) == v['n']
    assert md.main([str(built / 'moe_mem'), '--device', 'cpu', '--part', 'probe', '--classes', '10,30']) == 0
    pr = json.load(open(built / 'moe_mem' / 'moe_diag_probe.json'))['probe']
    assert pr['train'] + pr['test'] == pr['balanced'] and pr['balanced'] % 2 == 0 and pr['balanced'] > 0
    assert 0 <= pr['rows']['pooled'] <= 1 and 0 <= pr['norm']['pooled'] <= 1


def test_moe_arms_3010(built):
    """ MOE-38, the two arms of 30.10 (owner), 50 steps byte for byte: arm 1 (the router of blocks 1, 2 reads the residual before the memory)
    at alpha == 0 is the MoE arm without memory; arm 2 (a shared expert) at alpha == 0 is its control (MoE + shared expert, no memory); arm 2
    with the routed experts off is the dense model -- without memory and with it """
    kw = dict(max_steps=50, block_size=64, batch_tokens=256, n_layer=3, loop_iters=1)
    moe = run(built, 'a30_moe', mem_mode='none', moe_experts=3, **kw)
    arm1 = run(built, 'a30_arm1_a0', mem_mode='cardstore', moe_experts=3, moe_router_pre='1;2', mem_out_scale=0.0, **kw)
    assert len(moe['losses']) == 50 and arm1['losses'] == moe['losses']
    moe_m = run(built, 'a30_moe_m', mem_mode='cardstore', moe_experts=3, **kw)          # with the memory on, the router of arm 1 reads the shadow
    arm1_on = run(built, 'a30_arm1', mem_mode='cardstore', moe_experts=3, moe_router_pre='1;2', **kw)
    assert arm1_on['losses'][0] == moe_m['losses'][0] and arm1_on['losses'] != moe_m['losses']
    from analysis import p4_moe_diag as md                                               # the diagnosis script runs on arm 1 (routing hooked
    run(built, 'a30_arm1_d', mem_mode='cardstore', moe_experts=3, moe_router_pre='1;2', n_layer=3, loop_iters=1, block_size=256,
        batch_tokens=1024, max_steps=3, save_ckpt=True)
    assert md.main([str(built / 'a30_arm1_d'), '--device', 'cpu', '--part', 'router', '--classes', '10', '--pos-pairs', '3', '--pos-bio', '2']) == 0
    rt = json.load(open(built / 'a30_arm1_d' / 'moe_diag_router.json'))['by_class']['10']['positions']['router']   # on the router's input)
    assert len(rt['share']['question']) == 3 and all(abs(sum(v) - 1) < 1e-9 for v in rt['share']['biography'])
    ctl = run(built, 'a30_ctl', mem_mode='none', moe_experts=3, moe_shared=True, **kw)
    arm2 = run(built, 'a30_arm2_a0', mem_mode='cardstore', moe_experts=3, moe_shared=True, mem_out_scale=0.0, **kw)
    assert arm2['losses'] == ctl['losses'] and ctl['losses'] != moe['losses']
    dense = run(built, 'a30_dense', mem_mode='none', **kw)
    off = run(built, 'a30_off', mem_mode='none', moe_experts=3, moe_shared=True, moe_routed_off=True, **kw)
    assert off['losses'] == dense['losses']
    dense_m = run(built, 'a30_dense_m', mem_mode='cardstore', **kw)
    off_m = run(built, 'a30_off_m', mem_mode='cardstore', moe_experts=3, moe_shared=True, moe_routed_off=True, **kw)
    assert off_m['losses'] == dense_m['losses']
    # the shared expert adds one FFN per layer to the active parameters (8 · d² for the 4d hidden of the block's MLP, no bias)
    d = 64
    assert ctl['moe']['params_active_per_token'] - moe['moe']['params_active_per_token'] == 3 * 8 * d * d


def test_moe_seed(built):
    """ MOE-38, seeds 2 and 3: moe_seed = 4242 is the default bit for bit (seed 1 of the MoE arms); another moe_seed changes
    the routers (and the routed experts of the shared-expert arm) and nothing else is touched -- step 0 of the dense part is the same """
    kw = dict(max_steps=5, block_size=64, batch_tokens=256, n_layer=2, loop_iters=1, mem_mode='cardstore', moe_experts=3, moe_shared=True)
    d = run(built, 'ms_default', **kw)
    a = run(built, 'ms_4242', moe_seed=4242, **kw)
    b = run(built, 'ms_4244', moe_seed=4244, **kw)
    assert d['losses'] == a['losses'] and b['losses'] != a['losses']
    assert json.load(open(built / 'ms_4244' / 'config.json'))['moe_seed'] == 4244


def test_moe_router_pre_reads_given_input():
    """ model.MoE with router_x: the routing follows router_x, the experts read x """
    import torch
    from model import GPTConfig, MoE
    torch.manual_seed(0)
    m = MoE(GPTConfig(n_embd=16, n_head=2, moe_experts=4, bias=False))
    with torch.no_grad():
        m.router.copy_(torch.randn(16, 4))
    x, r = torch.randn(1, 5, 16), torch.randn(1, 5, 16)
    y1, y2, y3 = m(x), m(x, router_x=x), m(x, router_x=r)
    assert torch.equal(y1, y2) and not torch.equal(y1, y3)
    a0 = m.aux.clone()
    m(r, record=False)                                   # the shadow's forward leaves the balance loss and the stats as they are
    assert torch.equal(m.aux, a0)

def test_g_load_end_to_end(built):
    """ analysis/g_load.py (owner 05.11): on a G arm (Engram keys) and an R1 arm the script runs end to end; κ of the re-evaluation equals
    result.json; the bins hold all pairs; the share of G rows with a foreign code is a share """
    from analysis import g_load as gl
    kw = dict(block_size=256, batch_tokens=1024, max_steps=3, save_ckpt=True, eval_at_end=True, n_eval_pairs=8, mem_mode='cardstore')
    g = run(built, 'gl_g', mem_keys='engram', mem_rows=4096, mem_window=0, **kw)
    m = run(built, 'gl_m', **kw)
    assert gl.main(['--g', str(built / 'gl_g'), '--m', str(built / 'gl_m'), '--classes', '10,30', '--pairs', '8', '--device', 'cpu', '--threads', '2']) == 0
    for name, r in (('gl_g', g), ('gl_m', m)):
        o = json.load(open(built / name / 'g_load.json'))
        for e in ('10', '30'):
            c = o['by_class'][e]
            assert c['kappa'] == r['by_class'][e]['kappa'] == c['result_json']
            for v in c['loads'].values():
                assert sum(b['n'] for b in v['bins']) == 8
    share = json.load(open(built / 'gl_g' / 'g_load.json'))['extra']['share_rows_with_foreign']
    assert 0 <= share <= 1


def test_5b_lr_df_run(built):
    """ phase 5b, arm M-lr-df: train_p4 sets the per-row lr from df and records it """
    import numpy as np
    r = run(built, 'lrdf', mem_mode='cardstore', mem_row_lr_df_max=30, mem_row_lr_df=3e-2, max_steps=3)
    assert r['lr_df']['rows_low'] > 0 and r['lr_df']['lr_low'] == 3e-2
    z = np.load(built / 'mix' / 'index_r1.npz')
    low = (z['df_text'] + z['df_bio']) <= 30
    assert r['lr_df']['rows_low'] == int(low.sum()) and 'df_bio_only' not in r['lr_df']
    # arm M-lr-bio-960 (owner 09.11): only the rows with df_bio > 0 among them -- on the same codes with every third row made text-only
    zz = dict(z)
    t = np.arange(len(zz['codes'])) % 3 == 0
    zz['df_text'] = np.where(t, zz['df_text'] + zz['df_bio'], zz['df_text'])
    zz['df_bio'] = np.where(t, 0, zz['df_bio'])
    np.savez(built / 'mix' / 'index_r1_lrbio.npz', **zz)
    low = (zz['df_text'] + zz['df_bio']) <= 30
    b = run(built, 'lrbio', mem_mode='cardstore', mem_index='index_r1_lrbio.npz', mem_row_lr_df_max=30, mem_row_lr_df=3e-2, mem_row_lr_df_bio=True, max_steps=3)
    assert b['lr_df']['rows_low'] == int((low & (zz['df_bio'] > 0)).sum()) and b['lr_df']['df_bio_only'] is True
    assert (t & low).any() and 0 < b['lr_df']['rows_low'] < int(low.sum())


def test_5b_lr_sqrt_runs(built):
    """ phase 5b, the √t schedule (owner 10.11): 'param' (the floor stand) and the card store run and record the counters; a = 0.01 -- the
    losses byte for byte those of the run without the schedule """
    p0 = run(built, 'sq_p0', mem_mode='param', max_steps=4)
    p1 = run(built, 'sq_p1', mem_mode='param', max_steps=4, mem_row_lr_sqrt_a=0.01)
    p5 = run(built, 'sq_p5', mem_mode='param', max_steps=4, mem_row_lr_sqrt_a=0.05)
    assert p1['losses'] == p0['losses'] and p5['losses'] != p0['losses'] and p5['losses'][0] == p0['losses'][0]
    ls = p5['lr_sqrt']
    assert ls['a'] == 0.05 and ls['t_switch'] == 25.0 and ls['rows_t0'] + ls['rows_t_le_switch'] + ls['rows_t_gt_switch'] == ls['rows'] and ls['rows_t_le_switch'] > 0
    c0 = run(built, 'sq_c0', mem_mode='cardstore', max_steps=4)
    c1 = run(built, 'sq_c1', mem_mode='cardstore', max_steps=4, mem_row_lr_sqrt_a=0.01)
    c5 = run(built, 'sq_c5', mem_mode='cardstore', max_steps=4, mem_row_lr_sqrt_a=0.05)
    assert c1['losses'] == c0['losses'] and c5['losses'] != c0['losses'] and c5['lr_sqrt']['rows_t_le_switch'] > 0


def test_5b_rows_adagrad_run(built):
    """ phase 5b, the rows on a sparse AdaGrad (owner 10.11): a 'param' table on AdaGrad runs and records its state; the losses differ from AdamW
    from the first update; without the flag -- the previous path """
    p0 = run(built, 'ag_p0', mem_mode='param', max_steps=4)
    pa = run(built, 'ag_pa', mem_mode='param', max_steps=4, mem_row_opt='adagrad', mem_row_adagrad_lr=0.08)
    assert pa['losses'][0] == p0['losses'][0] and pa['losses'] != p0['losses']
    ro = pa['row_opt']
    assert ro['name'] == 'adagrad' and ro['lr'] == 0.08 and ro['state_bytes_per_row'] == 4 * 64 and 0 < ro['rows_updated'] <= ro['rows']


def test_5b_dump_rows(built):
    """ phase 5b, arm M-dump-ft (owner 08.11): the dumped full-name rows have the set norm (3 · 0.02 · √d) and differ between entities; train_p4
    initializes them (result.json init_rows) """
    import math
    import numpy as np
    from analysis import dump_rows as dr
    run(built, 'dense_d', mem_mode='none', save_ckpt=True, max_steps=3)
    out = built / 'dump.npz'
    assert dr.main([str(built / 'dense_d'), '--out', str(out), '--device', 'cpu', '--batch', '32']) == 0
    z = np.load(out)
    v = z['vecs'].astype(np.float32)
    target = 3 * 0.02 * math.sqrt(64)
    assert len(z['rows']) > 5 and np.allclose(np.linalg.norm(v, axis=1), target, rtol=2e-3)
    dist = np.linalg.norm(v[:, None] - v[None], axis=-1)[np.triu_indices(len(v), 1)]
    assert dist.min() > 1e-3
    r = run(built, 'dumpft', mem_mode='cardstore', mem_init_rows=str(out), max_steps=2)
    assert r['init_rows']['rows'] == len(z['rows']) and abs(r['init_rows']['norm_mean'] - target) < 0.02 * target
    p = run(built, 'dumpft_param', mem_mode='param', mem_init_rows=str(out), max_steps=2)        # the table as a parameter (the floor stand, M₀)
    assert p['init_rows']['rows'] == len(z['rows']) and abs(p['init_rows']['norm_mean'] - target) < 0.02 * target


def test_5b_dump_changes_with_an_attribute(built):
    """ phase 5b (owner 08.11): the dump vector is the mean of the last block's output over all positions of the entity's biographies -- it changes
    when the value of one attribute in a biography is replaced (and is the same for the same biographies) """
    import torch
    from analysis import dump_rows as dr
    from data.bios.generate import ATTRS, bio_parts, sample_plan
    from data.phase4.tokenizer import P4Tokenizer
    import numpy as np
    from model import GPT, GPTConfig
    torch.manual_seed(0)
    model = GPT(GPTConfig(block_size=512, vocab_size=704, n_layer=2, n_head=2, n_embd=32, dropout=0.0, bias=False)).eval()
    feats = {}
    model.transformer.h[-1].register_forward_hook(lambda m, i, o: feats.__setitem__('h', o[0] if isinstance(o, tuple) else o))
    s, tok = Stand(str(built / 'stand')), P4Tokenizer(str(built / 'tok.json'))
    p = s.people[0]
    plans = [sample_plan(np.random.default_rng([s.seed, 200, 0, x])) for x in range(2)]
    docs = [[tok.eot_id] + tok.encode(''.join(bio_parts(p, pl))) for pl in plans]
    a = dr.doc_sums(model, feats, docs, 'cpu', 512)
    b = dr.doc_sums(model, feats, docs, 'cpu', 512)
    q = type(p)(**{**p.__dict__, 'values': {**p.values, ATTRS[0]: p.values[ATTRS[1]]}}) if hasattr(p, '__dict__') else None
    docs2 = [[tok.eot_id] + tok.encode(''.join(bio_parts(q, pl))) for pl in plans]
    c = dr.doc_sums(model, feats, docs2, 'cpu', 512)
    mean = lambda r: r[0].sum(0) / r[1].sum()
    assert torch.equal(mean(a), mean(b)) and not torch.allclose(mean(a), mean(c))
    assert int(a[1][0]) == len(docs[0]) - 1                     # all document positions, not the EOT


def test_5b_value_mask_and_oracle_run(built):
    """ phase 5b, arm M-mask-oracle (owner 08.11): analysis/value_mask.py labels the stream (value positions present); train_p4 with
    mem_wgrad_oracle runs (the weights -- the value labels at the target positions) """
    import numpy as np
    from analysis import value_mask as vm
    out = built / 'value_mask.npy'
    if not out.exists():
        assert vm.main([str(built / 'mix'), '--out', str(out), '--tokenizer', str(built / 'tok.json'), '--workers', '2']) == 0
    lab = np.load(out)
    assert (lab == 2).any()
    r = run(built, 'or_run', mem_mode='cardstore', mem_wgrad=True, mem_wgrad_at='e', mem_wgrad_oracle=str(out), max_steps=3)
    assert len(r['losses']) == 3 and all(x == x for x in r['losses'])


def test_rows_save_without_adam(built):
    """ phase 5a (owner 07.11): rows.pt without the 8-bit Adam states (rows_save_adam=False) -- only the rows (int8 + scales, or bf16) and the field
    adam_states False; result.json rows_pt; memory_bus.load_rows reads it to the same rows as the full file; init_from refuses it """
    import torch
    from memory_bus import load_rows
    kw = dict(mem_mode='cardstore', block_size=64, batch_tokens=256, n_layer=2, loop_iters=1, max_steps=4, save_ckpt=True)
    for q in ('nearest', ''):
        full = run(built, f'ra_full{q}', mem_rows_int8=q, **kw)
        lite = run(built, f'ra_lite{q}', mem_rows_int8=q, rows_save_adam=False, **kw)
        assert full['rows_pt']['adam_states'] is True and lite['rows_pt']['adam_states'] is False
        assert lite['rows_pt']['bytes'] < full['rows_pt']['bytes'] and lite['losses'] == full['losses']
        zf, zl = (torch.load(built / f'{n}{q}' / 'rows.pt', map_location='cpu') for n in ('ra_full', 'ra_lite'))
        assert zl['adam_states'] is False and zf['adam_states'] is True and not {'m_q', 'v_q', 'm_s', 'v_s', 't'} & set(zl)
        assert {'m_q', 'v_q', 'm_s', 'v_s', 't'} <= set(zf)
        a, b = (load_rows(str(built / f'{n}{q}' / 'rows.pt')) for n in ('ra_full', 'ra_lite'))
        i = torch.arange(a.shape[0])
        assert torch.equal(a[i], b[i])
    with pytest.raises(AssertionError):
        run(built, 'ra_bad', mem_rows_int8='nearest', init_from=str(built / 'ra_litenearest'), **kw)
