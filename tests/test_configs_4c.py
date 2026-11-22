""" phase 4c (owner 19.10): the scale configs differ from A-std / M-std 4a only in the width and the heads (64 per head) """
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _load(name, monkeypatch):
    monkeypatch.chdir(ROOT)
    ns = {}
    exec(open(f'config/{name}.py').read(), ns)
    return {k: v for k, v in ns.items() if not k.startswith('__')}


def test_scale_configs(monkeypatch):
    a960, m960 = _load('p4_A_std', monkeypatch), _load('p4_M_std', monkeypatch)
    for d in (512, 1536):
        for base, arm in ((a960, f'p4_4c_A_{d}'), (m960, f'p4_4c_M_{d}')):
            c = _load(arm, monkeypatch)
            assert c['n_embd'] == d and c['n_head'] == d // 64 and c['out_dir'] == f'out/{arm}'
            diff = {k for k in set(base) | set(c) if base.get(k) != c.get(k)}
            assert diff == {'n_embd', 'n_head', 'out_dir'}, diff


def test_moe_configs(monkeypatch):
    """ MOE-38 (owner 28.10): the 4c-512 arms with 13 experts and the Switch balance loss only """
    for base, arm in (('p4_4c_A_512', 'p4_4c_MoE_512'), ('p4_4c_M_512', 'p4_4c_MoE_M_512')):
        b, c = _load(base, monkeypatch), _load(arm, monkeypatch)
        assert {k for k in set(b) | set(c) if b.get(k) != c.get(k)} == {'out_dir', 'moe_experts', 'moe_aux'}
        assert (c['moe_experts'], c['moe_aux'], c['n_embd'], c['n_layer']) == (13, 0.01, 512, 12)

def test_seed_configs_512(monkeypatch):
    """ MOE-38, seeds 2 and 3: the four 512 arms of seed 1 with only the seeds changed -- seed = k, mem_seed = 1234 + k
    (memory arms, as the seeds of 4a), moe_seed = 4242 + 2(k − 1) (MoE arms; + 1 is taken by the experts of the shared-expert arm) """
    for arm, mem, moe in (('p4_4c_A_512', 0, 0), ('p4_4c_M_512', 1, 0), ('p4_4c_MoE_512', 0, 1), ('p4_4c_MoE_M_shared_512', 1, 1)):
        b = _load(arm, monkeypatch)
        for k in (2, 3):
            c = _load(f'{arm}_s{k}', monkeypatch)
            want = {'out_dir', 'seed'} | ({'mem_seed'} if mem else set()) | ({'moe_seed'} if moe else set())
            assert {x for x in set(b) | set(c) if b.get(x) != c.get(x)} == want
            assert c['seed'] == k and c['out_dir'] == f'out/{arm}_s{k}'
            assert c.get('mem_seed') == (1234 + k if mem else None) and c.get('moe_seed') == (4242 + 2 * (k - 1) if moe else None)

def test_seed_configs_1536(monkeypatch):
    """ phase 4c, seeds 2 and 3 of the 1536 arms (owner 04.11): seed 1 with only seed = k and, for M, mem_seed = 1234 + k """
    for arm, mem in (('p4_4c_A_1536', 0), ('p4_4c_M_1536', 1)):
        b = _load(arm, monkeypatch)
        for k in (2, 3):
            c = _load(f'{arm}_s{k}', monkeypatch)
            assert {x for x in set(b) | set(c) if b.get(x) != c.get(x)} == {'out_dir', 'seed'} | ({'mem_seed'} if mem else set())
            assert c['seed'] == k and c['out_dir'] == f'out/{arm}_s{k}' and c.get('mem_seed') == (1234 + k if mem else None)


def test_M_512_window(monkeypatch):
    """ M-std-512-W1 and the window sweep W4 / W16 / W64: M-std-512 with only the causal window changed """
    b = _load('p4_4c_M_512', monkeypatch)
    for w in (1, 4, 16, 64):
        c = _load(f'p4_4c_M_512_W{w}', monkeypatch)
        assert {x for x in set(b) | set(c) if b.get(x) != c.get(x)} == {'out_dir', 'mem_window'} and c['out_dir'] == f'out/p4_4c_M_512_W{w}'
        assert (c['mem_window'], c.get('seed', 1), c.get('mem_seed'), c['n_embd']) == (w, 1, None, 512)   # mem_seed: the default of train_p4 (1235)


def test_M_512_rerun(monkeypatch):
    """ the same-seed rerun of M-std-512 (Appendix D): the config of p4_4c_M_512 with only out_dir changed """
    b = _load('p4_4c_M_512', monkeypatch)
    c = _load('p4_4c_M_512_rerun', monkeypatch)
    assert {x for x in set(b) | set(c) if b.get(x) != c.get(x)} == {'out_dir'} and c['out_dir'] == 'out/p4_4c_M_512_rerun'


def test_5a_configs(monkeypatch):
    """ the first run at 760M (Appendix E): A-std / M-std at d = 2304 -- the 1536 arms with only the width, the heads, activation checkpointing
    and, for M, the int8 rows changed """
    for arm, base, extra in (('p4_5a_A_2304', 'p4_4c_A_1536', set()), ('p4_5a_M_2304_int8', 'p4_4c_M_1536', {'mem_rows_int8'})):
        b, c = _load(base, monkeypatch), _load(arm, monkeypatch)
        assert {x for x in set(b) | set(c) if b.get(x) != c.get(x)} == {'out_dir', 'n_embd', 'n_head', 'act_ckpt'} | extra
        assert (c['n_embd'], c['n_head'], c['act_ckpt'], c.get('mem_rows_int8', 'nearest')) == (2304, 36, True, 'nearest')


def test_floor_lowE_A0(monkeypatch):
    """ Fig. R5 (owner 21.10): A₀ on the lowE stand is p4_step0b_A0 with only the mix (and the run directory) changed -- as M₀ lowE is to M₀ """
    for base, arm in (('p4_step0b_A0', 'p4_step0c_A0_lowE'), ('p4_step0b_M0', 'p4_step0c_M0_lowE')):
        b, c = _load(base, monkeypatch), _load(arm, monkeypatch)
        assert c['mix_dir'] == 'phase4/mix_lowE' and c['out_dir'] == f'out/{arm}'
        assert {k for k in set(b) | set(c) if b.get(k) != c.get(k)} == {'mix_dir', 'out_dir'}


def test_5b_configs(monkeypatch):
    """ phase 5b (owner 08.11): the arms of M-std-960 in this release, each with only its change of the row recipe; the floor stand: M₀ lowE + the dump """
    b = _load('p4_M_std', monkeypatch)
    for arm, want in (('p4_5b_M_lr_df', {'mem_row_lr_df_max', 'mem_row_lr_df'}), ('p4_5b_M_lr_bio', {'mem_row_lr_df_max', 'mem_row_lr_df', 'mem_row_lr_df_bio'}),
                      ('p4_5b_M_mask_oracle', {'mem_wgrad', 'mem_wgrad_at', 'mem_wgrad_oracle'})):
        c = _load(arm, monkeypatch)
        assert {x for x in set(b) | set(c) if b.get(x) != c.get(x)} == want | {'out_dir', 'rows_save_adam'} and c['out_dir'] == f'out/{arm}'
        assert c.get('seed', 1) == 1 and c.get('mem_seed') is None and c['rows_save_adam'] is False      # rows.pt without the 8-bit Adam states
    b0, c0 = _load('p4_step0c_M0_lowE', monkeypatch), _load('p4_5b_M0_dump_lowE', monkeypatch)       # the floor stand: M₀ lowE + the dump
    assert {x for x in set(b0) | set(c0) if b0.get(x) != c0.get(x)} == {'out_dir', 'mem_init_rows'}


def test_5b_sqrt_configs(monkeypatch):
    """ phase 5b, the √t schedule (owner 10.11): the floor stand arms = M₀ lowE + a; M-lr-sqrt-960 = M-std-960 + a = 0.08 (rows.pt without Adam) """
    b0, b = _load('p4_step0c_M0_lowE', monkeypatch), _load('p4_M_std', monkeypatch)
    for s, a in (('003', 0.03), ('005', 0.05), ('008', 0.08)):
        c0 = _load(f'p4_5b_M0_sqrt_a{s}', monkeypatch)
        assert {x for x in set(b0) | set(c0) if b0.get(x) != c0.get(x)} == {'out_dir', 'mem_row_lr_sqrt_a'} and c0['mem_row_lr_sqrt_a'] == a
        assert c0['out_dir'] == f'out/p4_5b_M0_sqrt_a{s}'
    c = _load('p4_5b_M_lr_sqrt_a008', monkeypatch)
    assert {x for x in set(b) | set(c) if b.get(x) != c.get(x)} == {'out_dir', 'mem_row_lr_sqrt_a', 'rows_save_adam'} and c['mem_row_lr_sqrt_a'] == 0.08
    assert c['out_dir'] == 'out/p4_5b_M_lr_sqrt_a008' and c['rows_save_adam'] is False


def test_5b_sqrt_configs_series(monkeypatch):
    """ phase 5b, the √t schedule, the series continued (owner 10.11): a = 0.12 / 0.20 on the floor stand = M₀ lowE + a """
    b0 = _load('p4_step0c_M0_lowE', monkeypatch)
    for s, a in (('012', 0.12), ('020', 0.2)):
        c0 = _load(f'p4_5b_M0_sqrt_a{s}', monkeypatch)
        assert {x for x in set(b0) | set(c0) if b0.get(x) != c0.get(x)} == {'out_dir', 'mem_row_lr_sqrt_a'}
        assert c0['mem_row_lr_sqrt_a'] == a and c0['out_dir'] == f'out/p4_5b_M0_sqrt_a{s}'


def test_5b_lr_sqrt_seed_configs(monkeypatch):
    """ phase 5b, M-lr-sqrt-960 seeds 2-3 (owner 10.11): the seed-1 config unchanged, seed and mem_seed as M-std-960 s2 / s3 """
    c1 = _load('p4_5b_M_lr_sqrt_a008', monkeypatch)
    for s in (2, 3):
        c, b = _load(f'p4_5b_M_lr_sqrt_a008_s{s}', monkeypatch), _load(f'p4_M_std_s{s}', monkeypatch)
        assert {x for x in set(c1) | set(c) if c1.get(x) != c.get(x)} == {'out_dir', 'seed', 'mem_seed'}
        assert (c['seed'], c['mem_seed']) == (b['seed'], b['mem_seed']) == (s, 1234 + s)
        assert c['out_dir'] == f'out/p4_5b_M_lr_sqrt_a008_s{s}' and c['mem_row_lr_sqrt_a'] == 0.08 and c['rows_save_adam'] is False


def test_5b_adagrad_config(monkeypatch):
    """ phase 5b, the rows on a sparse AdaGrad (owner 10.11): the floor stand arm = M₀ lowE + AdaGrad η = 0.08 for the rows """
    b0, c0 = _load('p4_step0c_M0_lowE', monkeypatch), _load('p4_5b_M0_adagrad_008', monkeypatch)
    assert {x for x in set(b0) | set(c0) if b0.get(x) != c0.get(x)} == {'out_dir', 'mem_row_opt', 'mem_row_adagrad_lr'}
    assert (c0['mem_row_opt'], c0['mem_row_adagrad_lr'], c0['out_dir']) == ('adagrad', 0.08, 'out/p4_5b_M0_adagrad_008') and not c0.get('mem_row_lr_sqrt_a')


def test_5b_lr_sqrt_512_config(monkeypatch):
    """ phase 5b, M-lr-sqrt-512 (owner 10.11): M-std-512 of stand 4c + the √t schedule a = 0.08 (rows.pt without Adam) """
    b, c = _load('p4_4c_M_512', monkeypatch), _load('p4_5b_M_lr_sqrt_512', monkeypatch)
    assert {x for x in set(b) | set(c) if b.get(x) != c.get(x)} == {'out_dir', 'mem_row_lr_sqrt_a', 'rows_save_adam', 'rows_save_t'}
    assert (c['mem_row_lr_sqrt_a'], c['rows_save_adam'], c['out_dir'], c['n_embd'], c['rows_save_t']) == (0.08, False, 'out/p4_5b_M_lr_sqrt_512', 512, True)
    assert c.get('seed', 1) == 1 and c.get('mem_seed', 1235) == 1235   # train_p4 defaults: seed 1, mem_seed 1235 (as M-std-512 s1)


def test_5b_lr_sqrt_512_seed_configs(monkeypatch):
    """ phase 5b, M-lr-sqrt-512 seeds 2-3 (owner 11.11): the config of seed 1 with only seed / mem_seed (as M-std-512 s2 / s3) and out_dir changed """
    c1 = _load('p4_5b_M_lr_sqrt_512', monkeypatch)
    for s in (2, 3):
        c, b = _load(f'p4_5b_M_lr_sqrt_512_s{s}', monkeypatch), _load(f'p4_4c_M_512_s{s}', monkeypatch)
        assert {x for x in set(c1) | set(c) if c1.get(x) != c.get(x)} == {'out_dir', 'seed', 'mem_seed'}
        assert (c['seed'], c['mem_seed'], c['out_dir']) == (b['seed'], b['mem_seed'], f'out/p4_5b_M_lr_sqrt_512_s{s}') == (s, 1234 + s, f'out/p4_5b_M_lr_sqrt_512_s{s}')


def test_4b_seed_configs(monkeypatch):
    """ stand 4b to three seeds (owner 11.11): A-std, M-std-al, M-rec-wiki-oracle -- the config of seed 1 with only seed (and for memory mem_seed =
    1234 + seed) and out_dir changed; M-std-al also the storage rule (rows.pt without Adam, row_t.npy) """
    for base, extra in (('p4b_A_std', set()), ('p4b_M_std_al', {'mem_seed', 'rows_save_adam', 'rows_save_t'}), ('p4b_M_rec_wiki_oracle_sqrt', {'mem_seed'})):
        c1 = _load(base, monkeypatch)
        for s in (2, 3):
            c = _load(f'{base}_s{s}', monkeypatch)
            assert {x for x in set(c1) | set(c) if c1.get(x) != c.get(x)} == {'out_dir', 'seed'} | extra, (base, s)
            assert c['seed'] == s and c['out_dir'] == f'out/{base}_s{s}' and (not extra or c['mem_seed'] == 1234 + s)
            if base == 'p4b_M_std_al':
                assert c['rows_save_adam'] is False and c['rows_save_t'] is True and c.get('mem_row_lr_sqrt_a', 0) == c1.get('mem_row_lr_sqrt_a', 0)
            if base == 'p4b_M_rec_wiki_oracle_sqrt':
                assert (c['mem_index'], c['mem_alias'], c['mem_row_lr_sqrt_a']) == ('index_r1_oracle.npz', 'index_alias_oracle.npz', 0.08)


def test_5b_adagrad_bus_configs(monkeypatch):
    """ phase 5b, M-adagrad-960 (owner 10.11): M-std-960 + the rows on AdaGrad behind the bus (η 0.08, ε 1e-10, 8bit accumulator, rows.pt
    without states); the fp16 variant (the run) differs only in the accumulator """
    ada = {'out_dir', 'mem_row_opt', 'mem_row_adagrad_lr', 'mem_row_adagrad_eps', 'mem_row_adagrad_acc', 'rows_save_adam'}
    diff = lambda a, b: {x for x in set(a) | set(b) if a.get(x) != b.get(x)}
    c1 = _load('p4_5b_M_adagrad_960', monkeypatch)
    assert diff(_load('p4_M_std', monkeypatch), c1) == ada
    assert (c1['mem_row_opt'], c1['mem_row_adagrad_lr'], c1['mem_row_adagrad_eps'], c1['mem_row_adagrad_acc'], c1['rows_save_adam']) == ('adagrad', 0.08, 1e-10, '8bit', False)
    f = _load('p4_5b_M_adagrad_960_f16', monkeypatch)
    assert diff(c1, f) == {'out_dir', 'mem_row_adagrad_acc'} and f['mem_row_adagrad_acc'] == 'fp16' and f['out_dir'] == 'out/p4_5b_M_adagrad_960_f16'


def test_p4b_rec_wiki_oracle_configs(monkeypatch):
    """ phase 5b, M-rec-wiki-oracle (owner 11.11): 4b M-std-al + the oracle index and its alias table; the rows on the √t schedule
    (a = 0.08, row_t.npy); seed 1, rows.pt without states """
    diff = lambda a, b: {x for x in set(a) | set(b) if a.get(x) != b.get(x)}
    b, sq = _load('p4b_M_std_al', monkeypatch), _load('p4b_M_rec_wiki_oracle_sqrt', monkeypatch)
    assert diff(b, sq) == {'out_dir', 'mem_index', 'mem_alias', 'rows_save_adam', 'mem_row_lr_sqrt_a', 'rows_save_t'}
    assert (sq['mem_index'], sq['mem_alias'], sq['rows_save_adam'], sq['mem_row_lr_sqrt_a'], sq['rows_save_t']) == ('index_r1_oracle.npz', 'index_alias_oracle.npz', False, 0.08, True)
    assert sq.get('seed', 1) == 1 and sq['mix_dir'] == b['mix_dir']


def test_5b_lr_sqrt_2304_seeds(monkeypatch):
    """ phase 5b (owner 19.11): M-lr-sqrt-2304-int8 seeds 2-3 -- the config of seed 1 with seed = k, mem_seed = 1234 + k (as M-std-2304-int8 s2 / s3,
    whose configs are not in this repository); A-std-2304 s2 / s3 -- the config of seed 1 with the seed only """
    diff = lambda a, b: {x for x in set(a) | set(b) if a.get(x) != b.get(x)}
    c1, a1 = _load('p4_5b_M_lr_sqrt_2304_int8', monkeypatch), _load('p4_5a_A_2304', monkeypatch)
    for s in (2, 3):
        c = _load(f'p4_5b_M_lr_sqrt_2304_int8_s{s}', monkeypatch)
        assert diff(c1, c) == {'out_dir', 'seed', 'mem_seed'} and (c['seed'], c['mem_seed']) == (s, 1234 + s)
        assert c['out_dir'] == f'out/p4_5b_M_lr_sqrt_2304_int8_s{s}'
        a = _load(f'p4_5a_A_2304_s{s}', monkeypatch)
        assert diff(a1, a) == {'out_dir', 'seed'} and a['seed'] == s
