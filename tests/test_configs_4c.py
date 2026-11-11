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
