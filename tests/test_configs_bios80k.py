""" bioS(80K), phase 3.5 / step 4 / step 5 (release, owner 21.10): every arm config differs from arm A s1 (config/p35_cal36_N80k_s1.py,
R3′ without memory) only in the knobs its arm names -- seed, memory kind and placement, width (B), the accumulation stand (5a / 5b) """
import os

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SNAPS = {'ckpt_at', 'ckpt_every'}
MEM = SNAPS | {'memory', 'mem_kind', 'mem_seed'}
INDEX = MEM | {'mem_index', 'mem_index_column', 'mem_index_read', 'mem_pass'}
ARMS = {
    'p35_A_N80k_s2': SNAPS | {'seed'}, 'p35_A_N80k_s3': SNAPS | {'seed'},
    'p35_C_N80k_s1': MEM, 'p35_C_N80k_s2': MEM | {'seed'}, 'p35_C_N80k_s3': MEM | {'seed'},
    'p35_Cp_N80k_s1': MEM | {'loop_iters', 'mem_layers', 'mem_pass'},
    'p35_Cp_N80k_s2': MEM | {'loop_iters', 'mem_layers', 'mem_pass', 'seed'},
    'p35_Cp_N80k_s3': MEM | {'loop_iters', 'mem_layers', 'mem_pass', 'seed'},
    'p35_B_N80k_s1': SNAPS | {'n_embd'},
    's4_Isum_N80k_s1': INDEX, 's4_Isum_N80k_s2': INDEX | {'seed'}, 's4_Isum_N80k_s3': INDEX | {'seed'},
    's4_Iatt_N80k_s1': INDEX | {'mem_layers'}, 's4_Iattmax_N80k_s1': INDEX | {'mem_layers', 'mem_index_max'},
    's5a_acc_Isum_N80k_s1': INDEX | {'accum_from', 'bios_dir', 'bios_n', 'exposures', 'max_iters'},
    's5b_acc_Isum_N80k_s1': INDEX | {'accum_from', 'accum_train_old', 'bios_dir', 'bios_n', 'exposures', 'max_iters'},
}


def _load(name, monkeypatch):
    monkeypatch.chdir(ROOT)                    # the configs exec config/p3_common.py by relative path, as train.py does
    ns = {}
    exec(open(f'config/{name}.py').read(), ns)
    return {k: v for k, v in ns.items() if not k.startswith('__') and k != 'os'}


def test_arm_a(monkeypatch):
    a = _load('p35_cal36_N80k_s1', monkeypatch)
    assert (a['bios_n'], a['bios_seed'], a['n_layer'], a['n_embd'], a['loop_iters'], a['loop_style'], a['memory'], a['seed']) == \
        (80000, 1, 2, 222, 3, 'looplm', False, 1)
    assert a['out_dir'] == 'out/p35_cal36_N80k_s1' and a['max_iters'] == 110760


@pytest.mark.parametrize('arm', sorted(ARMS))
def test_arm_differs_from_a_only_in_its_knobs(arm, monkeypatch):
    a, c = _load('p35_cal36_N80k_s1', monkeypatch), _load(arm, monkeypatch)
    diff = {k for k in set(a) | set(c) if a.get(k) != c.get(k)} - {'out_dir'}
    assert diff == ARMS[arm], diff ^ ARMS[arm]
    assert c['out_dir'] == f'out/{arm}'
    assert c['seed'] == int(arm[-1])
