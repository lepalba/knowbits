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
