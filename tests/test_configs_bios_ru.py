""" step 6, bioS-RU (release, owner 21.10): RU-25 s1 is I-sum s1 of step 4 on the bioS-RU stand with the R1 keys and 3 600 exposures; the other
arms differ from RU-25 s1 only in the stand (RU-0, RU-5) or in the seeds (RU-25 s2, s3) """
import os

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _load(name, monkeypatch):
    monkeypatch.chdir(ROOT)                    # the configs exec other configs by relative path, as train.py does
    ns = {}
    exec(open(f'config/{name}.py').read(), ns)
    return {k: v for k, v in ns.items() if not k.startswith('__') and k != 'os'}


def test_ru25_is_isum_on_the_ru_stand(monkeypatch):
    i, r = _load('s4_Isum_N80k_s1', monkeypatch), _load('s6_RU25_N80k_s1', monkeypatch)
    diff = {k for k in set(i) | set(r) if i.get(k) != r.get(k)}
    assert diff == {'bios_dir', 'ckpt_at', 'exposures', 'max_iters', 'mem_index', 'mem_key_rule', 'out_dir'}, diff
    assert os.path.basename(r['bios_dir']) == 'N80000_s1_ru25' and (r['exposures'], r['max_iters']) == (3600, 0)
    assert (r['mem_index'], r['mem_key_rule'], r['out_dir']) == ('index_r1_s1.npz', 'r1', 'out/s6_RU25_N80k_s1')


@pytest.mark.parametrize('arm,knobs', [('s6_RU0_N80k_s1', {'bios_dir'}), ('s6_RU5_N80k_s1', {'bios_dir'}),
                                       ('s6_RU25_N80k_s2', {'seed', 'mem_seed'}), ('s6_RU25_N80k_s3', {'seed', 'mem_seed'})])
def test_arm_differs_from_ru25_s1_only_in_its_knobs(arm, knobs, monkeypatch):
    b, c = _load('s6_RU25_N80k_s1', monkeypatch), _load(arm, monkeypatch)
    assert {k for k in set(b) | set(c) if b.get(k) != c.get(k)} - {'out_dir'} == knobs
    assert c['out_dir'] == f'out/{arm}' and c['seed'] == int(arm[-1])
    if 'bios_dir' in knobs:
        assert os.path.basename(c['bios_dir']) == 'N80000_s1_ru' + {'RU0': '00', 'RU5': '05'}[arm.split('_')[1]]
