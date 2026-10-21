"""
executables/python/train.py --smoke=True (release, owner 21.10): "the command runs" -- 50 steps of one sequence, val at the start
and at the end on 4 batches, no checkpoint, everything in out_dir + '_smoke'; without a GPU on the CPU, eager, fp32. The same flag
as train_p4 --smoke (tests/test_train_p4.py::test_smoke_flag).
"""

import csv
import json
import os
import subprocess
import sys

import pytest

pytestmark = pytest.mark.slow                 # integration run: full suite only (pytest tests/ -m ""), owner 15.10

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(os.environ.get('KNOWBITS_DATA_ROOT', os.path.join(ROOT, 'data')), 'bios', 'N1000_s1')

CFG = """exec(open('config/p3_smoke.py').read())
out_dir = {out!r}
device = 'cuda'                # the smoke flag must fall back to the CPU by itself
compile = True
memory = True
mem_params = 16384
loop_iters = 3
loop_style = 'looplm'
loop_loss = 'mean'
ckpt_every = 2
"""


@pytest.mark.skipif(not os.path.isdir(DATA), reason='нет стенда bioS(1000)')
def test_smoke_flag(tmp_path):
    cfg = tmp_path / 'sm.py'
    run = tmp_path / 'sm'
    cfg.write_text(CFG.format(out=str(run)))
    env = dict(os.environ, PYTHONUNBUFFERED='1', CUDA_VISIBLE_DEVICES='')
    r = subprocess.run([sys.executable, 'executables/python/train.py', str(cfg), '--smoke=True'], cwd=ROOT, env=env,
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-1000:]
    sm = tmp_path / 'sm_smoke'
    assert not run.exists() and sm.is_dir()
    log = list(csv.DictReader(open(sm / 'log.csv')))
    assert [int(row['iter']) for row in log] == list(range(50))
    val = list(csv.DictReader(open(sm / 'val.csv')))
    assert [int(row['iter']) for row in val] == [0, 50] and all(float(row['val_loss']) == float(row['val_loss']) for row in val)
    assert not any(f.endswith('.pt') for f in os.listdir(sm))                # no checkpoint, no snapshots
    c = json.load(open(sm / 'config.json'))
    assert c['config']['smoke'] and c['config']['batch_size'] == 1 and c['config']['device'] == 'cpu'
    assert c['tokens_per_iter'] == c['config']['block_size']
    bits = [json.loads(line) for line in open(sm / 'bits.jsonl')]
    assert len(bits) == 2 and not bits[-1]['full']
