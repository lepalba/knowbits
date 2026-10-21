"""
Возобновление прогона обязано давать ТОТ ЖЕ прогон, а не похожий.

Проверено сбоем питания 18.09: рука C оборвалась на 16 500 итерации из 27 690. Разбор нашёл
два дефекта, каждый из которых делал возобновлённый прогон другим:

1. **Пропущенный батч.** Батч берётся на итерацию вперёд («async prefetch while the GPU is
   busy»), поэтому в чекпоинт писалась позиция потока, уже сдвинутая на этот батч, и при
   возобновлении он пропускался.
2. **Сдвинутые границы строк.** Эпоха нарезается на строки из `carry + tokens(epoch)`, где
   carry — хвост токенов предыдущей эпохи. Он не сохранялся, поэтому возобновление в эпохе
   больше нулевой резало ту же эпоху по другим границам. На боевом стенде эпоха — 32
   итерации, то есть границу пересекает почти любое возобновление.

Оба закрыты здесь. Сравнение побитовое, а не по допуску: «почти тот же поток» — это другой
поток, и числа таких прогонов в одну таблицу не складываются.

Постановка важна не меньше самой проверки. Прерывать надо прогон **с тем же max_iters**: у
конфига с меньшим бюджетом другой косинус lr, и разойдутся расписания, а не возобновление.
На эти грабли наступила первая версия этого файла.
"""

import os
import signal
import subprocess
import sys
import time

import numpy as np
import pytest
import torch

pytestmark = pytest.mark.slow                 # integration run: full suite only (pytest tests/ -m ""), owner 15.10

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(os.environ.get('KNOWBITS_DATA_ROOT', os.path.join(ROOT, 'data')),
                    'bios', 'N1000_s1')
ENV = dict(os.environ, PYTHONUNBUFFERED='1')

CFG = """exec(open('config/p3_smoke.py').read())
out_dir = {out!r}
max_iters = 12
eval_interval = 4
batch_size = 8
gradient_accumulation_steps = 2
device = 'cpu'
dtype = 'float32'
compile = False
memory = True
mem_params = 16384
loop_iters = 3
bits_eval_persons = 8
bits_eval_final_full = False
ckpt_every = 0
"""


def cfg(tmp_path, name, out_dir):
    p = tmp_path / f'{name}.py'
    p.write_text(CFG.format(out=out_dir))
    return str(p)


def train(cfg_path, *extra):
    r = subprocess.run([sys.executable, 'executables/python/train.py', cfg_path, *extra], cwd=ROOT, env=ENV,
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-1000:]


def train_until_iter(cfg_path, run_dir, stop_at):
    """ Прогон, убитый на ходу, — портрет сбоя питания, а не аккуратной остановки.

    Убивается вся группа процессов, а не один `train.py`. Загрузчик форкает рендер
    экспозиций (`_EpochWorker`), и `daemon=True` спасает только при нормальном выходе
    интерпретатора: после SIGKILL родителя ребёнок остаётся висеть на `jobs.get()` навсегда.
    На GPU-машине это видно прямо: четыре прогона `pytest` 19.09 оставили четыре таких
    сироты, каждая держала 386 МБ видеопамяти (1.5 ГБ на ровном месте). Группа — и вернее
    как портрет сбоя: при сбое питания дети тоже не переживают родителя.
    """
    p = subprocess.Popen([sys.executable, 'executables/python/train.py', cfg_path], cwd=ROOT, env=ENV,
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                         start_new_session=True)
    path = os.path.join(run_dir, 'ckpt.pt')
    while p.poll() is None:
        time.sleep(0.15)
        if not os.path.exists(path):
            continue
        try:
            it = torch.load(path, map_location='cpu', weights_only=False).get('iter_num', 0)
        except Exception:
            continue                       # файл дописывается прямо сейчас
        if it >= stop_at:
            _kill_group(p)
            break
    p.wait()


def _kill_group(p):
    """ SIGKILL всей группе процесса; если группы уже нет — самому процессу. """
    try:
        os.killpg(os.getpgid(p.pid), signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        p.kill()


@pytest.mark.skipif(not os.path.isdir(DATA), reason='нет стенда bioS(1000)')
def test_a_resumed_run_is_the_same_run_bit_for_bit(tmp_path):
    full, part = str(tmp_path / 'full'), str(tmp_path / 'part')
    train(cfg(tmp_path, 'full', full))

    part_cfg = cfg(tmp_path, 'part', part)
    train_until_iter(part_cfg, part, 4)
    train(part_cfg, '--init_from=resume')

    a = torch.load(os.path.join(full, 'ckpt.pt'), map_location='cpu', weights_only=False)
    b = torch.load(os.path.join(part, 'ckpt.pt'), map_location='cpu', weights_only=False)
    assert a['iter_num'] == b['iter_num']
    assert a['stream'] == b['stream'], 'поток разъехался: батч пропущен или продублирован'
    for k, v in a['model'].items():
        assert torch.equal(v, b['model'][k]), f'веса разошлись: {k}'


@pytest.mark.skipif(not os.path.isdir(DATA), reason='нет стенда bioS(1000)')
def test_a_checkpoint_carries_what_a_resume_needs(tmp_path):
    """ И финальный чекпоинт тоже: прогон, доведённый до max_iters, должен продолжаться —
    бюджет фазы продлевался уже дважды. """
    out = str(tmp_path / 'run')
    train(cfg(tmp_path, 'cfg', out))
    ck = torch.load(os.path.join(out, 'ckpt.pt'), map_location='cpu', weights_only=False)
    for key in ('model', 'optimizer', 'iter_num', 'stream', 'model_args', 'cum_flops'):
        assert key in ck, key
    assert 'carry' in ck['stream']
    # множитель lr таблиц должен доживать до конца прогона, а не только до первой итерации
    groups = ck['optimizer']['param_groups']
    assert [g.get('lr_mult') for g in groups] == [1.0, 1.0, 5.0], groups
    assert groups[-1]['lr'] == pytest.approx(5 * groups[0]['lr'])


def test_the_stream_resumes_across_an_epoch_boundary(bios_data):
    """ Без carry возобновление в эпохе > 0 режет ту же эпоху по другим границам. На боевом
    стенде эпоха — 32 итерации, так что это касается почти любого возобновления. """
    from data.bios.loader import BiosStream

    def stream(**kw):
        return BiosStream(bios_data, seed=1, exposures=100000, prefetch=False, **kw)

    cont = stream()
    cont.next_rows(cont.rows_per_epoch + 5)        # ушли во вторую эпоху
    saved = cont.state()
    expected = cont.next_rows(8)
    back = stream(first_epoch=saved['epoch'], first_row=saved['row'],
                  carry_in=saved['carry'])
    assert np.array_equal(expected, back.next_rows(8))
    assert saved['carry'], 'на границе эпохи хвост не пуст, иначе тест ничего не проверяет'


def test_the_stream_state_round_trips_inside_an_epoch(bios_data):
    from data.bios.loader import BiosStream

    def stream(**kw):
        return BiosStream(bios_data, seed=1, exposures=100000, prefetch=False, **kw)

    cont = stream()
    cont.next_rows(50)
    saved = cont.state()
    expected = cont.next_rows(16)
    back = stream(first_epoch=saved['epoch'], first_row=saved['row'], carry_in=saved['carry'])
    assert np.array_equal(expected, back.next_rows(16))
