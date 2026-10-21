"""
Готов ли прогон — по итерации в чекпоинте, а не по наличию файла.

    python analysis/ckpt_state.py out/p3c_C_s3 config/p3c_C_s3.py
    -> done | partial <iter> | none | broken

Появилось после сбоя питания 18.09, который оборвал рукуC на 16 500 итерации из 27 690.
Раннер тогда считал прогон готовым по наличию `ckpt.pt` — то есть зачёл бы в таблицу сетки
число, снятое с шестидесяти процентов бюджета, и ничего бы об этом не сказал. Числа разных
бюджетов в одну таблицу не складываются; здесь это проверяется машиной.

`broken` — отдельный случай: чекпоинт есть, но состояния оптимизатора в нём нет (прогон
оборвался до первого периодического сохранения, либо файл дописан не до конца). Возобновлять
не с чего, и раннер начинает такой прогон заново, а не продолжает с чужим состоянием Adam.
"""

import os
import sys


def state(run_dir, cfg_path):
    path = os.path.join(run_dir, 'ckpt.pt')
    if not os.path.exists(path):
        return 'none'
    ns = {}
    exec(open(cfg_path).read(), ns)
    import torch
    try:
        ck = torch.load(path, map_location='cpu', weights_only=False)
    except Exception:
        return 'broken'            # файл не дочитывается: питание пропало во время записи
    it = ck.get('iter_num', 0)
    target = ns['max_iters']
    if not target:
        # phase 3.5: max_iters = 0 means "derived from the exposures" (train.py) -- the derived
        # number is in the run's config.json, written at the start of the run
        import json
        cfg = os.path.join(run_dir, 'config.json')
        if not os.path.exists(cfg):
            return 'broken'
        target = json.load(open(cfg))['max_iters']
        # 11.10: the derived number is rows of EPOCH 0 x E; other epochs pack a little differently.
        # RU-25 ran out of data 2 iterations before it (131 060 of 131 062, all E exposures consumed);
        # RU-0 stopped at it (131 070 > 131 069) with ~2 iterations of the last epoch left. The owner's
        # rule (11.10 evening): done if EITHER the stream ran out (out_of_data) OR iter >= the estimate
        # minus 0.01 % -- the budget E is spent to better than a thousandth of one exposure.
        if ck.get('out_of_data'):
            return 'done'
        target = target - int(target * 1e-4)
    if it >= target:
        return 'done'
    if 'optimizer' not in ck:
        return 'broken'
    return f'partial {it}'


if __name__ == '__main__':
    if len(sys.argv) != 3:
        raise SystemExit('usage: ckpt_state.py <run_dir> <config.py>')
    print(state(sys.argv[1], sys.argv[2]))
