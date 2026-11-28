"""
Paper tables (owner 20.10): Tab. R3 (phase 4a, n = 3, mean ± sd), Tab. R5 (phase 4b: A-std / M-std-al / M-std-al-wm, κ-real@64 by bucket, val),
Tab. R6 (phase 4c, the width trend). Every number is read from a run's files; each table is followed by its trace (run × metric -> file,
key). Run where the runs are: writes <out-dir>/R3.md, R5.md, R6.md, R7.md.

    python analysis/paper_tables.py --root $KNOWBITS_OUT_ROOT --out-dir docs/paper/tables
    python analysis/paper_tables.py --root results --layout results --out-dir docs/paper/tables     # the release: results/<run>/*.json
    python analysis/paper_tables.py --root <release>/results --layout results --tex-dir paper/tables  # the paper: LaTeX, no traces

`--layout results` (release, owner 21.10): a run is `<root>/<run>/` instead of `<root>/out/<run>/`, the traces name `results/<run>/…`, and the
tokens per second come from `log_summary.json` (analysis/log_summary.py: the median of log.csv, whose sha256 it carries) -- log.csv itself is
not in the repository.
"""

from __future__ import annotations

import argparse
import csv
import re
import json
import math
import os
import statistics as st
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from analysis.s4_verdict import pooled_threshold                                 # noqa: E402

ES = ('10', '30', '100', '300')
LAYOUT = {'dir': 'out', 'trace': 'out'}      # --layout results: {'dir': '', 'trace': 'results'}
TPS = {'file': 'log.csv', 'key': 'медиана `tokens_per_s`'}


def T():
    return LAYOUT['trace']


def jload(root, run, name='result.json'):
    p = os.path.join(root, LAYOUT['dir'], run, name)
    return json.load(open(p)) if os.path.exists(p) else None


def tps(root, run):
    s = jload(root, run, 'log_summary.json')
    if s is not None:
        return s['tokens_per_s_median']
    p = os.path.join(root, LAYOUT['dir'], run, 'log.csv')
    if not os.path.exists(p):
        return None
    v = [float(r['tokens_per_s']) for r in csv.DictReader(open(p)) if r.get('tokens_per_s')]
    return st.median(v) if v else None


def ms(xs, k=100, nd=2):
    xs = [x for x in xs if x is not None]
    if not xs:
        return '—'
    m = st.mean(xs) * k
    return f'{m:.{nd}f} ± {st.stdev(xs) * k:.{nd}f}' if len(xs) > 1 else f'{m:.{nd}f}'


def f(x, k=100, nd=2):
    return '—' if x is None else f'{x * k:.{nd}f}'


def r3(root):
    """ Tab. R3 (owner 28.10: four arms of one backbone): A-std, M-std (n = 3), G-std, M+G-std (one seed each) """
    arms = {'A-std': ['p4_A_std', 'p4_A_std_s2', 'p4_A_std_s3'], 'M-std': ['p4_M_std', 'p4_M_std_s2', 'p4_M_std_s3'],
            'G-std': ['p4_G_std'], 'M+G-std': ['p4_MG']}
    R = {a: [jload(root, r) for r in rs] for a, rs in arms.items()}
    L = ['# Таб. R3 — фаза 4a: четыре руки одного ствола (12 × 960); A-std и M-std — n = 3 (s1–s3), среднее ± sd; G-std и M+G-std — один сид', '',
         '| рука | n | κ, E = 10 | 30 | 100 | 300 | val | PopQA (после починки) | ток/с (медиана) | подмена всех строк имени, E = 10 |',
         '|---|---|---|---|---|---|---|---|---|---|']
    for a, rs in R.items():
        pq = [(jload(root, r, 'popqa_fixed.json') or {}).get('accuracy') for r in arms[a]]
        if a == 'G-std':                                   # trained after the repair of the decoding (16.10): result.json is the repaired PopQA
            pq = [x.get('popqa', {}).get('accuracy') for x in rs]
        sw = [(x['by_class']['10'].get('swap') or {}).get('all', {}).get('row') for x in rs]
        L.append(f"| {a} | {len(rs)} | " + ' | '.join(ms([x['by_class'][e]['kappa'] for x in rs]) for e in ES)
                 + f" | {ms([x['val_loss'] for x in rs], 1, 4)} | {ms(pq) if any(p is not None for p in pq) else '—'} | "
                 f"{ms([tps(root, r) for r in arms[a]], 1, 0)} | {ms(sw, 100, 1) if any(v is not None for v in sw) else '—'} |")
    R = {a: R[a] for a in ('A-std', 'M-std')}
    L += ['', '| мера | разность M − A | порог (n = 3) |', '|---|---|---|']
    for e in ES:
        t = pooled_threshold([x['by_class'][e]['kappa'] * 100 for x in R['M-std']], [x['by_class'][e]['kappa'] * 100 for x in R['A-std']])
        L.append(f"| κ, E = {e} | {t['diff']:+.2f} | {max(t['threshold'], 1.0):.2f} |")
    t = pooled_threshold([x['val_loss'] for x in R['M-std']], [x['val_loss'] for x in R['A-std']])
    L.append(f"| val | {t['diff']:+.4f} | {t['threshold']:.4f} |")
    L += ['', '## Разгрузка (val на одном срезе 4a)', '', '| рука | поток | val | разность с A-std |', '|---|---|---|---|']
    base = st.mean([x['val_loss'] for x in R['A-std']])
    unl = [('A-std (s1–s3)', 'текст 750M + биографии 242M + вопросы 75M', base),
           ('M-std (s1–s3)', 'тот же поток + память', st.mean([x['val_loss'] for x in R['M-std']])),
           ('A-std-text-750', 'тот же текст 750M без bioS, 4 096 шагов (≈ 1.43 эпохи)', jload(root, 'p4_A_std_text750')['val_loss']),
           ('A-std-text', 'текст 1.07B без bioS (свежий)', jload(root, 'p4_A_std_text')['val_loss'])]
    for nm, flow, v in unl:
        L.append(f'| {nm} | {flow} | {v:.4f} | {v - base:+.4f} |')
    m, t750, t = unl[1][2], unl[2][2], unl[3][2]
    L += ['', f'Доля M-std от полного удаления bioS при том же тексте: {(m - base) / (t750 - base):.2f}; цена повтора текста против свежего '
          f'(A-std-text-750 − A-std-text): {t750 - t:+.4f}.', '',
          f'Ключи: `{T()}/p4_{{A,M}}_std{{,_s2,_s3}}/result.json` → `val_loss`; `{T()}/p4_A_std_text750/result.json`, `{T()}/p4_A_std_text/result.json` → `val_loss`.']
    L += ['', 'PopQA A-std с починенным декодированием не пересчитывался (в `result.json` — до починки 16.10; запись); M-std — `popqa_fixed.json`.']
    L += ['', 'Порог — правило ревизии: max(2·sd_pooled·√(1/n₁ + 1/n₂), 1 п.п.) (`analysis/s4_verdict.pooled_threshold`; для val — 0.01).', '',
          '**Трассировка:**', '', '| рука | метрика | файл | ключ |', '|---|---|---|---|']
    for a, rs in arms.items():
        for r in rs:
            L.append(f'| {a} | κ(E), val, подмена | `{T()}/{r}/result.json` | `by_class[E].kappa`, `val_loss`, `by_class.10.swap.all.row` |')
            L.append(f"| {a} | PopQA | `{T()}/{r}/{'result.json' if a == 'G-std' else 'popqa_fixed.json'}` | `{'popqa.accuracy' if a == 'G-std' else 'accuracy'}` |")
            L.append(f"| {a} | ток/с | `{T()}/{r}/{TPS['file']}` | {TPS['key']} |")
    return '\n'.join(L) + '\n'


def c1_4a(root):
    """ (paper/unused since 28.10) the looped backbone out of the main text -- the arms of phase 4a on the loop 3⊗4 (d = 1856, one seed each)
    next to the standard 12 × 960 (n = 3) at about the same number of parameters """
    rows = [('A', 'петля 3⊗4, d = 1856', ['p4_A']), ('M', 'петля 3⊗4, d = 1856', ['p4_M']), ('G', 'петля 3⊗4, d = 1856', ['p4_G']),
            ('A-std', '12 × 960', ['p4_A_std', 'p4_A_std_s2', 'p4_A_std_s3']), ('M-std', '12 × 960', ['p4_M_std', 'p4_M_std_s2', 'p4_M_std_s3'])]
    L = ['# Таб. C1_4a — фаза 4a: петлевой ствол против стандартного при равных параметрах', '',
         '| рука | ствол | параметры, M | κ, E = 10 | 30 | 100 | 300 | val | ток/с |', '|---|---|---|---|---|---|---|---|---|']
    for nm, bb, runs in rows:
        rs = [jload(root, r) for r in runs]
        cs = [jload(root, r, 'config.json') for r in runs]
        L.append(f'| {nm} | {bb} | {cs[0]["params"] / 1e6:.1f} | ' + ' | '.join(ms([x['by_class'][e]['kappa'] for x in rs]) for e in ES)
                 + f" | {ms([x['val_loss'] for x in rs], 1, 4)} | {ms([tps(root, r) for r in runs], 1, 0)} |")
    L += ['', 'Петля — один сид; 12 × 960 — n = 3 (среднее ± sd). Параметры — модель на карте (с эмбеддингами; строки памяти — на хосте, не входят).', '',
          '**Трассировка:**', '', '| рука | метрика | файл | ключ |', '|---|---|---|---|']
    for nm, bb, runs in rows:
        for r in runs:
            L.append(f'| {nm} | κ(E), val | `{T()}/{r}/result.json` | `by_class[E].kappa`, `val_loss` |')
            L.append(f'| {nm} | параметры | `{T()}/{r}/config.json` | `params` |')
            L.append(f"| {nm} | ток/с | `{T()}/{r}/{TPS['file']}` | {TPS['key']} |")
    return '\n'.join(L) + '\n'


def b2(root):
    """ Appendix B (owner 06.11): the row recipe 2×2 on the step-0 stand (M₀, bioS, 5M backbone) -- the recipe of 4a (N(0, 0.02), constant lr
    1e-2) against that of bioS (N(0, 1), 5 × the backbone's scheduled lr) × d_v = d (384) / 64; one seed each; empty where the runs are absent """
    cells = [('4a: N(0, 0.02), lr 1e-2 постоянный', 'd = 384', 'p4_step0b_M0'), ('4a: N(0, 0.02), lr 1e-2 постоянный', '64', 'p4_step0b_M0_d64'),
             ('bioS: N(0, 1), 5 × lr ствола по расписанию', 'd = 384', 'p4_step0b_M0_rB'), ('bioS: N(0, 1), 5 × lr ствола по расписанию', '64', 'p4_step0b_M0_rB_d64')]
    rs = [jload(root, r) for _, _, r in cells]
    if any(x is None for x in rs):
        return ''
    L = ['# Таб. B2 — рецепт строк × d_v на стенде шага 0 (M₀, bioS, ствол 5M), один сид', '',
         '| рецепт строк | d_v | κ, E = 10 | 30 | 100 | 300 | подмена всех строк имени, E = 10 |', '|---|---|---|---|---|---|---|']
    for (rec, dv, r), x in zip(cells, rs):
        L.append(f'| {rec} | {dv} | ' + ' | '.join(f(x['by_class'][e]['kappa']) for e in ES) + f" | {f(x['by_class']['10']['swap']['all']['row'], 100, 1)} |")
    L += ['', '**Трассировка:**', '', '| рука | метрика | файл | ключ |', '|---|---|---|---|']
    for _, _, r in cells:
        L.append(f'| {r} | κ(E), подмена | `{T()}/{r}/result.json` | `by_class[E].kappa`, `by_class.10.swap.all.row` |')
    return '\n'.join(L) + '\n'


def b3(root):
    """ Appendix B (owner 07.11): the sweep of the reading window W on the stand of 4c (M-std-512, d = 512) -- W = 1 / 4 / 16 / 64 one seed
    each (seed 1, mem_seed 1235), W = 128 -- M-std-512 at n = 3; κ, recall by E, val, the row swap at k = 0 (E = 10 / 300); empty where absent """
    rows = [('1', ['p4_4c_M_512_W1']), ('4', ['p4_4c_M_512_W4']), ('16', ['p4_4c_M_512_W16']), ('64', ['p4_4c_M_512_W64']),
            ('128', ['p4_4c_M_512', 'p4_4c_M_512_s2', 'p4_4c_M_512_s3'])]
    rs = {w: [jload(root, r) for r in runs] for w, runs in rows}
    sw = {w: [jload(root, r, 'swap_by_k.json') for r in runs] for w, runs in rows}
    if any(x is None for v in list(rs.values()) + list(sw.values()) for x in v):
        return ''
    L = ['# Таб. B3 — свип окна чтения W на стенде 4c (M-std-512, d = 512): W = 1 / 4 / 16 / 64 — один сид, W = 128 — n = 3', '',
         '| W | сидов | κ, E = 10 | 30 | 100 | 300 | recall, E = 10 | 30 | 100 | 300 | val | подмена по строке, k = 0, E = 10 / 300 |',
         '|---|---|---|---|---|---|---|---|---|---|---|---|']
    for w, runs in rows:
        x, y = rs[w], sw[w]
        L.append(f'| {w} | {len(runs)} | ' + ' | '.join(ms([r['by_class'][e]['kappa'] for r in x]) for e in ES) + ' | '
                 + ' | '.join(ms([r['by_class'][e]['recall']['mean'] for r in x], 100, 1) for e in ES) + f" | {ms([r['val_loss'] for r in x], 1, 4)} | "
                 + ' / '.join(ms([z['by_class'][e]['by_k']['0']['row'] for z in y], 100, 1) for e in ('10', '300')) + ' |')
    L += ['', 'W = 1 / 4 / 16 / 64 — один сид (сид 1, mem_seed 1235, как M-std-512 s1); W = 128 — M-std-512, n = 3 (среднее ± sd).', '',
          '**Трассировка:**', '', '| рука | метрика | файл | ключ |', '|---|---|---|---|']
    for w, runs in rows:
        for r in runs:
            L.append(f'| {r} | κ(E), recall, val | `{T()}/{r}/result.json` | `by_class[E].kappa`, `by_class[E].recall.mean`, `val_loss` |')
            L.append(f'| {r} | подмена, k = 0 | `{T()}/{r}/swap_by_k.json` | `by_class[E].by_k.0.row` |')
    return '\n'.join(L) + '\n'


# tokens/s measured under a foreign CPU load on the host (source.json of these runs says so): not for speed comparisons; † in Tab. E1 (owner 22.11)
FOREIGN_LOAD = {'p4_5b_M_lr_sqrt_1536', 'p4_5b_M_lr_sqrt_1536_s2', 'p4_5b_M_lr_sqrt_1536_s3', 'p4_5b_M_lr_sqrt_2304_int8', 'p4_5b_M_lr_sqrt_2304_int8_s2',
                'p4_5b_M_lr_sqrt_2304_int8_s3', 'p4_5a_A_2304_s2', 'p4_5a_A_2304_s3'}


def loaded(root, runs):
    """ any of the runs measured under a foreign CPU load; where results/ has source.json, it must agree with FOREIGN_LOAD """
    for r in runs:
        s = jload(root, r, 'source.json')
        if s is not None:
            assert ('foreign CPU load' in s.get('table', '')) == (r in FOREIGN_LOAD), r
    return any(r in FOREIGN_LOAD for r in runs)


def e1(root):
    """ Appendix E (owner 09.11 / 22.11): the runs at 760M parameters (d = 2304) next to the 340M pair (d = 1536) -- κ and recall by E, val, val with the
    memory's contribution off at evaluation (val_gate_off.json, the M arms with a constant step), tokens/s (†: under a foreign CPU load); A-std-2304 and
    M-lr-sqrt-2304 -- mean ± sd over three seeds (owner 22.11), the other rows -- seed 1 """
    rows = [('A-std-1536', ['p4_4c_A_1536']), ('M-std-1536', ['p4_4c_M_1536']), ('A-std-2304', SEEDS3('p4_5a_A_2304')),
            ('M-std-2304, строки int8', ['p4_5a_M_2304_int8']), ('M-lr-sqrt-2304, строки int8', SEEDS3('p4_5b_M_lr_sqrt_2304_int8'))]
    rs = {r: jload(root, r) for _, ns in rows for r in ns}
    go = {ns[0]: jload(root, ns[0], 'val_gate_off.json') for _, ns in rows if ns[0].startswith(('p4_4c_M', 'p4_5a_M'))}
    if any(x is None for x in rs.values()) or any(x is None for x in go.values()):
        return ''
    L = ['# Таб. E1 — ствол 760M (d = 2304) и 340M (d = 1536) на том же миллиарде токенов: A-std-2304 и M-lr-sqrt-2304 — n = 3 (среднее ± sd), прочие — один сид', '',
         '| рука | κ, E = 10 | 30 | 100 | 300 | recall, E = 10 | 30 | 100 | 300 | val | val, α ≡ 0 | ток/с |', '|---|---|---|---|---|---|---|---|---|---|---|---|']
    for nm, ns in rows:
        tp = ms([tps(root, r) for r in ns], 1, 0) + (' †' if loaded(root, ns) else '')
        L.append(f'| {nm} | ' + ' | '.join(ms([rs[r]['by_class'][e]['kappa'] for r in ns]) for e in ES) + ' | '
                 + ' | '.join(ms([rs[r]['by_class'][e]['recall']['mean'] for r in ns], 100, 1) for e in ES)
                 + f" | {ms([rs[r]['val_loss'] for r in ns], 1, 4)} | {f(go[ns[0]]['val_gate_off'], 1, 4) if ns[0] in go else '—'} | {tp} |")
    L += ['', 'A-std-2304 и M-lr-sqrt-2304 — сиды 1–3 (среднее ± sd), прочие руки — сид 1. val, α ≡ 0 — вклад памяти выключен на оценке (сумма строк × 0; веса как есть). '
          '† — ток/с под сторонней нагрузкой на CPU (в сравнения скорости не идут).', '',
          '**Трассировка:**', '', '| рука | метрика | файл | ключ |', '|---|---|---|---|']
    for nm, ns in rows:
        for r in ns:
            L.append(f'| {r} | κ(E), recall, val | `{T()}/{r}/result.json` | `by_class[E].kappa`, `by_class[E].recall.mean`, `val_loss` |')
            if r in go:
                L.append(f'| {r} | val, α ≡ 0 | `{T()}/{r}/val_gate_off.json` | `val_gate_off` |')
            L.append(f"| {r} | ток/с | `{T()}/{r}/{TPS['file']}` | {TPS['key']} |")
    return '\n'.join(L) + '\n'


def c2(root):
    """ Appendix C (owner 06.11): the looped arms of phase 4a -- A, M, G on the loop 3⊗4 (d = 1856), one seed each: κ by E, val, tokens/s """
    rows = [('A', 'p4_A'), ('M', 'p4_M'), ('G', 'p4_G')]
    L = ['# Таб. C2 — фаза 4a: петлевой ствол 3⊗4 (d = 1856), руки A, M, G, один сид', '',
         '| рука | κ, E = 10 | 30 | 100 | 300 | val | ток/с |', '|---|---|---|---|---|---|---|']
    for nm, r in rows:
        x = jload(root, r)
        L.append(f'| {nm} | ' + ' | '.join(f(x['by_class'][e]['kappa']) for e in ES) + f" | {x['val_loss']:.4f} | {tps(root, r):.0f} |")
    L += ['', '**Трассировка:**', '', '| рука | метрика | файл | ключ |', '|---|---|---|---|']
    for nm, r in rows:
        L.append(f'| {nm} | κ(E), val | `{T()}/{r}/result.json` | `by_class[E].kappa`, `val_loss` |')
        L.append(f"| {nm} | ток/с | `{T()}/{r}/{TPS['file']}` | {TPS['key']} |")
    return '\n'.join(L) + '\n'


R12_ARMS = [('A', 'нет памяти', ['p35_cal36_N80k_s1', 'p35_A_N80k_s2', 'p35_A_N80k_s3']), ('B', 'нет памяти, ствол шире', ['p35_B_N80k_s1']),
            ('C', 'оракул: строка на человека', ['p35_C_N80k_s1', 'p35_C_N80k_s2', 'p35_C_N80k_s3']),
            ('I-sum', 'индекс, сумма кандидатов', ['s4_Isum_N80k_s1', 's4_Isum_N80k_s2', 's4_Isum_N80k_s3']),
            ('I-att', 'индекс, обучаемый выбор', ['s4_Iatt_N80k_s1']), ('I-att-max', 'индекс, обучаемый выбор (max)', ['s4_Iattmax_N80k_s1'])]


def r12(root):
    """ Tab. R1+R2 (owner 28.10: one table for §5.1): phase 3.5 (A, B, C) and step 4 (I-sum, I-att, I-att-max) at N = 80K on the 1.2M backbone R3′ --
    κ, recall, the swap; n = 3 where there are three seeds """
    L = ['# Таб. R1+R2 — bioS 80K, ствол R3′ (1.2M): фаза 3.5 (A, B, C) и шаг 4 (I-sum, I-att, I-att-max)', '',
         '| рука | адрес | n | параметры ствола / памяти, M | FLOP/ток. к R3′ | recall худший | recall средний | κ | бит/пар. ствола | '
         'подмена всех строк сущности, био / вопр. | подмена строк полного имени, био / вопр. |', '|---|---|---|---|---|---|---|---|---|---|---|']
    for nm, addr, runs in R12_ARMS:
        xs = [bres(root, r) for r in runs]
        sws = [(jload(root, r, 'swap_index_row.json') or {}) for r in runs]
        if nm == 'C':                                   # one row per person: all rows of the entity = its row (the address swap)
            all_ = f"{ms([x['swap']['all']['addr'] for x in xs], 100, 2)} (адрес)"
        else:
            a = [w['ckpt.pt#all'] for w in sws if 'ckpt.pt#all' in w]
            all_ = (f"{ms([w['bio']['all']['row'] for w in a], 100, 1)} / {ms([w['question']['all']['row'] for w in a], 100, 1)}"
                    + (f' (s1, n = {len(a)})' if len(a) < len(runs) else '')) if a else '—'
        fn = [w['ckpt.pt'] for w in sws if 'ckpt.pt' in w]
        full = f"{ms([w['bio']['all']['row'] for w in fn], 100, 1)} / {ms([w['question']['all']['row'] for w in fn], 100, 1)}" if fn else '—'
        pr = xs[0]['params']
        L.append(f"| {nm} | {addr} | {len(xs)} | {pr['backbone'] / 1e6:.2f} / {pr['memory'] / 1e6:.2f} | {st.mean(x['flops_rel_r3p'] for x in xs):.3f} | "
                 f"{ms([x['recall'] for x in xs], 100, 1)} | {ms([x['recall_mean'] for x in xs], 100, 1)} | {ms([x['kappa'] for x in xs], 100, 1)} | "
                 f"{ms([x['bits_per_backbone_param'] for x in xs], 1, 2)} | {all_} | {full} |")
    L += ['', 'recall — на bio-only людях при полном бюджете (худший атрибут / среднее по атрибутам); κ — bio-only пары; бит/пар. ствола — оценщик фазы 0 '
          'на параметр ствола; подмена — доля ответов «по строке» Y в биографии / вопросе про X: у C — адрес по id (одна строка на человека); у индекса — '
          'все строки имени (в среднем 6.4 на человека) или только строки полного имени (3.1).', '',
          '**Трассировка:**', '', '| рука | метрика | файл | ключ |', '|---|---|---|---|']
    for nm, addr, runs in R12_ARMS:
        for r in runs:
            L.append(f'| {nm} | recall, κ, параметры, FLOP, биты | {bres_trace(r)} | `recall`, `recall_mean`, `kappa`, `params`, `flops_rel_r3p`, '
                     f'`bits_per_backbone_param`{", `swap.all.addr`" if nm == "C" else ""} |')
            if nm.startswith('I-'):
                L.append(f'| {nm} | подмена | `{T()}/{r}/swap_index_row.json` | `ckpt.pt#all` (все строки), `ckpt.pt` (полное имя): `bio|question.all.row` |')
    return '\n'.join(L) + '\n'


C1_ARMS = [('R1', 'плотный, 6 слоёв, d = 128', ['p3c_A_s1', 'p3c_A_s2', 'p3c_A_s3', 'rv_R1_s4']),
           ('R2′', 'плотный, 3 слоя, d = 182', ['rv_R2p_s1', 'rv_R2p_s2', 'rv_R2p_s3']),
           ('R3′', 'петля 2⊗3, d = 222', ['rv_R3p_s1_lr1.5e-3', 'rv_R3p_s2_lr1.5e-3', 'rv_R3p_s3_lr1.5e-3'])]


def c1(root):
    """ appendix C (owner 28.10): the loop against dense backbones at equal parameters on bioS 20K -- why the 1.2M backbone of §5.1 is the loop
    2⊗3 (R3′): the revision of 29.09, all seeds through the knowledge gate """
    L = ['# Таб. C1 — bioS 20K: петля против плотных стволов при равных параметрах (ревизия 29.09)', '',
         '| рука | ствол | n | параметры ствола, M | FLOP/ток. к R3′ | recall худший | κ | κ по сидам |', '|---|---|---|---|---|---|---|---|']
    R = {}
    for nm, bb, runs in C1_ARMS:
        xs = R[nm] = [bres(root, r) for r in runs]
        L.append(f"| {nm} | {bb} | {len(xs)} | {xs[0]['params']['backbone'] / 1e6:.2f} | {st.mean(x['flops_rel_r3p'] for x in xs):.3f} | "
                 f"{ms([x['recall'] for x in xs], 100, 1)} | {ms([x['kappa'] for x in xs], 100, 1)} | {' / '.join(p1(x['kappa']) for x in xs)} |")
    L += ['', '| разность | κ | порог |', '|---|---|---|']
    for a, b in (('R3′', 'R1'), ('R3′', 'R2′')):
        t = pooled_threshold([x['kappa'] * 100 for x in R[a]], [x['kappa'] * 100 for x in R[b]])
        L.append(f"| {a} − {b} | {t['diff']:+.1f} | {max(t['threshold'], 1.0):.1f} |")
    L += ['', 'Все сиды прошли ворота знания (recall ≥ 0.90). Порог — правило ревизии: max(2·sd_pooled·√(1/n₁ + 1/n₂), 1 п.п.).', '',
          '**Трассировка:**', '', '| рука | метрика | файл | ключ |', '|---|---|---|---|']
    for nm, bb, runs in C1_ARMS:
        for r in runs:
            L.append(f'| {nm} | recall, κ, параметры, FLOP | {bres_trace(r)} | `recall`, `kappa`, `params.backbone`, `flops_rel_r3p` |')
    return '\n'.join(L) + '\n'


def r8(root):
    """ Tab. R8 (§6.3, owner 28.10): the step of M-std-960 behind the bus, without and with the hot-row cache (2 000 steps each), the breakdown
    of the step and the tokens per second against A-std -- from cache_check.json (analysis/cache_check.py) """
    c = jload(root, 'cache_check', 'cache_check.json')
    a, b = c['nocache'], c['cache']
    ta, tb = a['bus_timing'], b['bus_timing']
    ms_ = lambda t, k: f"{t[k]:.1f}" if t.get(k) is not None else '—'
    L = [f"# Таб. R8 — фаза 4a, M-std-960 за шиной: шаг без кэша и с кэшем горячих строк (2 000 шагов, медианы шагов ≥ 100)", '',
         '| | без кэша | с кэшем |', '|---|---|---|',
         f"| ток/с | {a['tokens_per_s_median']:.0f} | {b['tokens_per_s_median']:.0f} |",
         f"| доля от A-std ({c['a_std_tokens_per_s']:.0f} ток/с) | {c['verdict']['ratio_nocache_to_a_std']:.3f} | {c['verdict']['ratio_to_a_std']:.3f} |",
         f"| попадание в кэш | — | {b['cache']['hit_rate'] * 100:.1f} % |",
         f"| строк в кэше / окно, шагов | — | {b['cache']['rows']:,} / {b['cache']['window']} |".replace(f"{b['cache']['rows']:,}", f"{b['cache']['rows']:,}".replace(',', ' ')),
         f"| шаг, мс | {ms_(ta, 'step_ms')} | {ms_(tb, 'step_ms')} |",
         f"| ожидание обновления строк на хосте, мс | {ms_(ta, 'wait_step_ms')} | {ms_(tb, 'wait_step_ms')} |",
         f"| 8-битный Adam на хосте, мс | {ms_(ta, 'adam_ms')} | {ms_(tb, 'adam_ms')} |",
         f"| сбор строк на хосте, мс | {ms_(ta, 'gather_ms')} | {ms_(tb, 'gather_ms')} |",
         f"| копирование строк на карту, мс | {ms_(ta, 'h2d_ms')} | {ms_(tb, 'h2d_ms')} |",
         f"| градиенты строк на хост, мс | {ms_(ta, 'd2h_ms')} | {ms_(tb, 'd2h_ms')} |",
         f"| ожидание строк микробатча, мс | {ms_(ta, 'wait_take_ms')} | {ms_(tb, 'wait_take_ms')} |",
         f"| обновление кэша (окно, выбор, догрузка), мс | — | {ms_(tb, 'refresh_ms')} |"]
    L += ['', 'Ожидания главного потока ложатся на шаг; время сбора, копирования и Adam — в фоновых потоках и на боковом потоке карты, перекрывается с вычислением '
          'ствола. Порог владельца — 0.80 × A-std при попадании ≥ 90 %.']
    h = jload(root, 'cache_check', 'host_rows.json')      # owner 29.10: the host update per step (analysis/host_rows.py) -- only where it exists
    if h:
        arms = [(k, nm) for k, nm in (('nocache', 'M-std-960 без кэша'), ('cache', 'M-std-960 с кэшем'), ('M_std_cache', 'M-std-cache')) if k in h]
        f0 = lambda x: f'{x:,.0f}'.replace(',', ' ')
        L += ['', '**обновление на хосте за шаг: M-std-960 — 2 000 шагов, M-std-cache — весь прогон (медианы шагов ≥ 100)**', '',
              '| обновление на хосте | ' + ' | '.join(nm for _, nm in arms) + ' |', '|---|' + '---|' * len(arms),
              '| строк на микробатч (медиана) | ' + ' | '.join(f0(h[k]['rows_per_micro_median']) for k, _ in arms) + ' |',
              '| строк на шаг, с повторами по микробатчам | ' + ' | '.join(f0(h[k]['rows_per_step_with_repeats']) for k, _ in arms) + ' |',
              '| 8-битный Adam на хосте, мс | ' + ' | '.join(f"{h[k]['adam_ms']:.1f}" for k, _ in arms) + ' |',
              '| Adam, мс на 1 000 строк шага | ' + ' | '.join(f"{h[k]['adam_ms_per_1000_rows']:.2f}" for k, _ in arms) + ' |', '',
              f"Уникальные строки шага не логируются: строки шага с повторами — верхняя граница уникальных, мс на 1 000 — нижняя граница стоимости на 1 000 уникальных. "
              f"Обновление на хосте: пул шины — {h['bus_pool_workers']} потока, Adam шага — одна задача в нём; потоков torch внутри процесса — {h['torch_intra_op_threads']}."]
    L += ['', '**Трассировка:**', '', '| величина | файл | ключ |', '|---|---|---|',
          f'| всё | `{T()}/cache_check/cache_check.json` | `nocache`, `cache`: `tokens_per_s_median`, `bus_timing`, `cache.hit_rate`; `verdict` |']
    if h:
        L.append(f'| обновление на хосте | `{T()}/cache_check/host_rows.json` | `<рука>.rows_per_micro_median`, `rows_per_step_with_repeats`, `adam_ms`, `adam_ms_per_1000_rows`; `bus_pool_workers`, `torch_intra_op_threads` |')
    return '\n'.join(L) + '\n'


def k64(ev, part, b):
    t = ev[part]['n_fact']
    v = [t[a][b]['k64']['kappa'] for a in t if b in t[a] and t[a][b].get('k64', {}).get('n')]
    return st.mean(v) if v else None


def r5(root):
    arms = [('A-std', 'p4b_A_std'), ('M-std-al', 'p4b_M_std_al'), ('M-std-al-wm', 'p4b_M_std_al_wm')]
    B = ['1', '2-3', '4-10+11-30+31-100+>100']
    L = ['# Таб. R5 — фаза 4b: κ-real@64 по корзинам N_fact (среднее по атрибутам), val Википедии', '',
         '| рука | test: 1 | 2–3 | 4+ | QA: 1 | 2–3 | 4+ | val | PopQA | ток/с |', '|---|---|---|---|---|---|---|---|---|---|']
    ref = None
    for nm, run in arms:
        ev, res = jload(root, run, 'p4b_eval.json'), jload(root, run)
        row = [k64(ev, 'test', b) for b in B] + [k64(ev, 'qa', b) for b in B]
        ref = ref or row
        L.append(f"| {nm} | " + ' | '.join(f(x) for x in row) + f" | {res['val_loss']:.4f} | {f(res['popqa']['accuracy'])} % | {tps(root, run):.0f} |")
    L += ['', '| разность с A-std | test: 1 | 2–3 | 4+ | QA: 1 | 2–3 | 4+ |', '|---|---|---|---|---|---|---|']
    for nm, run in arms[1:]:
        ev = jload(root, run, 'p4b_eval.json')
        row = [k64(ev, 'test', b) for b in B] + [k64(ev, 'qa', b) for b in B]
        L.append(f'| {nm} − A-std | ' + ' | '.join(f'{(x - y) * 100:+.2f}' for x, y in zip(row, ref)) + ' |')
    L += ['', 'Один сид на руку. 1 000 запросов на ячейку (атрибут × корзина); 63 дистрактора по частоте; поправка на шанс 1/64.', '',
          '**Трассировка:**', '', '| рука | метрика | файл | ключ |', '|---|---|---|---|']
    for nm, run in arms:
        L.append(f'| {nm} | κ-real@64 | `{T()}/{run}/p4b_eval.json` | `test|qa.n_fact[атрибут][корзина].k64.kappa`, среднее по атрибутам |')
        L.append(f'| {nm} | val, PopQA | `{T()}/{run}/result.json` | `val_loss`, `popqa.accuracy` |')
        L.append(f"| {nm} | ток/с | `{T()}/{run}/{TPS['file']}` | {TPS['key']} |")
    return '\n'.join(L) + '\n'


ARMS_4B_N3 = [(nm, [b, b + '_s2', b + '_s3']) for nm, b in (('A-std', 'p4b_A_std'), ('M-std-al', 'p4b_M_std_al'), ('M-rec-wiki-oracle', 'p4b_M_rec_wiki_oracle_sqrt'))]


def r5_n3(root):
    """ Tab. R5 at n = 3 (owner 13.11; the draft of analysis/p5_drafts_n3.py, moved here after the merge of release item 35): A-std, M-std-al,
    M-rec-wiki-oracle, κ-real@64 by bucket of N_fact (mean over attributes), test and QA, mean ± sd over three seeds, val, PopQA, tokens/s; a
    panel of the differences between the arms (means) with the threshold max(2 · sd_pooled · √(1/3 + 1/3), 1 pp) """
    B = ['1', '2-3', '4-10+11-30+31-100+>100']
    runs = [r for _, ns in ARMS_4B_N3 for r in ns]
    if any(jload(root, r, 'p4b_eval.json') is None for r in runs):
        return ''
    K = {nm: {(p, b): [k64(jload(root, r, 'p4b_eval.json'), p, b) for r in ns] for p in ('test', 'qa') for b in B} for nm, ns in ARMS_4B_N3}
    thr = lambda x, y: max(2 * math.sqrt((st.variance(x) + st.variance(y)) / 2) * math.sqrt(2 / 3), 0.01)
    L = ['# Таб. R5 — фаза 4b, n = 3: κ-real@64 по корзинам N_fact (среднее по атрибутам; среднее ± sd по трём сидам), val Википедии', '',
         '| рука | test: 1 | 2–3 | 4+ | QA: 1 | 2–3 | 4+ | val | PopQA | ток/с |', '|---|---|---|---|---|---|---|---|---|---|']
    for nm, ns in ARMS_4B_N3:
        rs = [jload(root, r) for r in ns]
        L.append(f'| {nm} | ' + ' | '.join(ms(K[nm][p, b]) for p in ('test', 'qa') for b in B)
                 + f" | {ms([x['val_loss'] for x in rs], 1, 4)} | {ms([x['popqa']['accuracy'] for x in rs], 100, 2)} % | {ms([tps(root, r) for r in ns], 1, 0)} |")
    L += ['', '**разности между руками (средние по сидам; в скобках — порог max(2 · sd_pooled · √(2/3), 1 п.п.))**', '',
          '| разность | test: 1 | 2–3 | 4+ | QA: 1 | 2–3 | 4+ |', '|---|---|---|---|---|---|---|']
    for x, y in (('M-std-al', 'A-std'), ('M-rec-wiki-oracle', 'M-std-al'), ('M-rec-wiki-oracle', 'A-std')):
        L.append(f'| {x} − {y} | ' + ' | '.join(f'{(st.mean(K[x][p, b]) - st.mean(K[y][p, b])) * 100:+.2f} ({thr(K[x][p, b], K[y][p, b]) * 100:.2f})'
                                                for p in ('test', 'qa') for b in B) + ' |')
    L += ['', 'Три сида на руку (A-std и M-std-al: сид 1 — 17.10, сиды 2–3 — 12–13.11; M-rec-wiki-oracle — сиды 1–3). 1 000 запросов на ячейку '
          '(атрибут × корзина); 63 дистрактора по частоте; поправка на шанс 1/64.', '', '**Трассировка:**', '', '| рука | метрика | файл | ключ |', '|---|---|---|---|']
    for nm, ns in ARMS_4B_N3:
        for r in ns:
            L.append(f'| {r} | κ-real@64 | `{T()}/{r}/p4b_eval.json` | `test|qa.n_fact[атрибут][корзина].k64.kappa`, среднее по атрибутам |')
            L.append(f'| {r} | val, PopQA | `{T()}/{r}/result.json` | `val_loss`, `popqa.accuracy` |')
            L.append(f"| {r} | ток/с | `{T()}/{r}/{TPS['file']}` | {TPS['key']} |")
    return '\n'.join(L) + '\n'


def r6_threshold(a, b):
    """ the revision rule, max(2 · sd_pooled · √(1/n_a + 1/n_b), 1 pp), sd pooled over the arms with more than one seed (n = 3 against 1: the
    sd of the first) -- in the units of κ (fractions; the floor 0.01) """
    dof = sum(len(x) - 1 for x in (a, b))
    sd = math.sqrt(sum((len(x) - 1) * st.variance(x) for x in (a, b) if len(x) > 1) / dof) if dof else 0.0
    return max(2 * sd * math.sqrt(1 / len(a) + 1 / len(b)), 0.01)


def r6(root):
    seeds = lambda base: [r for r in (base, base + '_s2', base + '_s3') if jload(root, r) is not None]     # owner 04.11: seeds 2, 3 where present
    rows = [('512', 'A-std', seeds('p4_4c_A_512')), ('512', 'M-std', seeds('p4_4c_M_512')),
            ('960', 'A-std', ['p4_A_std', 'p4_A_std_s2', 'p4_A_std_s3']), ('960', 'M-std', ['p4_M_std', 'p4_M_std_s2', 'p4_M_std_s3']),
            ('1536', 'A-std', seeds('p4_4c_A_1536')), ('1536', 'M-std', seeds('p4_4c_M_1536'))]
    # MOE-38 (owner 29.10): two rows at d = 512 -- E = 13 FFN experts, top-1 (≈ 38M active / ≈ 340M), without and with memory; only where
    # their results exist (the release before MOE-38 has none: its table stays as it was)
    rows += [r for r in (('512', 'MoE (E = 13)', seeds('p4_4c_MoE_512')), ('512', 'MoE (E = 13) + M-std', ['p4_4c_MoE_M_512']),
                         ('512', 'MoE (E = 13) + общий эксперт', ['p4_4c_MoE_shared_512']),           # owner 30.10: the shared-expert arm and its control
                         ('512', 'MoE (E = 13) + общий эксперт + M-std', seeds('p4_4c_MoE_M_shared_512')))
             if r[2] and jload(root, r[2][0]) is not None]
    multi = [nm for d, nm, runs in rows if d == '512' and len(runs) > 1]      # owner 04.11: d = 512 at n = 3; tokens/s stays seed 1 (the cost)
    multi15 = [f'{nm}-1536' for d, nm, runs in rows if d == '1536' and len(runs) > 1]   # owner 07.11: d = 1536 at n = 3 as well
    m_runs, a_runs = seeds('p4_4c_M_512'), seeds('p4_4c_A_1536')
    kk = lambda runs, e: [jload(root, r)['by_class'][e]['kappa'] for r in runs]
    thr = {e: r6_threshold(kk(m_runs, e), kk(a_runs, e)) for e in ES}
    act = lambda r: (jload(root, r).get('moe') or {}).get('params_active_per_token') or jload(root, r, 'config.json')['params']   # owner 30.10
    f0 = lambda v: f'{v:,}'.replace(',', ' ')
    if multi15:
        sfx = (f'; n = 3 (среднее ± sd) у ' + ', '.join([f'{x}-512' if not x.startswith('MoE') else x for x in multi] + multi15) + ' и всех рук d = 960; ток/с при d = 512 и 1536 — сид 1; прочие руки MoE — один сид; '
               f'порог различимости M-std-512 / A-std-1536 (n = {len(m_runs)} против {len(a_runs)}), E = 10 / 30 / 100 / 300: ' + ' / '.join(f'{thr[e] * 100:.2f}' for e in ES))
    elif multi:
        sfx = (f'; d = 512 — n = {len(m_runs)} (среднее ± sd) у ' + ', '.join(multi) + ', ток/с — сид 1; прочие руки MoE — один сид; '
               f'порог различимости M-std-512 / A-std-1536 (n = {len(m_runs)} против {len(a_runs)}), E = 10 / 30 / 100 / 300: ' + ' / '.join(f'{thr[e] * 100:.2f}' for e in ES))
    else:
        sfx = '; один сид на руку MoE' if any(nm.startswith('MoE') for _, nm, _ in rows) else ''
    L = ['# Таб. R6 — фаза 4c: ширина ствола (12 слоёв), A-std и M-std на потоке 4a' + sfx, '',
         '| d | рука | κ, E = 10 | 30 | 100 | 300 | recall, E = 10 | 30 | 100 | 300 | val | ток/с | активных параметров на токен |', '|---|---|---|---|---|---|---|---|---|---|---|---|---|']
    for d, nm, runs in rows:
        rs = [jload(root, r) for r in runs]
        tp = runs[:1] if d in ('512', '1536') and len(runs) > 1 else runs
        L.append(f'| {d} | {nm}{", один сид" if nm.startswith("MoE") and len(runs) == 1 else ""}{" (см. §7)" if nm == "MoE (E = 13) + M-std" else ""} | ' + ' | '.join(ms([x['by_class'][e]['kappa'] for x in rs]) for e in ES) + ' | '
                 + ' | '.join(ms([x['by_class'][e]['recall']['mean'] for x in rs], 100, 1) for e in ES)
                 + f" | {ms([x['val_loss'] for x in rs], 1, 4)} | {ms([tps(root, r) for r in tp], 1, 0)} | {f0(act(runs[0]))} |")
    L += ['', ('n = 3 (среднее ± sd) у всех рук A-std и M-std трёх ширин, у MoE (E = 13) и MoE (E = 13) + общий эксперт + M-std; ток/с при d = 512 и 1536 — сид 1; прочие руки MoE — один сид.') if multi15
          else ('d = 960 — фаза 4a, n = 3 (среднее ± sd); d = 512 — n = 3 у ' + ', '.join(multi) + ' (ток/с — сид 1), прочие руки 512 и d = 1536 — один сид.') if multi
          else 'd = 960 — фаза 4a, n = 3 (среднее ± sd); d = 512 и 1536 — один сид.', '']
    sw = []
    for d, run in (('512', 'p4_4c_M_512'), ('1536', 'p4_4c_M_1536'), ('512, MoE (E = 13) + M-std', 'p4_4c_MoE_M_512')):
        z = jload(root, run, 'swap_by_k.json')
        if z:
            for e in ('10', '300'):
                ks = {int(k): v for k, v in z['by_class'].get(e, {}).get('by_k', {}).items()}
                if ks:
                    sw.append(f"| {d} | {e} | {f(ks.get(0, {}).get('row'), 100, 1)} | {f(ks.get(5, {}).get('row'), 100, 1)} |")
    if sw:
        L += ['| d | E | подмена по строке, k = 0 | k = 5 |', '|---|---|---|---|'] + sw + ['']
    if len(m_runs) > 1 or len(a_runs) > 1:                                   # owner 04.11: means and the distinguishability threshold
        L += [f'**C10 — M-std-512 (≈ 38M + строки, n = {len(m_runs)}) против A-std-1536 (≈ 340M, n = {len(a_runs)}), κ по E:**', '',
              '| E | M-std-512 | A-std-1536 | разность | порог |', '|---|---|---|---|---|']
        for e in ES:
            x, y = kk(m_runs, e), kk(a_runs, e)
            L.append(f'| {e} | {ms(x)} | {ms(y)} | {(st.mean(x) - st.mean(y)) * 100:+.2f} | {thr[e] * 100:.2f} |')
    else:
        L += ['**C10 — M-std-512 (≈ 38M + строки) против A-std-1536 (≈ 340M), κ по E:**', '', '| E | M-std-512 | A-std-1536 | разность |', '|---|---|---|---|']
        m, a = jload(root, 'p4_4c_M_512'), jload(root, 'p4_4c_A_1536')
        for e in ES:
            x, y = m['by_class'][e]['kappa'], a['by_class'][e]['kappa']
            L.append(f'| {e} | {x * 100:.2f} | {y * 100:.2f} | {(x - y) * 100:+.2f} |')
    L += ['', '**Трассировка:**', '', '| рука | метрика | файл | ключ |', '|---|---|---|---|']
    for d, nm, runs in rows:
        for r in runs:
            L.append(f'| {nm}-{d} | κ(E), recall(E), val | `{T()}/{r}/result.json` | `by_class[E].kappa`, `by_class[E].recall.mean`, `val_loss` |')
            L.append(f'| {nm}-{d} | активных параметров на токен | `{T()}/{r}/result.json`, `config.json` | `moe.params_active_per_token` (MoE), иначе `params` |') if r == runs[0] else None
            L.append(f"| {nm}-{d} | ток/с | `{T()}/{r}/{TPS['file']}` | {TPS['key']} |")
    L.append(f'| M-std-512, M-std-1536 | подмена по k | `{T()}/p4_4c_M_{{512,1536}}/swap_by_k.json` | `by_class[E].by_k[k].row` |')
    if jload(root, 'p4_4c_MoE_M_512', 'swap_by_k.json'):
        L.append(f'| MoE (E = 13) + M-std-512 | подмена по k | `{T()}/p4_4c_MoE_M_512/swap_by_k.json` | `by_class[E].by_k[k].row` |')
    return '\n'.join(L) + '\n'


def r7(root):
    runs = ['s6_RU25_N80k_s1', 's6_RU25_N80k_s2', 's6_RU25_N80k_s3']
    E = [jload(root, r, 'eval_ru.json')['ckpt.pt'] for r in runs]
    keys = [('within EN', 'kappa_within_en'), ('within RU', 'kappa_within_ru'), ('cross EN→RU', 'kappa_cross_en_ru'), ('cross RU→EN', 'kappa_cross_ru_en')]
    L = ['# Таб. R7 (C6) — шаг 6, RU-25 (f = 0.25), n = 3: κ на отложенных парах при T = 3', '',
         '| сид | ' + ' | '.join(k for k, _ in keys) + ' | within (рука) | cross (рука) | cross / within |', '|---' * 8 + '|']
    W, C, Q = [], [], []
    for r, e in zip(runs, E):
        w = (e['kappa_within_en'] + e['kappa_within_ru']) / 2
        c = (e['kappa_cross_en_ru'] + e['kappa_cross_ru_en']) / 2
        W.append(w); C.append(c); Q.append(c / w)
        L.append(f'| {r[-2:]} | ' + ' | '.join(f(e[k], 100, 1) for _, k in keys) + f' | {w * 100:.2f} | {c * 100:.2f} | {c / w:.3f} |')
    L.append('| среднее ± sd | ' + ' | '.join(ms([e[k] for e in E], 100, 2) for _, k in keys) + f' | {ms(W)} | {ms(C)} | {ms(Q, 1, 3)} |')
    t = pooled_threshold([x * 100 for x in C], [0.8 * x * 100 for x in W])
    L += ['', f"**Ворота κ-cross ≥ 0.8 × within:** разность {t['diff']:+.2f} п.п., порог различимости {max(t['threshold'], 1.0):.2f} п.п. "
          f"(sd_pooled {t['sd_pooled']:.2f}) — **{t['verdict']}** (вердикт владельца 21.10: «в пределах порога различимости»).", '']
    SW = []
    for r in runs:
        z = jload(root, r, 'eval_rows_swap.json') or jload(root, r, 'eval_rows.json')
        SW.append((r, 'eval_rows_swap.json' if jload(root, r, 'eval_rows_swap.json') else 'eval_rows.json', z['ckpt.pt']['swap']))
    rowsw = [('биографии EN, все 6 строк', 'bio_EN_en#all'), ('биографии RU, все 6 строк', 'bio_RU_ru#all'),
             ('биографии EN, полное имя', 'bio_EN_en#full'), ('биографии RU, полное имя', 'bio_RU_ru#full'),
             ('вопрос EN-людям по-русски, все строки', 'question_EN_ru#all'), ('вопрос RU-людям по-английски, все строки', 'question_RU_en#all')]
    L += ['**Подмена по строке, n = 3:**', '', '| режим | s1 | s2 | s3 | среднее ± sd |', '|---|---|---|---|---|']
    for nm, k in rowsw:
        v = [sw[k]['all']['row'] for _, _, sw in SW]
        L.append(f'| {nm} | ' + ' | '.join(f(x, 100, 1) for x in v) + f' | {ms(v, 100, 1)} |')
    L += ['', 'T = 4 по сидам — в приложении C (`C_loop.md`), не здесь.', '', '**Трассировка:**', '', '| сид | метрика | файл | ключ |', '|---|---|---|---|']
    for r, fn, _ in SW:
        L.append(f'| {r[-2:]} | κ | `{T()}/{r}/eval_ru.json` | `ckpt.pt.kappa_{{within_en,within_ru,cross_en_ru,cross_ru_en}}` |')
        L.append(f'| {r[-2:]} | подмена | `{T()}/{r}/{fn}` | `ckpt.pt.swap[режим].all.row` |')
    return '\n'.join(L) + '\n'


# --- Tab. R1 / R2 / R4 (bioS 80K: phase 3.5, step 4, step 5) -------------------------------------------------------------------------
# On the GPU machine the result of a bioS run is <root>/results/<id>.json (analysis/p35_result.py, s5_result.py), the arm A s1 under the id of
# the A grid; in the release it is results/<run>/result.json.
P35_ID = {'p35_cal36_N80k_s1': 'p35_A_N80k_s1'}


def bres(root, run):
    if LAYOUT['dir'] == 'out':
        p = os.path.join(root, 'results', P35_ID.get(run, run) + '.json')
        return json.load(open(p)) if os.path.exists(p) else None
    return jload(root, run)


def bres_trace(run):
    return f"`results/{P35_ID.get(run, run)}.json`" if LAYOUT['dir'] == 'out' else f'`{T()}/{run}/result.json`'


def latent_last(root, run):
    """ the last eval of latent.csv by pass: {pass: {column: value}} -- from latent_summary.json (release) or latent.csv itself """
    s = jload(root, run, 'latent_summary.json')
    if s is not None:
        return {int(k): v for k, v in s['by_pass'].items()}
    p = os.path.join(root, LAYOUT['dir'], run, 'latent.csv')
    if not os.path.exists(p):
        return None
    rows = list(csv.DictReader(open(p)))
    last = rows[-1]['iter']
    return {int(r['pass']): {k: float(v) for k, v in r.items() if k not in ('iter', 'pass', 'timestamp') and v not in ('', None)}
            for r in rows if r['iter'] == last}


def p1(x, nd=1):
    return '—' if x is None else f'{x * 100:.{nd}f}'


R1_ARMS = [('A', ['p35_cal36_N80k_s1', 'p35_A_N80k_s2', 'p35_A_N80k_s3']), ('C', ['p35_C_N80k_s1', 'p35_C_N80k_s2', 'p35_C_N80k_s3']),
           ('C′', ['p35_Cp_N80k_s1', 'p35_Cp_N80k_s2', 'p35_Cp_N80k_s3']), ('B', ['p35_B_N80k_s1'])]


def r1(root):
    L = ['# Таб. R1 — фаза 3.5 при N* = 80K: руки A / C / C′ / B (R3′, E ≈ 3 610)', '',
         '| рука | сид | GPU-рез., МБ (+ память) | FLOP/ток. к R3′ | recall худший / средний | κ | κ QA | κ по T = 1/2/3/4(/5) | '
         'подмена адреса: адрес / текст / иное / невал. | бит/чел | бит/пар. памяти |', '|---|---|---|---|---|---|---|---|---|---|---|']
    for arm, runs in R1_ARMS:
        for r in runs:
            x = bres(root, r)
            g = x['gpu_resident']
            mem = f" (+{g['memory_bf16'] / 2 ** 20:.1f})" if g.get('memory_bf16') else ''
            byT = '/'.join(p1(v) for _, v in sorted((x.get('kappa_by_T') or {}).items(), key=lambda kv: int(kv[0])))
            sw = (x.get('swap') or {}).get('all')
            sws = ' / '.join(f'{sw[k] * 100:.2f}' for k in ('addr', 'text', 'other', 'invalid')) if sw else '—'
            bm = x.get('bits_per_memory_param')
            L.append(f"| {arm} | s{r[-1]} | {g['gpu_resident'] / 2 ** 20:.1f}{mem} | {x['flops_rel_r3p']:.3f} | {p1(x['recall'])} / {p1(x['recall_mean'])} | "
                     f"{p1(x['kappa'])} | {p1(x['kappa_qa'])} | {byT or '—'} | {sws} | {x['bits_per_person']:.2f} | {'—' if bm is None else f'{bm:.3f}'} |")
    L += ['', '| рука | n | recall худший | κ | κ QA |', '|---|---|---|---|---|']
    for arm, runs in R1_ARMS:
        xs = [bres(root, r) for r in runs]
        L.append(f"| {arm} | {len(xs)} | {ms([x['recall'] for x in xs], 100, 1)} | {ms([x['kappa'] for x in xs], 100, 1)} | "
                 f"{ms([x['kappa_qa'] for x in xs], 100, 1)} |")
    L += ['', 'GPU-резидентно — веса и активации инференса (bf16, батч 64 × 512), МиБ; память C / C′ — за шиной (адрес известен до forward). '
          'recall — худший атрибут на bio-only людях при полном бюджете; κ — bio-only пары; подмена адреса — вклад памяти Y в вопрос про X.', '',
          '**Трассировка:**', '', '| рука | метрика | файл | ключ |', '|---|---|---|---|']
    for arm, runs in R1_ARMS:
        for r in runs:
            L.append(f'| {arm} s{r[-1]} | все столбцы | {bres_trace(r)} | `gpu_resident`, `flops_rel_r3p`, `recall`, `recall_mean`, `kappa`, '
                     f'`kappa_qa`, `kappa_by_T`, `swap.all`, `bits_per_person`, `bits_per_memory_param` |')
    return '\n'.join(L) + '\n'


R2_IDX = [('I-att', 's4_Iatt_N80k_s1'), ('I-sum', 's4_Isum_N80k_s1'), ('I-att-max', 's4_Iattmax_N80k_s1')]
R2_ISUM = ['s4_Isum_N80k_s1', 's4_Isum_N80k_s2', 's4_Isum_N80k_s3']
R2_C = ['p35_C_N80k_s1', 'p35_C_N80k_s2', 'p35_C_N80k_s3']


def r2(root):
    L = ['# Таб. R2 — шаг 4: индекс без оракула (I-sum / I-att / I-att-max) против оракула C, bioS 80K', '',
         '| рука | recall худший | κ | κ QA | подмена строк полного имени, био / вопр. | масса на строках полного имени (I-sum — доля кандидатов) | '
         'обратные вопросы |', '|---|---|---|---|---|---|---|']
    cs = [bres(root, r) for r in R2_C]
    L.append(f"| C (оракул, ×3) | {min(x['recall'] for x in cs) * 100:.1f}–{max(x['recall'] for x in cs) * 100:.1f} | "
             f"{st.mean(x['kappa'] for x in cs) * 100:.1f} | {st.mean(x['kappa_qa'] for x in cs) * 100:.1f} | "
             f"{st.mean(x['swap']['all']['addr'] for x in cs) * 100:.1f} (адрес по id) | — | — |")
    for nm, r in R2_IDX:
        x = bres(root, r)
        sw = (jload(root, r, 'swap_index_row.json') or {}).get('ckpt.pt')
        rq = (jload(root, r, 'reverse_q.json') or {}).get('ckpt.pt')
        lat = latent_last(root, r)
        mass = lat[max(lat)]['mass_full_attr'] if lat else None
        rev = '—' if rq is None else f"{rq['accuracy'] * 100:.2f} %"
        L.append(f"| {nm} s1 | {x['recall'] * 100:.2f} | {p1(x['kappa'])} | {p1(x['kappa_qa'])} | "
                 f"{p1(sw['bio']['all']['row']) if sw else '—'} / {p1(sw['question']['all']['row']) if sw else '—'} | "
                 f"{'—' if mass is None else f'{mass:.3f}'} | {rev} |")
    L += ['', '**I-sum ×3 против C ×3 (правило ревизии):**', '', '| мера | I-sum s1 / s2 / s3 | среднее | C s1 / s2 / s3 | среднее | разность | порог | итог |',
          '|---|---|---|---|---|---|---|---|']
    I = [bres(root, r) for r in R2_ISUM]
    meas = [('κ bio-only', lambda x: x['kappa']), ('κ QA', lambda x: x['kappa_qa']), ('recall худший', lambda x: x['recall']),
            ('κ при T = 1', lambda x: x['kappa_by_T']['1']), ('κ при T = 4', lambda x: x['kappa_by_T']['4'])]
    for nm, fn in meas:
        a, b = [fn(x) * 100 for x in I], [fn(x) * 100 for x in cs]
        t = pooled_threshold(a, b)
        thr = max(t['threshold'], 1.0)
        verdict = 'в пределах порога' if abs(t['diff']) <= thr else ('выше' if t['diff'] > 0 else 'ниже')
        L.append(f"| {nm} | {' / '.join(f'{v:.2f}' for v in a)} | {st.mean(a):.2f} | {' / '.join(f'{v:.2f}' for v in b)} | {st.mean(b):.2f} | "
                 f"{t['diff']:+.2f} | {thr:.2f} | {verdict} |")
    L += ['', 'Подмена строк полного имени — доля ответов «по строке» Y в биографии / вопросе про X; масса — доля веса чтения на строках '
          'полного имени в точках чтения атрибутов, последняя оценка обучения. Порог — max(2·sd_pooled·√(1/3 + 1/3), 1 п.п.).', '',
          '**Трассировка:**', '', '| рука | метрика | файл | ключ |', '|---|---|---|---|']
    for r in R2_C + R2_ISUM:
        L.append(f'| {r} | recall, κ, κ QA, κ по T | {bres_trace(r)} | `recall`, `kappa`, `kappa_qa`, `kappa_by_T`, `swap.all.addr` |')
    for nm, r in R2_IDX:
        L.append(f'| {nm} s1 | подмена строк | `{T()}/{r}/swap_index_row.json` | `ckpt.pt.bio|question.all.row` |')
        L.append(f'| {nm} s1 | обратные | `{T()}/{r}/reverse_q.json` | `ckpt.pt.accuracy` |')
        lt = f'`{T()}/{r}/latent_summary.json`' if LAYOUT['dir'] == '' else f'`{T()}/{r}/latent.csv`'
        L.append(f'| {nm} s1 | масса | {lt} | `mass_full_attr`, последняя оценка, последний проход |')
    return '\n'.join(L) + '\n'


def r4(root):
    a, b = bres(root, 's5a_acc_Isum_N80k_s1'), bres(root, 's5b_acc_Isum_N80k_s1')
    ga, gb = jload(root, 's5a_acc_Isum_N80k_s1', 'accum_groups.json'), jload(root, 's5b_acc_Isum_N80k_s1', 'accum_groups.json')
    gate = 0.8 * a['old']['kappa_base']
    def rr(x, k1, k2):
        return f'{x[k1] * 100:.2f} / {x[k2] * 100:.2f}'
    def old(x):
        o = x['old']
        return (f"{rr(o, 'recall_base', 'recall_mean_base')} → {rr(o, 'recall_acc', 'recall_mean_acc')}",
                f"{o['kappa_base'] * 100:.2f} / {o['kappa_qa_base'] * 100:.2f} → {o['kappa_acc'] * 100:.2f} / {o['kappa_qa_acc'] * 100:.2f}")
    oa, ob = old(a), old(b)
    def ch(x):
        w = x['weights']
        return f"{w['old_rows_changed']:,} из {w['old_rows']:,} (тронуто новыми документами {w['old_rows_touched']:,}; медиана ‖Δv‖/‖v‖ " \
               f"{w['old_rows_changed_rel_norm_median']:.2f})".replace(',', ' ')
    L = ['# Таб. R4 — шаг 5: накопление 20K новых людей на чекпойнте I-sum s1 (5a — учатся только новые строки; 5b — все строки)', '',
         '| мера | 5a | 5b |', '|---|---|---|',
         f"| новые: recall худший / средний | {rr(a['new'], 'recall', 'recall_mean')} | {rr(b['new'], 'recall', 'recall_mean')} |",
         f"| новые: κ (ворота ≥ 0.8 × κ старых = {gate * 100:.1f}) | {a['new']['kappa'] * 100:.2f} ({'да' if a['new']['kappa'] >= gate else 'нет'}) | "
         f"{b['new']['kappa'] * 100:.2f} ({'да' if b['new']['kappa'] >= gate else 'нет'}) |",
         f"| новые — 9 омонимов без своих строк: recall худший / средний | {rr(ga['new']['homonym']['in'], 'recall', 'recall_mean')} | "
         f"{rr(gb['new']['homonym']['in'], 'recall', 'recall_mean')} |",
         f'| старые: recall худший / средний, база → после | {oa[0]} | {ob[0]} |',
         f'| старые: κ / κ QA, база → после | {oa[1]} | {ob[1]} |',
         f'| изменённых старых строк | {ch(a)} | {ch(b)} |', '',
         'Ствол заморожен в обоих вариантах; поток — только биографии новых людей, 3 600 экспозиций.', '',
         '**Трассировка:**', '', '| вариант | метрика | файл | ключ |', '|---|---|---|---|']
    for v in ('5a', '5b'):
        r = f's{v}_acc_Isum_N80k_s1'
        L.append(f'| {v} | новые, старые, строки | {bres_trace(r)} | `new.recall`, `new.recall_mean`, `new.kappa`, `old.*`, `weights.*` |')
        L.append(f'| {v} | омонимы | `{T()}/{r}/accum_groups.json` | `new.homonym.in.recall`, `recall_mean` |')
    return '\n'.join(L) + '\n'


def b1(root):
    """ Appendix B (owner 06.11): κ by the load of the name rows, G-std against M-std s1 (analysis/g_load.py, 05.11; evaluation only) --
    the bins of the pairs' load (1 lowest ... 4); empty where g_load.json is absent (a release without it keeps its tables) """
    g, m = jload(root, 'p4_G_std', 'g_load.json'), jload(root, 'p4_M_std', 'g_load.json')
    if g is None or m is None:
        return ''
    name = {'a': '(а) другие люди с той же n-граммой имени', 'b': '(б) чужие n-граммы в тех же строках', 'c': '(в) текстовые документы с той же n-граммой (0 / > 0)'}
    L = ['# Таб. B1 — нагрузка строк имени и κ по корзинам нагрузки пары (1 — наименьшая … 4), G-std и M-std, один сид', '',
         '| нагрузка | G-std, E = 100 | G-std, E = 300 | M-std, E = 100 | M-std, E = 300 |', '|---|---|---|---|---|']
    def cell(o, e, k):
        v = o['by_class'][e]['loads'].get(k)
        if v is None:
            return '0 по построению'
        return ' / '.join(f"{100 * b['kappa']:.1f}" for b in v['bins'] if b['n'])
    for k in ('a', 'b', 'c'):
        L.append(f'| {name[k]} | ' + ' | '.join(cell(o, e, k) for o in (g, m) for e in ('100', '300')) + ' |')
    L.append('| минимальная нагрузка по всем видам | ' + ' | '.join(f"{100 * o['by_class'][e]['min_all']['kappa']:.1f}" for o in (g, m) for e in ('100', '300')) + ' |')
    L.append('| κ всех пар (повторная оценка) | ' + ' | '.join(f"{100 * o['by_class'][e]['kappa']:.2f}" for o in (g, m) for e in ('100', '300')) + ' |')
    L += ['', f"Доля строк G с хотя бы одной чужой n-граммой — {100 * g['extra']['share_rows_with_foreign']:.0f} %; у (в) 75 % пар без нагрузки — две корзины.", '',
          '**Трассировка:**', '', '| рука | метрика | файл | ключ |', '|---|---|---|---|']
    for r in ('p4_G_std', 'p4_M_std'):
        L.append(f'| {r} | κ по корзинам | `{T()}/{r}/g_load.json` | `by_class[E].loads[вид].bins[*].kappa`, `min_all`, `kappa` |')
    return '\n'.join(L) + '\n'


# --- LaTeX: every result table of the markdown (not the traces), the same cells ----------------------------------------------------------
TEX_SUB = [('\\', r'\textbackslash{}'), ('&', r'\&'), ('%', r'\%'), ('#', r'\#'), ('_', r'\_'), ('{', r'\{'), ('}', r'\}'), ('~', r'\~{}'),
           ('^', r'\^{}'), ('±', r'$\pm$'), ('−', r'$-$'), ('≈', r'$\approx$'), ('≥', r'$\geq$'), ('≤', r'$\leq$'), ('×', r'$\times$'),
           ('→', r'$\to$'), ('κ', r'$\kappa$'), ('α', r'$\alpha$'), ('≡', r'$\equiv$'), ('√', r'$\surd$'), ('·', r'$\cdot$'), ('′', r"$'$"), ('‖', r'$\|$'),
           ('⊗', r'$\otimes$'), ('Δ', r'$\Delta$'), ('₀', r'$_0$'), ('₁', r'$_1$'), ('₂', r'$_2$'), ('*', r'$^*$'), ('—', '---'), ('–', '--'), ('§', r'\S{}'), ('…', r'\ldots{}'), ('²', r'$^2$'), ('η', r'$\eta$'), ('†', r'$^\dagger$')]


# English for the paper's LaTeX tables (--tex-lang en): phrases first (longest first), then single words; a Cyrillic letter left over stops
# the generation, so a new Russian header cannot slip into the paper untranslated. docs/paper/tables/*.md stay in Russian.
EN_PHRASES = {
    # owner 13.11 / 17.11: R5 at n = 3, R7 with d = 512, B4 with M-adagrad-960 (the captions themselves -- TEX_CAPTIONS)
    'фаза 4b, n = 3: κ-real@64 по корзинам N_fact (среднее по атрибутам; среднее ± sd по трём сидам), val Википедии': 'phase 4b, n = 3: κ-real@64 by bucket of N_fact, Wikipedia val',
    'разности между руками (средние по сидам; в скобках — порог max(2 · sd_pooled · √(2/3), 1 п.п.))': 'differences between the arms (means over the seeds; in brackets — the threshold)',
    'шаг строки в её собственном времени: lr(t) = max(1e-2, a/√t), a = 0.08, t — счётчик обновлений строки; стенд текста d = 960 и 512, n = 3 (среднее ± sd; M-std-512 — четыре прогона)':
        'the row step in the row\'s own time; the text stand, d = 960 and 512, n = 3',
    '; M-adagrad-960 — сид 1': '; M-adagrad-960 — seed 1',
    'строки за шиной на разреженном AdaGrad (η = 0.08, ε = 1e-10, без затухания, накопитель fp16); ствол, W_o, гейт — AdamW; шаг не затухал (§sec:rowstep)':
        'the rows behind the bus on a sparse AdaGrad (η = 0.08, eps 1e-10, no decay, fp16 accumulator); backbone, W_o, gate: AdamW; the step did not decay (§sec:rowstep)',   # owner 22.11: no em dash in the paper's text
    'разность': 'difference',
    # Tab. R7 and Tab. B4 (owner 11.11): the row step
    'шаг строки в её собственном времени: lr(t) = max(1e-2, a/√t), a = 0.08, t — счётчик обновлений строки; стенд текста d = 512, 960, 1536 '
    '(n = 3, среднее ± sd; M-std-512 — четыре прогона) и 2304 (один сид, строки int8)':
        'the row step in the row\'s own time: lr(t) = max(1e-2, a/√t), a = 0.08, t — the row\'s update count; the text stand, d = 512, 960, 1536 '
        '(n = 3, mean ± sd; M-std-512 — four runs) and 2304 (one seed, int8 rows)',
    'шаг строки в её собственном времени: lr(t) = max(1e-2, a/√t), a = 0.08, t — счётчик обновлений строки; стенд текста d = 512, 960, 1536 '
    'и 2304 (n = 3, среднее ± sd; M-std-512 — четыре прогона; M-std-2304 — один сид; при d = 2304 строки int8)':
        'the row step in the row\'s own time: lr(t) = max(1e-2, a/√t), a = 0.08, t — the row\'s update count; the text stand, d = 512, 960, 1536 '
        'and 2304 (n = 3, mean ± sd; M-std-512 — four runs; M-std-2304 — one seed; int8 rows at d = 2304)',
    'шаг строки в её собственном времени: lr(t) = max(1e-2, a/√t), a = 0.08, t — счётчик обновлений строки; стенд текста d = 960, n = 3 (среднее ± sd)':
        'the row step in the row\'s own time: lr(t) = max(1e-2, a/√t), a = 0.08, t — the row\'s update count; the text stand, d = 960, n = 3 (mean ± sd)',
    'шаг строки: контроли; стенд текста d = 960, один сид (база M-std-960 — n = 3)': 'the row step: controls; the text stand, d = 960, one seed (the base M-std-960 — n = 3)',
    '**Стенд пола (bioS, ствол 5M), один сид:**': 'The floor stand (bioS, 5M backbone), one seed', 'Стенд пола (bioS, ствол 5M), один сид:': 'The floor stand (bioS, 5M backbone), one seed', 'Стенд пола (bioS, ствол 5M), один сид': 'The floor stand (bioS, 5M backbone), one seed',
    'подмена k = 0, E = 10': 'swap k = 0, E = 10', 'изменение рецепта': 'change of the recipe', '(сид 1)': '(seed 1)', 'M₀ lowE (база)': 'M₀ lowE (base)', 'база': 'the base',
    'lr строк 3e-2 при df = df_text + df_bio ≤ 30 (классы E = 10 и 30), 1e-2 у остальных': 'row lr 3e-2 where df = df_text + df_bio ≤ 30 (classes E = 10, 30), 1e-2 elsewhere',
    'lr строк 3e-2 только у строк сущностей (df_bio > 0 и df ≤ 30), 1e-2 у всех остальных, включая текстовые': 'row lr 3e-2 only on entity rows (df_bio > 0, df ≤ 30), 1e-2 on all others, text rows included',
    'градиент в сумму строк только на позициях значений атрибутов (разметка генератора; оракул)': 'the gradient into the row sum only at attribute-value positions (generator labels; an oracle)',
    'рецепт 4a: строки — параметр на карте, N(0, 0.02²), lr 1e-2': 'recipe 4a: rows a parameter on the card, N(0, 0.02²), lr 1e-2',
    'строки полного имени инициализированы дампом замороженного A₀ того же стенда (норма 3 × 0.02 × √384), затем обычный рецепт':
        'full-name rows initialized by a dump of the frozen A₀ of the same stand (norm 3 × 0.02 × √384), then the usual recipe',
    'lr строки max(1e-2, a/√t), t — её счётчик шагов с ненулевым градиентом': 'row lr max(1e-2, a/√t), t: the row\'s count of steps with a nonzero gradient',
    'таблица строк — в своём AdaGrad (без затухания, накопитель с 0, eps 1e-10); ствол, W_o, гейт — AdamW': 'the row table on its own AdaGrad (no decay, accumulator from 0, eps 1e-10); backbone, W_o, gate: AdamW',
    'один сид на руку MoE': 'one seed per MoE arm', '(среднее ± sd) у': '(mean ± sd) for', 'ток/с — сид 1': 'tokens/s — seed 1', 'прочие руки MoE — один сид': 'the other MoE arms — one seed',
    'порог различимости': 'distinguishability threshold', 'и всех рук d = 960': 'and all arms at d = 960', 'ток/с при d = 512 и 1536 — сид 1': 'tokens/s at d = 512 and 1536 — seed 1',
    'рецепт строк × d_v на стенде шага 0 (M₀, bioS, ствол 5M), один сид': 'the row recipe × d_v on the step-0 stand (M₀, bioS, 5M backbone), one seed',
    '4a: N(0, 0.02), lr 1e-2 постоянный': '4a: N(0, 0.02), constant lr 1e-2', 'bioS: N(0, 1), 5 × lr ствола по расписанию': 'bioS: N(0, 1), 5 × the backbone\'s scheduled lr',
    'рецепт строк': 'row recipe', 'подмена всех строк имени, E = 10': 'swap of all name rows, E = 10',
    'фаза 4a: петлевой ствол 3⊗4 (d = 1856), руки A, M, G, один сид': 'phase 4a: the looped backbone 3⊗4 (d = 1856), arms A, M, G, one seed',
    'нагрузка строк имени и κ по корзинам нагрузки пары (1 — наименьшая … 4), G-std и M-std, один сид': 'the load of the name rows and κ by the bins of a pair\'s load (1 lowest … 4), G-std and M-std, one seed',
    '(а) другие люди с той же n-граммой имени': '(a) other people with the same n-gram of the name', '(б) чужие n-граммы в тех же строках': '(b) foreign n-grams in the same rows',
    '(в) текстовые документы с той же n-граммой (0 / > 0)': '(c) text documents with the same n-gram (0 / > 0)', '0 по построению': '0 by construction',
    'минимальная нагрузка по всем видам': 'the lowest load of every kind', 'κ всех пар (повторная оценка)': 'κ of all pairs (re-evaluation)', 'нагрузка': 'load', '≈ 38M + строки, n =': '≈ 38M + rows, n =', 'κ по E': 'κ by E', 'один сид': 'one seed', 'см. §7': 'see §7', 'общий эксперт': 'shared expert', 'активных параметров на токен': 'active parameters per token',
    'обновление на хосте за шаг: M-std-960 — 2 000 шагов, M-std-cache — весь прогон (медианы шагов ≥ 100)': 'the host update per step: M-std-960 — 2 000 steps, M-std-cache — the whole run (medians of steps ≥ 100)',
    'обновление на хосте': 'host update', 'строк на микробатч (медиана)': 'rows per micro-batch (median)',
    'строк на шаг, с повторами по микробатчам': 'rows per step, with repeats across micro-batches', 'Adam, мс на 1 000 строк шага': 'Adam, ms per 1 000 rows of a step',
    'Таб. ': '', 'фаза 3.5 при': 'phase 3.5 at', 'руки': 'arms', 'шаг 4: индекс без оракула': 'step 4: the index without an oracle',
    'против оракула': 'against the oracle', 'против': 'vs', 'фаза 4a:': 'phase 4a:', 'R5 — фаза 4b:': 'R5, phase 4b:', 'фаза 4b:': 'phase 4b:', 'фаза 4c:': 'phase 4c:',
    'шаг 5: накопление 20K новых людей на чекпойнте I-sum s1': 'step 5: accumulating 20K new people on the I-sum s1 checkpoint',
    '5a — учатся только новые строки; 5b — все строки': '5a — only the new rows learn; 5b — all rows learn', 'шаг 6': 'step 6',
    'GPU-рез., МБ (+ память)': 'GPU-resident, MiB (+ memory)', 'FLOP/ток. к': 'FLOP/token vs', 'recall худший / средний': 'recall worst / mean',
    'κ по T = 1/2/3/4(/5)': 'κ at T = 1/2/3/4(/5)', 'подмена адреса: адрес / текст / иное / невал.': 'address swap: address / text / other / invalid',
    'бит/чел': 'bits/person', 'бит/пар. памяти': 'bits/memory param.', 'recall худший': 'recall worst',
    'подмена строк полного имени, био / вопр.': 'full-name row swap, bio / question',
    'масса на строках полного имени (I-sum — доля кандидатов)': 'mass on the full-name rows (I-sum: share of candidates)',
    'обратные вопросы': 'reverse questions', 'C (оракул, ×3)': 'C (oracle, ×3)', '(адрес по id)': '(address by id)',
    'I-sum ×3 против C ×3 (правило ревизии)': 'I-sum ×3 vs C ×3 (revision rule)', 'в пределах порога': 'within the threshold',
    'κ при T = 1': 'κ at T = 1', 'κ при T = 4': 'κ at T = 4', 'κ bio-only': 'κ bio-only',
    'A-std и M-std (12 × 960), n = 3 (s1–s3), среднее ± sd': 'A-std and M-std (12 × 960), n = 3 (s1–s3), mean ± sd',
    'PopQA (после починки)': 'PopQA (repaired decoding)', 'ток/с (медиана)': 'tokens/s (median)', 'ток/с': 'tokens/s',
    'петлевой ствол против стандартного при равных параметрах': 'the looped backbone against the standard one at equal parameters',
    'петля 3⊗4, d = 1856': 'loop 3⊗4, d = 1856', 'ствол': 'backbone', 'параметры, M': 'parameters, M',
    'bioS 80K, ствол R3′ (1.2M): фаза 3.5 (A, B, C) и шаг 4 (I-sum, I-att, I-att-max)': 'bioS 80K, backbone R3′ (1.2M): phase 3.5 (A, B, C) and step 4 (I-sum, I-att, I-att-max)',
    'нет памяти, ствол шире': 'no memory, wider backbone', 'нет памяти': 'no memory', 'оракул: строка на человека': 'oracle: a row per person',
    'индекс, сумма кандидатов': 'index, sum of candidates', 'индекс, обучаемый выбор (max)': 'index, learned selection (max)',
    'индекс, обучаемый выбор': 'index, learned selection', 'адрес': 'address', 'параметры ствола / памяти, M': 'parameters backbone / memory, M',
    'recall средний': 'recall mean', 'бит/пар. ствола': 'bits/backbone param.', 'подмена всех строк сущности, био / вопр.': 'swap of all the entity\'s rows, bio / question',
    'подмена строк полного имени, био / вопр.': 'swap of the full-name rows, bio / question', '(адрес)': '(address)',
    'bioS 20K: петля против плотных стволов при равных параметрах (ревизия 29.09)': 'bioS 20K: the loop against dense backbones at equal parameters (revision 29.09)',
    'плотный, 6 слоёв, d = 128': 'dense, 6 layers, d = 128', 'плотный, 3 слоя, d = 182': 'dense, 3 layers, d = 182', 'петля 2⊗3, d = 222': 'loop 2⊗3, d = 222',
    'параметры ствола, M': 'backbone parameters, M', 'κ по сидам': 'κ by seed',
    'сводка предрегистрации: стенды статьи и весь проект': 'summary of the pre-registration: the stands of the paper and the whole project',
    'стенды статьи': 'stands of the paper', 'весь проект': 'whole project', 'оценённых предсказаний (ошибка «да» / «нет»)': 'scored predictions',
    'не сбылись (ошибка владельца «да»)': 'failed', 'направление неверно': 'direction wrong',
    'величина или порог при верном направлении': 'magnitude or threshold wrong, direction right', 'сравнение не различимо': 'not distinguishable at n = 3',
    'постановка и условия': 'setup and launch conditions', 'снято (отозвано до чисел)': 'withdrawn before the numbers',
    'без исхода («не проверено», «в пределах порога»)': 'without an outcome (not checked; within the threshold)',
    'записаны после чисел (не предсказания)': 'recorded after the numbers (not predictions)',
    'четыре руки одного ствола (12 × 960); A-std и M-std — n = 3 (s1–s3), среднее ± sd; G-std и M+G-std — один сид': 'four arms of one backbone (12 × 960); A-std and M-std — n = 3 (s1–s3), mean ± sd; G-std and M+G-std — one seed',
    'подмена всех строк имени, E = 10': 'swap of all name rows, E = 10',
    'фаза 4a, M-std-960 за шиной: шаг без кэша и с кэшем горячих строк (2 000 шагов, медианы шагов ≥ 100)': 'phase 4a, M-std-960 behind the bus: the step without and with the hot-row cache (2 000 steps, medians of steps ≥ 100)',
    'без кэша': 'no cache', 'с кэшем': 'with the cache', 'доля от A-std': 'ratio to A-std', 'попадание в кэш': 'cache hit rate',
    'строк в кэше / окно, шагов': 'rows in the cache / window, steps', 'шаг, мс': 'step, ms', 'ожидание обновления строк на хосте, мс': 'wait for the host update of the rows, ms',
    '8-битный Adam на хосте, мс': '8-bit Adam on the host, ms', 'сбор строк на хосте, мс': 'gather of rows on the host, ms', 'копирование строк на карту, мс': 'copy of rows to the GPU, ms',
    'градиенты строк на хост, мс': 'row gradients to the host, ms', 'ожидание строк микробатча, мс': 'wait for the rows of a microbatch, ms',
    'обновление кэша (окно, выбор, догрузка), мс': 'cache refresh (window, choice, upload), ms',
    'разность M − A': 'difference M − A', 'M − A (порог ревизии)': 'M − A (revision threshold)', 'порог (n = 3)': 'threshold (n = 3)', 'порог': 'threshold',
    'Разгрузка (val на одном срезе 4a)': 'Unloading (val on the same 4a slice)', 'разность с A-std': 'difference to A-std',
    'текст 750M + биографии 242M + вопросы 75M': 'text 750M + biographies 242M + questions 75M', 'тот же поток + память': 'the same stream + memory',
    'тот же текст 750M без bioS, 4 096 шагов (≈ 1.43 эпохи)': 'the same 750M text without bioS, 4 096 steps (≈ 1.43 epochs)',
    'текст 1.07B без bioS (свежий)': 'text 1.07B without bioS (fresh)', 'поток': 'stream',
    'новые: recall худший / средний': 'new: recall worst / mean', 'новые: κ (ворота ≥ 0.8 × κ старых =': 'new: κ (gate ≥ 0.8 × κ of the old =',
    'новые — 9 омонимов без своих строк: recall худший / средний': 'new — 9 homonyms without own rows: recall worst / mean',
    'старые: recall худший / средний, база → после': 'old: recall worst / mean, base → after', 'старые: κ / κ QA, база → после': 'old: κ / κ QA, base → after',
    'изменённых старых строк': 'old rows changed', 'тронуто новыми документами': 'touched by new documents', 'медиана': 'median',
    'κ-real@64 по корзинам N_fact (среднее по атрибутам), val Википедии': 'κ-real@64 by bucket of N_fact (mean over attributes), Wikipedia val',
    'ширина ствола (12 слоёв), A-std и M-std на потоке 4a': 'backbone width (12 layers), A-std and M-std on the 4a stream',
    'подмена по строке, k = 0': 'row swap, k = 0',
    'свип окна чтения W на стенде 4c': 'the sweep of the reading window W on the 4c stand', '— один сид, W = 128 — n = 3': '— one seed, W = 128 — n = 3',
    'подмена по строке, k = 0, E = 10 / 300': 'row swap, k = 0, E = 10 / 300', 'сидов': 'seeds',
    'ствол 760M (d = 2304) и 340M (d = 1536) на том же миллиарде токенов: A-std-2304 и M-lr-sqrt-2304 — n = 3 (среднее ± sd), прочие — один сид': 'a 760M (d = 2304) and a 340M (d = 1536) backbone on the same billion tokens: A-std-2304 and M-lr-sqrt-2304 — n = 3 (mean ± sd), the others — one seed', 'строки int8': 'int8 rows', 'M-std-512 (≈ 38M + строки) против A-std-1536 (≈ 340M), κ по E': 'M-std-512 (≈ 38M + rows) vs A-std-1536 (≈ 340M), κ by E',
    'κ на отложенных парах при T = 3': 'κ on held-out pairs at T = 3', 'within (рука)': 'within (arm)', 'cross (рука)': 'cross (arm)',
    'Подмена по строке, n = 3': 'Row swap, n = 3', 'биографии EN, все 6 строк': 'biographies EN, all 6 rows', 'биографии RU, все 6 строк': 'biographies RU, all 6 rows',
    'биографии EN, полное имя': 'biographies EN, full name', 'биографии RU, полное имя': 'biographies RU, full name',
    'вопрос EN-людям по-русски, все строки': 'question to EN people in Russian, all rows', 'вопрос RU-людям по-английски, все строки': 'question to RU people in English, all rows',
}
EN_WORDS = {'рука': 'arm', 'сид': 'seed', 'мера': 'measure', 'среднее': 'mean', 'разность': 'difference', 'итог': 'verdict', 'да': 'yes', 'нет': 'no',
            'из': 'of', 'режим': 'mode', 'выше': 'above', 'ниже': 'below', 'при': 'at', 'и': 'and'}


def en(c):
    for a in sorted(EN_PHRASES, key=len, reverse=True):
        c = c.replace(a, EN_PHRASES[a])
    for a, b in EN_WORDS.items():
        c = re.sub(rf'(?<![\w]){a}(?![\w])', b, c)
    left = re.findall(r'[А-Яа-яЁё]+', c)
    assert not left, f'untranslated in a paper table: {left} in {c!r}'
    return c


def tex_cell(c):
    c = c.strip()
    c = c.replace('**', '')
    for a, b in TEX_SUB:
        c = c.replace(a, b)
    c = c.replace('`', '')
    c = re.sub(r'\\S\{\}(sec:\w+)', r'\\S\\ref{\1}', c)      # owner 22.11: «§sec:x» in a cell -> \S\ref{sec:x}
    # owner 17.11: the spread and the threshold of a difference in small type
    c = re.sub(r'(\S) \$\\pm\$ (\S+)', r'\1\\,{\\scriptsize$\\pm$\\,\2}', c)
    c = re.sub(r'^((?:\+|-|\$-\$)?[\d.]+) \(([\d.]+)\)$', r'\1\\,{\\scriptsize(\2)}', c)
    return c.replace(' $^\\dagger$', '$^\\dagger$')


def md_tables(md):
    """ [(caption, rows)] -- every markdown table but the traces; the caption is the heading / bold line above it """
    out, cap, rows, trace = [], '', None, False
    for l in md.split('\n'):
        if l.startswith('|'):
            if rows is None:
                rows = []
            if not l.startswith('|---'):
                rows.append([c for c in l.strip()[1:-1].split(' | ')])
            continue
        if rows is not None:
            if not trace:
                out.append((cap, rows))
            rows = None
        t = l.strip()
        if t.startswith('#'):
            cap = t.lstrip('#').strip(); trace = False
        elif t.startswith('**') and t:
            trace = 'Трассировка' in t
            if not trace:
                cap = t.strip('*').rstrip(':').strip()
    if rows is not None and not trace:
        out.append((cap, rows))
    return out


ELOW = ('1', '2', '3', '5', '10', '30', '100', '300')
SEEDS3 = lambda b: [b, b + '_s2', b + '_s3']
ROWSTEP_960 = [   # Tab. B4 (owner 11.11): (label, run, the line of its config)
    ('M-lr-df', 'p4_5b_M_lr_df', 'lr строк 3e-2 при df = df_text + df_bio ≤ 30 (классы E = 10 и 30), 1e-2 у остальных'),
    ('M-lr-bio', 'p4_5b_M_lr_bio', 'lr строк 3e-2 только у строк сущностей (df_bio > 0 и df ≤ 30), 1e-2 у всех остальных, включая текстовые'),
    ('M-mask-oracle', 'p4_5b_M_mask_oracle', 'градиент в сумму строк только на позициях значений атрибутов (разметка генератора; оракул)')]
ROWSTEP_FLOOR = [('M₀ lowE (база)', 'p4_step0c_M0_lowE', 'рецепт 4a: строки — параметр на карте, N(0, 0.02²), lr 1e-2'),
                 ('M₀-dump-lowE', 'p4_5b_M0_dump_lowE', 'строки полного имени инициализированы дампом замороженного A₀ того же стенда (норма 3 × 0.02 × √384), затем обычный рецепт')] + [
    (f'√t, a = {a}', f'p4_5b_M0_sqrt_a{c}', 'lr строки max(1e-2, a/√t), t — её счётчик шагов с ненулевым градиентом') for a, c in
    (('0.03', '003'), ('0.05', '005'), ('0.08', '008'), ('0.12', '012'), ('0.20', '020'))] + [
    ('AdaGrad, η = 0.08', 'p4_5b_M0_adagrad_008', 'таблица строк — в своём AdaGrad (без затухания, накопитель с 0, eps 1e-10); ствол, W_o, гейт — AdamW')]


ADAGRAD_960 = ('M-adagrad-960', 'p4_5b_M_adagrad_960_f16',
               'строки за шиной на разреженном AdaGrad (η = 0.08, ε = 1e-10, без затухания, накопитель fp16); ствол, W_o, гейт — AdamW; шаг не затухал (§sec:rowstep)')   # owner 22.11


def swap0(root, r, e='10'):
    s = jload(root, r, 'swap_by_k.json')
    return None if s is None else s['by_class'][e]['by_k']['0']


def r7_rowstep(root):
    """ Tab. R7 (owner 11.11): the row step in the row's own time -- M-lr-sqrt-960, M-std-960, A-std-960 at n = 3 (κ by E, recall(10), the row swap at
    k = 0, E = 10, val, tokens/s) and the floor stand (one seed): M₀ lowE and √t with a = 0.08, κ at E = 1 … 300 """
    arms = [('M-lr-sqrt-960', SEEDS3('p4_5b_M_lr_sqrt_a008')), ('M-std-960', SEEDS3('p4_M_std')), ('A-std-960', SEEDS3('p4_A_std'))]
    big = [('M-lr-sqrt-1536', SEEDS3('p4_5b_M_lr_sqrt_1536')), ('M-std-1536', SEEDS3('p4_4c_M_1536')), ('A-std-1536', SEEDS3('p4_4c_A_1536')),
           ('M-lr-sqrt-2304, строки int8', SEEDS3('p4_5b_M_lr_sqrt_2304_int8')), ('M-std-2304, строки int8', ['p4_5a_M_2304_int8']),
           ('A-std-2304', SEEDS3('p4_5a_A_2304'))]   # owner 22.11: 760M -- the row step and the dense backbone at n = 3, the constant step one seed
    floor = [('M₀ lowE', 'p4_step0c_M0_lowE'), ('√t, a = 0.08', 'p4_5b_M0_sqrt_a008')]
    rs = {r: jload(root, r) for _, ns in arms for r in ns} | {r: jload(root, r) for _, r in floor}
    if any(x is None for x in rs.values()):
        return ''
    a512 = [('M-lr-sqrt-512', SEEDS3('p4_5b_M_lr_sqrt_512')), ('M-std-512', ['p4_4c_M_512', 'p4_4c_M_512_rerun', 'p4_4c_M_512_s2', 'p4_4c_M_512_s3'])]
    r512 = {r: jload(root, r) for _, ns in a512 for r in ns}
    if all(x is not None for x in r512.values()):       # owner 13.11: the rows of d = 512 (M-lr-sqrt-512 n = 3, M-std-512 -- four runs), where in results/
        arms, rs = a512 + [('A-std-512', SEEDS3('p4_4c_A_512'))] + arms, rs | r512 | {r: jload(root, r) for r in SEEDS3('p4_4c_A_512')}   # owner 19.11: ascending
    rbig = {r: jload(root, r) for _, ns in big for r in ns}
    if all(x is not None for x in rbig.values()):       # owner 19.11 / 22.11: 340M and 760M (n = 3; M-std-2304 one seed; int8 rows at 760M)
        arms, rs = arms + big, rs | rbig
        title = ('# Таб. R7 — шаг строки в её собственном времени: lr(t) = max(1e-2, a/√t), a = 0.08, t — счётчик обновлений строки; стенд текста d = 512, 960, 1536 '
                 'и 2304 (n = 3, среднее ± sd; M-std-512 — четыре прогона; M-std-2304 — один сид; при d = 2304 строки int8)')
    else:
        title = '# Таб. R7 — шаг строки в её собственном времени: lr(t) = max(1e-2, a/√t), a = 0.08, t — счётчик обновлений строки; стенд текста d = 960, n = 3 (среднее ± sd)'
    L = [title, '',
         '| рука | κ, E = 10 | 30 | 100 | 300 | recall, E = 10 | подмена k = 0, E = 10 | val | ток/с |', '|---|---|---|---|---|---|---|---|---|']
    for nm, ns in arms:
        sw = [x for x in (swap0(root, r) for r in ns) if x is not None]
        swc = '—' if not sw else ms([x['row'] for x in sw], 100, 1) + (' (сид 1)' if len(sw) == 1 else '')
        L.append(f'| {nm} | ' + ' | '.join(ms([rs[r]['by_class'][e]['kappa'] for r in ns]) for e in ES) + f" | {ms([rs[r]['by_class']['10']['recall']['mean'] for r in ns], 100, 1)}"
                 + f" | {swc} | {ms([rs[r]['val_loss'] for r in ns], 1, 4)} | {ms([tps(root, r) for r in ns], 1, 0)} |")
    L += ['', '**Стенд пола (bioS, ствол 5M), один сид:**', '', '| рука | κ, E = 1 | 2 | 3 | 5 | 10 | 30 | 100 | 300 |', '|---|---|---|---|---|---|---|---|---|']
    for nm, r in floor:
        L.append(f'| {nm} | ' + ' | '.join(f(rs[r]['by_class'][e]['kappa']) for e in ELOW) + ' |')
    L += ['', 'Подмена — строка, k = 0, 500 человек на сид (`swap_by_k.json`); у M-std-960 — только сид 1. Ток/с — медиана по логу; у M-lr-sqrt-1536, '
          'M-lr-sqrt-2304 и A-std-2304 (сиды 2–3) — под сторонней нагрузкой на CPU (в сравнения скорости не идут).'
          + (' M-std-512 — сиды 1–3 и повтор сида 1 на коде 07.11 (`p4_4c_M_512_rerun`).' if len(arms) > 3 else ''), '',
          '**Трассировка:**', '', '| рука | метрика | файл | ключ |', '|---|---|---|---|']
    for _, ns in arms:
        for r in ns:
            L.append(f'| {r} | κ(E), recall, val | `{T()}/{r}/result.json` | `by_class[E].kappa`, `by_class[10].recall.mean`, `val_loss` |')
            if jload(root, r, 'swap_by_k.json') is not None:
                L.append(f"| {r} | подмена | `{T()}/{r}/swap_by_k.json` | `by_class[10].by_k[0].row` |")
            L.append(f"| {r} | ток/с | `{T()}/{r}/{TPS['file']}` | {TPS['key']} |")
    for _, r in floor:
        L.append(f'| {r} | κ(E) | `{T()}/{r}/result.json` | `by_class[E].kappa` |')
    return '\n'.join(L) + '\n'


def b4(root):
    """ Appendix B, «The row step: controls» (owner 11.11): one seed each -- M-lr-df, M-lr-bio, M-mask-oracle at d = 960 next to M-std-960 (n = 3); the
    floor stand: M₀ lowE, M₀-dump-lowE, √t a = 0.03 … 0.20, AdaGrad η = 0.08; a line of the config for every arm """
    base = SEEDS3('p4_M_std')
    r960 = list(ROWSTEP_960) + ([ADAGRAD_960] if jload(root, ADAGRAD_960[1]) is not None else [])   # owner 13.11: M-adagrad-960 s1, where in results/
    runs = base + [r for _, r, _ in r960 + ROWSTEP_FLOOR]
    rs = {r: jload(root, r) for r in runs}
    if any(x is None for x in rs.values()):
        return ''
    L = ['# Таб. B4 — шаг строки: контроли; стенд текста d = 960, один сид (база M-std-960 — n = 3)' + ('; M-adagrad-960 — сид 1' if len(r960) > len(ROWSTEP_960) else ''), '',
         '| рука | изменение рецепта | κ, E = 10 | 30 | 100 | 300 | recall, E = 10 | подмена k = 0, E = 10 | val |', '|---|---|---|---|---|---|---|---|---|',
         '| M-std-960, n = 3 | база | ' + ' | '.join(ms([rs[r]['by_class'][e]['kappa'] for r in base]) for e in ES)
         + f" | {ms([rs[r]['by_class']['10']['recall']['mean'] for r in base], 100, 1)} | {f(swap0(root, base[0])['row'], 100, 1)} (сид 1) | {ms([rs[r]['val_loss'] for r in base], 1, 4)} |"]
    for nm, r, what in r960:
        L.append(f'| {nm} | {what} | ' + ' | '.join(f(rs[r]['by_class'][e]['kappa']) for e in ES) + f" | {f(rs[r]['by_class']['10']['recall']['mean'], 100, 1)}"
                 + f" | {f(swap0(root, r)['row'], 100, 1)} | {f(rs[r]['val_loss'], 1, 4)} |")
    L += ['', '**Стенд пола (bioS, ствол 5M), один сид:**', '', '| рука | изменение рецепта | κ, E = 1 | 2 | 3 | 5 | 10 | 30 | 100 | 300 |', '|---|---|---|---|---|---|---|---|---|---|']
    for nm, r, what in ROWSTEP_FLOOR:
        L.append(f'| {nm} | {what} | ' + ' | '.join(f(rs[r]['by_class'][e]['kappa']) for e in ELOW) + ' |')
    L += ['', 'Каждая рука — один сид (база M-std-960 — n = 3); описание — строка конфига. Подмена — строка, k = 0, 500 человек (`swap_by_k.json`).', '',
          '**Трассировка:**', '', '| рука | метрика | файл | ключ |', '|---|---|---|---|']
    for r in runs:
        L.append(f'| {r} | κ(E), recall, val | `{T()}/{r}/result.json` | `by_class[E].kappa`, `by_class[10].recall.mean`, `val_loss` |')
        if r in (base[0],) or r in [x for _, x, _ in r960]:
            L.append(f"| {r} | подмена | `{T()}/{r}/swap_by_k.json` | `by_class[10].by_k[0].row` |")
    return '\n'.join(L) + '\n'


def to_tex_panels(name, md, label, lang='en', wrap=None):
    """ the tables of md as panels of ONE LaTeX table (the caption -- of the first; the heading of a later one -- a row over its panel), label exactly
    tab:<label> (owner 11.11: tab:R7, tab:rowstep); wrap -- (column, width) of a column of long text """
    tabs = md_tables(md)
    if lang == 'en':
        tabs = [(en(c), [[en(x) for x in r] for r in rows]) for c, rows in tabs]
    over = TEX_CAPTIONS.get(name) if lang == 'en' else None          # owner 17.11: the paper's caption and the panels' headings (raw TeX)
    heads = over[1] if over else None
    tabs, heads = split_panels(name, tabs, heads)
    n = max(len(rows[0]) for _, rows in tabs)
    pad = lambda r: r + [''] * (n - len(r))
    panels = []
    for i, (cap, rows) in enumerate(tabs):
        body = []
        if heads is not None and i < len(heads) and heads[i] == '':
            pass
        elif heads is not None and i < len(heads) and heads[i] is not None:
            body += [r'\multicolumn{' + str(n) + '}{l}{' + heads[i] + r'} \\ \midrule']
        elif i:
            body += [r'\multicolumn{' + str(n) + '}{l}{' + tex_cell(cap) + r'} \\ \midrule']
        body += [' & '.join(tex_cell(c) for c in pad(rows[0])) + r' \\ \midrule'] + [' & '.join(tex_cell(c) for c in pad(r)) + r' \\' for r in rows[1:]]
        panels.append(body)
    # owner 17.11: a table taller than its page after measure (c) -- continued on the next page under the same number (caption: \ContinuedFloat)
    pages = APPFIT.get(name, {}).get('pages') or [list(range(len(panels)))]
    spec = r'\begin{tabular}{' + ''.join(f'p{{{wrap[1]}}}' if wrap and i == wrap[0] else 'l' for i in range(n)) + '}'
    envs = []
    for j, idx in enumerate(pages):
        body = []
        for k, i in enumerate(idx):
            body += ([r'\midrule'] if k else []) + panels[i]
        lab = label + ('' if j == 0 else 'cont' * j)
        envs.append('\n'.join(
            [r'\begin{table}[!htbp]', r'\centering\small'] + ([r'\ContinuedFloat', r'\caption[]{(continued)}'] if j else
                                                             [r'\caption{' + (over[0] if over else tex_cell(tabs[0][0])) + '}', r'\label{tab:' + label + '}'])
            + [r'\kbfit{' + lab + '}{%', spec, r'\toprule'] + body + [r'\bottomrule', r'\end{tabular}}', r'\end{table}']))
    return appfit(name, f'% generated by analysis/paper_tables.py from results/ -- do not edit ({name})\n' + '\n'.join(envs) + '\n')


# the tables of one LaTeX environment with an exact label (owner 11.11): name -> (the .tex file, the label)
TEX_PANELS = {'R7_rowstep': ('R7_rowstep', 'R7', None), 'B4': ('B4', 'rowstep', (1, '5.5cm')),
              # owner 17.11: one number with panels (a), (b), ... -- the label of the first panel kept (the text refers to it)
              'R5_n3': ('R5', 'R5a', None),           # owner 17.11: Tab. R5 at n = 3 (release item 35) -- paper/tables/R5.tex, tab:R5a
              'R3': ('R3', 'R3a', None), 'R6': ('R6', 'R6a', None), 'R8': ('R8', 'R8a', None), 'C1': ('C1', 'C1a', None)}

# owner 17.11: the full tables of the main text -> the appendix «Full tables» (name -> (file, label, the label of the compact table))
FULL = {'R12': ('full_R12', 'fullR12', 'R12a'), 'R3': ('full_R3', 'fullR3', 'R3a'), 'R6': ('full_R6', 'fullR6', 'R6a'), 'R5_n3': ('full_R5', 'fullR5', 'R5a'),
        'R7_rowstep': ('full_R7_rowstep', 'fullR7', 'R7'), 'R8': ('full_R8', 'fullR8', 'R8a')}

# the captions of the paper's tables (owner 17.11: the owner's draft captions -- not in this repository -- accepted with the owner's edits) -- raw TeX, used for --tex-lang en; the
# markdown tables (docs/paper/tables, the traces) keep their Russian headings. name -> (caption, [heading of panel 1, 2, ...] or None)
PANEL = lambda k: ['(' + 'abcdef'[i] + ')' for i in range(k)]
TEX_CAPTIONS = {
    'R12': (r"Facts in rows, address from tokens. Synthetic biographies of 80K people, 1.2M looped backbone: the dense backbone (A), a dense backbone of "
            r"6.3M (B), the memory layer with an oracle address, one row per person (C), and with the deterministic index, read as a sum of the candidate "
            r"rows (I-sum) or by a learned selection (I-att; I-att-max). Three seeds for A, C and I-sum (mean $\pm$ sd), one for the others.", None),
    'R3': (r"Four arms of one 133M backbone (12 layers, $d = 960$) on the text stand: the dense backbone (A-std), the memory layer (M-std), the hashed key "
           r"without admission (G-std) and both keys in one sum (M+G-std). Three seeds for the dense backbone and the memory layer (mean $\pm$ sd), one for the "
           r"hashed-key arms. (a) $\kappa$ by exposures, validation loss, PopQA, throughput and the swap of an entity's name rows; (b) the difference between "
           r"the memory layer and the dense backbone with the distinguishability threshold.", PANEL(2)),
    'R3, unloading': (r"Unloading: validation loss on the same held-out text for the dense backbone and the memory layer on the stream with biographies "
                      r"(three seeds each) and for the dense backbone on the text alone, at the same number of steps --- the same 750M tokens repeated "
                      r"($\approx$ 1.43 epochs) and 1.07B fresh tokens (one seed each).", None),
    'R6': (r"Backbone width on the text stand (12 layers; $d$ = 512 / 960 / 1536, 38M / 133M / 340M): the dense backbone and the memory layer, three seeds "
           r"each (mean $\pm$ sd; throughput at $d$ = 512 and 1536 from seed 1), and mixtures of 13 experts with the same active parameters at $d = 512$, "
           r"with and without the memory layer and a shared expert (three seeds for the mixture and for the mixture with a shared expert and memory, one for "
           r"the others). (a) $\kappa$ and recall by exposures, validation loss, throughput, active parameters per token; (b) the row swap at $k = 0$; (c) the "
           r"38M backbone with memory against the 340M dense backbone, $\kappa$ by exposures, with the distinguishability threshold.", PANEL(3)),
    'R8': (r"The cost of the table on the host: the 133M memory layer with the table behind the bus, one seed, without and with a cache of hot rows on the "
           r"device (2\,000 steps; medians over steps $\geq$ 100). (a) Throughput and the breakdown of a step; (b) the update on the host per step.", PANEL(2)),
    'A1': (r"Summary of the pre-registration: expectations and outcomes for the stands reported in this paper and for the whole project.", None),
    'B1': (r"Row sharing: the load of the name rows and $\kappa$ by bins of a pair's load (1 lowest \ldots{} 4), for the hashed key (G-std) and the "
           r"deterministic index (M-std), one seed each.", None),
    'B2': (r"The row recipe and the row width $d_v$ on the pre-check stand (synthetic biographies, 5M backbone): the memory layer, one seed per cell.", None),
    'B3': (r"The reading window $W$: the 38M memory layer on the text stand, $W$ = 1 / 4 / 16 / 64 (one seed each) and 128 (three seeds, mean $\pm$ sd).", None),
    'C1': (r"The looped backbone against dense backbones of equal parameters on synthetic biographies of 20K people: (a) recall and $\kappa$, three or four "
           r"seeds per backbone (mean $\pm$ sd, and by seed); (b) the differences with the distinguishability threshold.", PANEL(2)),
    'C2': (r"The looped backbone on the text stand ($d = 1856$): the dense backbone, the memory layer and the hashed key, one seed each.", None),
    'E1': (r"A 760M and a 340M backbone ($d$ = 2304 / 1536) on the same billion tokens. At 760M the dense backbone and the memory layer with the row step of "
           r"\S\ref{sec:rowstep} are means over three seeds ($\pm$ sd); the other rows are one seed each. Rows are int8 at 760M; val, $\alpha \equiv 0$ is the "
           r"validation loss with the gate closed at evaluation. $^\dagger$ Throughput measured under a foreign CPU load.", None),   # owner 22.11
    'gradmask': (r"The gradient mask on the Wikipedia stand: the dense backbone, the memory layer and the memory layer with a mask on the rows' gradient, "
                 r"$\kappa$-real@64 by bucket, one seed each.", None),
    'R5_n3': (r"Real facts on Wikipedia, 133M backbone, three seeds per arm (mean $\pm$ sd): the dense backbone (A-std), the memory layer with an "
              r"oracle alias table (M-std-al) and the memory layer with the row step and oracle full-name rows (M-rec-wiki-oracle). (a) "
              r"$\kappa$-real@64 by bucket of $N_\mathrm{fact}$ (mean over attributes) for entities seen in prose only and for entities whose "
              r"facts also appeared as questions, validation loss, PopQA, throughput; (b) the differences between the arms with the "
              r"distinguishability threshold.", PANEL(2)),
    'R7_rowstep': (r"The row step in the row's own time, $\mathrm{lr}(t) = \max(10^{-2}, 0.08/\sqrt{t})$, $t$: the row's update count. (a) The text "
                   r"stand at 38M, 133M, 340M and 760M: the memory layer with the row step, the memory layer with a constant step and the dense backbone; three "
                   r"seeds each (mean $\pm$ sd; the 38M memory layer with a constant step: three seeds and a same-seed rerun; the 760M constant step: one seed; "
                   r"int8 rows at 760M; tokens per second of the row step at 340M and 760M and of the 760M dense backbone, seeds 2--3, measured under a "
                   r"foreign CPU load). (b) The pre-check stand with "
                   r"low-exposure classes (synthetic biographies, 5M backbone), one seed: the memory layer with a constant step and with the row step.", PANEL(2)),
    'B4': (r"The row step: controls, one seed each. (a) The 133M text stand: the memory layer with a constant step (three seeds, mean $\pm$ sd) and with a "
           r"raised rate for rare rows, a raised rate for entity rows, a gradient mask on attribute values (an oracle), and the rows on AdaGrad; (b) the "
           r"pre-check stand with low-exposure classes (synthetic biographies, 5M backbone): the constant step, rows initialised from the hidden states of a "
           r"dense model, the row step at five values of $a$, and AdaGrad.", PANEL(2)),
}


# owner 17.11: the appendix tables at a scale of at least 0.8 (\\small, 7 pt effective), the measures in order until the floor is met:
# (a) the compact spread (tex_cell), \\tabcolsep 3 pt, long text columns wrapped (p{...}); (b) panels by groups of columns one under another
# on a portrait page, the label columns repeated; (c) a landscape page -- only if a panel is still below 0.8 after (a) and (b).
# name of the .tex -> {'sep': tabcolsep, 'wrap': {column: width}, 'split': {panel: [[columns], ...]}, 'side': True}; the factors --
# «KBFIT» lines of main.log
APPFIT = {
    'B1': {'sep': '3pt', 'wrap': {0: '3.6cm'}},
    # (b), owner 22.11: E1 at n = 3 (± sd) fell to 0.64 -- κ | recall, val, tokens/s, the arm repeated
    'E1': {'sep': '3pt', 'split': {0: [[0, 1, 2, 3, 4], [0, 5, 6, 7, 8, 9, 10, 11]]}},
    # (b): κ | recall | val and the swap -- W and the seeds repeated
    'B3': {'sep': '3pt', 'split': {0: [[0, 1, 2, 3, 4, 5], [0, 1, 6, 7, 8, 9], [0, 1, 10, 11]]}},
    # (b): (a) κ | recall, swap, val; (b) κ at E = 1 ... 5 | 10 ... 300 -- the arm and its recipe in the first group, the arm in the second
    'B4': {'sep': '3pt', 'wrap': {0: '2.4cm', 1: '5cm'}, 'split': {0: [[0, 1, 2, 3, 4, 5], [0, 6, 7, 8]], 1: [[0, 1, 2, 3, 4, 5], [0, 6, 7, 8, 9]]}},
    # (b): (a) the backbone and its cost | recall and κ -- the arm and the backbone repeated
    'C1': {'sep': '3pt', 'split': {0: [[0, 1, 2, 3, 4], [0, 1, 5, 6, 7]]}},
    # (b): parameters, cost, recall, κ | bits and the swaps -- the arm and the address repeated
    'full_R12': {'sep': '3pt', 'wrap': {1: '2.4cm', 3: '2.6cm', 4: '2.6cm'}, 'split': {0: [[0, 1, 2, 3, 4, 5, 6, 7], [0, 1, 8, 9, 10]]}},
    # (b): κ and val | PopQA, tokens/s, swap -- the arm and n repeated
    'full_R3': {'sep': '3pt', 'wrap': {4: '2.6cm'}, 'split': {0: [[0, 1, 2, 3, 4, 5, 6], [0, 1, 7, 8, 9]]}},
    # (b): κ | recall | val, tokens/s, active parameters -- d and the arm repeated
    'full_R6': {'sep': '3pt', 'wrap': {1: '3.2cm'}, 'split': {0: [[0, 1, 2, 3, 4, 5], [0, 1, 6, 7, 8, 9], [0, 1, 10, 11, 12]]}},
    # (b): κ-real@64 test and QA | val, PopQA, tokens/s -- the arm repeated
    'full_R5': {'sep': '3pt', 'split': {0: [[0, 1, 2, 3, 4, 5, 6], [0, 7, 8, 9]]}},
    'full_R7_rowstep': {'sep': '3pt', 'wrap': {0: '2.6cm'}, 'split': {0: [[0, 1, 2, 3, 4, 5], [0, 6, 7, 8]]}},   # (b): κ and recall | swap, val, tokens/s
}


def split_panels(name, tabs, heads):
    """ owner 17.11, measure (b): a panel split by groups of columns (each group lists its columns, the label columns of the rows repeated), the
    parts one under another; APPFIT[name]['split'] = {panel: [[columns], [columns], ...]} """
    sp = APPFIT.get(name, {}).get('split')
    if not sp:
        return tabs, heads
    out, oh = [], []
    for k, (cap, rows) in enumerate(tabs):
        h = heads[k] if heads is not None and k < len(heads) else None
        groups = sp.get(k)
        if not groups:
            out.append((cap, rows)); oh.append(h)
            continue
        for g, cols in enumerate(groups):
            out.append((cap, [[r[j] if j < len(r) else '' for j in cols] for r in rows]))
            oh.append(h if g == 0 else (h + ', continued' if h else ''))      # '' -- a continuation without a heading row
    return out, oh


def appfit(name, tex):
    """ the measures of APPFIT on a generated appendix table (every tabular of the file) """
    o = APPFIT.get(name)
    if not o:
        return tex
    if o.get('sep'):
        tex = tex.replace('\\centering\\small\n', '\\centering\\small\\setlength{\\tabcolsep}{' + o['sep'] + '}\n')
    if o.get('wrap'):
        def spec(m):
            toks = re.findall(r'p\{[^}]*\}|[lcr]', m.group(1))
            for c, w in o['wrap'].items():
                toks[c] = 'p{' + w + '}'
            return '\\begin{tabular}{' + ''.join(toks) + '}'
        tex = re.sub(r'\\begin\{tabular\}\{([^\n]*)\}(?=\n|$)', spec, tex)
    if o.get('side'):                     # (b): the section file sets this table, with its heading, inside \\begin{landscape} (pdflscape)
        tex = tex.replace('% generated by', '% landscape (the section file: \\begin{landscape}); generated by', 1)
    return tex


def to_tex(name, md, label, lang='en'):
    parts = []
    for i, (cap, rows) in enumerate(md_tables(md)):
        if lang == 'en':
            cap, rows = en(cap), [[en(c) for c in r] for r in rows]
        blocks = [rows]
        if i == 0 and APPFIT.get(name, {}).get('split'):              # owner 17.11, measure (b): the column groups one under another
            blocks = [r for _, r in split_panels(name, [(cap, rows)], None)[0]]
        n = max(len(b[0]) for b in blocks)
        pad = lambda r: r + [''] * (n - len(r))
        body = []
        for j, b in enumerate(blocks):
            body += ([r'\midrule'] if j else []) + [' & '.join(tex_cell(c) for c in pad(b[0])) + r' \\ \midrule'] + [' & '.join(tex_cell(c) for c in pad(r)) + r' \\' for r in b[1:]]
        over = TEX_CAPTIONS.get(name) if lang == 'en' and i == 0 else None    # owner 17.11: the paper's caption (raw TeX)
        parts.append('\n'.join([r'\begin{table}[!htbp]', r'\centering\small', r'\caption{' + (over[0] if over else tex_cell(cap)) + '}', r'\label{tab:' + f'{label}{chr(97 + i)}' + '}',
                                r'\kbfit{' + f'{label}{chr(97 + i)}' + '}{%', r'\begin{tabular}{' + 'l' * n + '}', r'\toprule'] + body
                               + [r'\bottomrule', r'\end{tabular}}', r'\end{table}']))
    return appfit(name, f'% generated by analysis/paper_tables.py from results/ -- do not edit ({name})\n' + '\n\n'.join(parts) + '\n')


# not in the paper since the narrow structure (owner 28.10): kept, written to paper/unused/tables next to the tex directory
TEX_UNUSED = {'R1', 'R2', 'R4', 'R7', 'C1_4a'}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', required=True)
    ap.add_argument('--out-dir', default='', help='docs/paper/tables: the markdown tables with their traces')
    ap.add_argument('--layout', choices=('out', 'results'), default='out')
    ap.add_argument('--tex-lang', choices=('en', 'ru'), default='en', help='the language of the LaTeX table headers (the markdown stays ru)')
    ap.add_argument('--tex-dir', default='', help='also paper/tables/*.tex: the result tables (not the traces) in LaTeX')
    a = ap.parse_args(argv)
    if a.layout == 'results':
        LAYOUT.update(dir='', trace='results')
        TPS.update(file='log_summary.json', key='`tokens_per_s_median` (медиана `tokens_per_s` в log.csv архива)')
    if a.out_dir:
        os.makedirs(a.out_dir, exist_ok=True)
    for nm, fn in (('R1', r1), ('R2', r2), ('R3', r3), ('R4', r4), ('R5', r5), ('R6', r6), ('R7', r7), ('C1', c1), ('C1_4a', c1_4a), ('R12', r12), ('R8', r8), ('B1', b1), ('B2', b2), ('B3', b3), ('C2', c2), ('E1', e1), ('R7_rowstep', r7_rowstep), ('B4', b4), ('R5_n3', r5_n3)):
        md = fn(a.root)
        if not md:                                # B1: only where its result files exist
            continue
        if a.out_dir:
            open(os.path.join(a.out_dir, f'{nm}.md'), 'w').write(md)
        if a.tex_dir and nm in FULL:                # owner 17.11: the full table -> the appendix «Full tables»; the main text gets paper_layout's
            os.makedirs(a.tex_dir, exist_ok=True)
            fn_, lab_, ref_ = FULL[nm]
            cap = (TEX_CAPTIONS[nm][0] + f' Full version of Table~\\ref{{tab:{ref_}}}.', TEX_CAPTIONS[nm][1])
            saved = TEX_CAPTIONS.get(fn_)
            TEX_CAPTIONS[fn_] = cap
            src = md[:md.index('## Разгрузка')] if nm == 'R3' else md
            open(os.path.join(a.tex_dir, f'{fn_}.tex'), 'w').write(to_tex_panels(fn_, src, lab_, a.tex_lang, TEX_PANELS.get(nm, (0, 0, None))[2]))
            if saved is None:
                TEX_CAPTIONS.pop(fn_)
            print(f'{nm} — готово (tex: {fn_})', flush=True)
            continue
        if a.tex_dir:
            os.makedirs(a.tex_dir, exist_ok=True)
            if nm == 'R5':                        # owner 17.11: the one-seed table of the Wikipedia stand -- Appendix B (tab:gradmask); its R5.tex
                open(os.path.join(a.tex_dir, 'gradmask.tex'), 'w').write(to_tex_panels('gradmask', md, 'gradmask', a.tex_lang))
                if r5_n3(a.root):                 # ... only where there is no Tab. R5 at n = 3 (then R5.tex is that table)
                    print(f'{nm} — готово (tex: gradmask)', flush=True)
                    continue
            if nm == 'R3':                        # the unloading block of R3 is a table of its own in the paper
                i = md.index('## Разгрузка')
                open(os.path.join(a.tex_dir, 'R3.tex'), 'w').write(to_tex_panels('R3', md[:i], 'R3a', a.tex_lang))
                open(os.path.join(a.tex_dir, 'R3_unloading.tex'), 'w').write(to_tex('R3, unloading', md[i:], 'R3u', a.tex_lang))
            elif nm in TEX_PANELS:
                fn_, lab_, wrap_ = TEX_PANELS[nm]
                open(os.path.join(a.tex_dir, f'{fn_}.tex'), 'w').write(to_tex_panels(nm, md, lab_, a.tex_lang, wrap_))
            else:
                d = os.path.join(a.tex_dir, '..', 'unused', 'tables') if nm in TEX_UNUSED else a.tex_dir
                os.makedirs(d, exist_ok=True)
                open(os.path.join(d, f'{nm}.tex'), 'w').write(to_tex(nm, md, nm, a.tex_lang))
        print(f'{nm} — готово', flush=True)
    if a.tex_dir and a.tex_lang == 'en':          # owner 17.11: the compact tables of the main text
        from analysis import paper_layout
        paper_layout.write_main(a.root, a.tex_dir, LAYOUT, TPS)
    if (a.tex_dir and a.tex_lang == 'en') or a.out_dir:   # owner 17.11: Appendix B «Backbone and training configuration» (tab:cfgA, tab:cfgB)
        from analysis import paper_config
        paper_config.write(a.root, a.tex_dir if a.tex_lang == 'en' else '', a.out_dir, LAYOUT)
    return 0


if __name__ == '__main__':
    sys.exit(main())
