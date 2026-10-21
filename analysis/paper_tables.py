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
    arms = {'A-std': ['p4_A_std', 'p4_A_std_s2', 'p4_A_std_s3'], 'M-std': ['p4_M_std', 'p4_M_std_s2', 'p4_M_std_s3']}
    R = {a: [jload(root, r) for r in rs] for a, rs in arms.items()}
    L = ['# Таб. R3 — фаза 4a: A-std и M-std (12 × 960), n = 3 (s1–s3), среднее ± sd', '',
         '| рука | κ, E = 10 | 30 | 100 | 300 | val | PopQA (после починки) | ток/с (медиана) |', '|---|---|---|---|---|---|---|---|']
    for a, rs in R.items():
        pq = [(jload(root, r, 'popqa_fixed.json') or {}).get('accuracy') for r in arms[a]]
        L.append(f"| {a} | " + ' | '.join(ms([x['by_class'][e]['kappa'] for x in rs]) for e in ES)
                 + f" | {ms([x['val_loss'] for x in rs], 1, 4)} | {ms(pq) if any(p is not None for p in pq) else '—'} | "
                 f"{ms([tps(root, r) for r in arms[a]], 1, 0)} |")
    L += ['', '| разность M − A | κ, E = 10 | 30 | 100 | 300 | val |', '|---|---|---|---|---|---|']
    cells = []
    for e in ES:
        t = pooled_threshold([x['by_class'][e]['kappa'] * 100 for x in R['M-std']], [x['by_class'][e]['kappa'] * 100 for x in R['A-std']])
        thr = max(t['threshold'], 1.0)
        cells.append(f"{t['diff']:+.2f} (порог {thr:.2f})")
    t = pooled_threshold([x['val_loss'] for x in R['M-std']], [x['val_loss'] for x in R['A-std']])
    L.append('| M − A (порог ревизии) | ' + ' | '.join(cells) + f" | {t['diff']:+.4f} (порог {t['threshold']:.4f}) |")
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
            L.append(f'| {a} | κ(E), val | `{T()}/{r}/result.json` | `by_class[E].kappa`, `val_loss` |')
            L.append(f'| {a} | PopQA | `{T()}/{r}/popqa_fixed.json` | `accuracy` |')
            L.append(f"| {a} | ток/с | `{T()}/{r}/{TPS['file']}` | {TPS['key']} |")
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


def r6(root):
    rows = [('512', 'A-std', ['p4_4c_A_512']), ('512', 'M-std', ['p4_4c_M_512']),
            ('960', 'A-std', ['p4_A_std', 'p4_A_std_s2', 'p4_A_std_s3']), ('960', 'M-std', ['p4_M_std', 'p4_M_std_s2', 'p4_M_std_s3']),
            ('1536', 'A-std', ['p4_4c_A_1536']), ('1536', 'M-std', ['p4_4c_M_1536'])]
    L = ['# Таб. R6 — фаза 4c: ширина ствола (12 слоёв), A-std и M-std на потоке 4a', '',
         '| d | рука | κ, E = 10 | 30 | 100 | 300 | recall, E = 10 | 30 | 100 | 300 | val | ток/с |', '|---|---|---|---|---|---|---|---|---|---|---|---|']
    for d, nm, runs in rows:
        rs = [jload(root, r) for r in runs]
        L.append(f'| {d} | {nm} | ' + ' | '.join(ms([x['by_class'][e]['kappa'] for x in rs]) for e in ES) + ' | '
                 + ' | '.join(ms([x['by_class'][e]['recall']['mean'] for x in rs], 100, 1) for e in ES)
                 + f" | {ms([x['val_loss'] for x in rs], 1, 4)} | {ms([tps(root, r) for r in runs], 1, 0)} |")
    L += ['', 'd = 960 — фаза 4a, n = 3 (среднее ± sd); d = 512 и 1536 — один сид.', '']
    sw = []
    for d in ('512', '1536'):
        z = jload(root, f'p4_4c_M_{d}', 'swap_by_k.json')
        if z:
            for e in ('10', '300'):
                ks = {int(k): v for k, v in z['by_class'].get(e, {}).get('by_k', {}).items()}
                if ks:
                    sw.append(f"| {d} | {e} | {f(ks.get(0, {}).get('row'), 100, 1)} | {f(ks.get(5, {}).get('row'), 100, 1)} |")
    if sw:
        L += ['| d | E | подмена по строке, k = 0 | k = 5 |', '|---|---|---|---|'] + sw + ['']
    L += ['**C10 — M-std-512 (≈ 38M + строки) против A-std-1536 (≈ 340M), κ по E:**', '', '| E | M-std-512 | A-std-1536 | разность |', '|---|---|---|---|']
    m, a = jload(root, 'p4_4c_M_512'), jload(root, 'p4_4c_A_1536')
    for e in ES:
        x, y = m['by_class'][e]['kappa'], a['by_class'][e]['kappa']
        L.append(f'| {e} | {x * 100:.2f} | {y * 100:.2f} | {(x - y) * 100:+.2f} |')
    L += ['', '**Трассировка:**', '', '| рука | метрика | файл | ключ |', '|---|---|---|---|']
    for d, nm, runs in rows:
        for r in runs:
            L.append(f'| {nm}-{d} | κ(E), recall(E), val | `{T()}/{r}/result.json` | `by_class[E].kappa`, `by_class[E].recall.mean`, `val_loss` |')
            L.append(f"| {nm}-{d} | ток/с | `{T()}/{r}/{TPS['file']}` | {TPS['key']} |")
    L.append(f'| M-std-512, M-std-1536 | подмена по k | `{T()}/p4_4c_M_{{512,1536}}/swap_by_k.json` | `by_class[E].by_k[k].row` |')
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


# --- LaTeX: every result table of the markdown (not the traces), the same cells ----------------------------------------------------------
TEX_SUB = [('\\', r'\textbackslash{}'), ('&', r'\&'), ('%', r'\%'), ('#', r'\#'), ('_', r'\_'), ('{', r'\{'), ('}', r'\}'), ('~', r'\~{}'),
           ('^', r'\^{}'), ('±', r'$\pm$'), ('−', r'$-$'), ('≈', r'$\approx$'), ('≥', r'$\geq$'), ('≤', r'$\leq$'), ('×', r'$\times$'),
           ('→', r'$\to$'), ('κ', r'$\kappa$'), ('α', r'$\alpha$'), ('√', r'$\surd$'), ('·', r'$\cdot$'), ('′', r"$'$"), ('‖', r'$\|$'),
           ('Δ', r'$\Delta$'), ('₁', r'$_1$'), ('₂', r'$_2$'), ('*', r'$^*$'), ('—', '---'), ('–', '--')]


# English for the paper's LaTeX tables (--tex-lang en): phrases first (longest first), then single words; a Cyrillic letter left over stops
# the generation, so a new Russian header cannot slip into the paper untranslated. docs/paper/tables/*.md stay in Russian.
EN_PHRASES = {
    'Таб. ': '', 'фаза 3.5 при': 'phase 3.5 at', 'руки': 'arms', 'шаг 4: индекс без оракула': 'step 4: the index without an oracle',
    'против оракула': 'against the oracle', 'против': 'vs', 'фаза 4a:': 'phase 4a:', 'фаза 4b:': 'phase 4b:', 'фаза 4c:': 'phase 4c:',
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
    'разность M − A': 'difference M − A', 'M − A (порог ревизии)': 'M − A (revision threshold)', 'порог': 'threshold',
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
    'подмена по строке, k = 0': 'row swap, k = 0', 'M-std-512 (≈ 38M + строки) против A-std-1536 (≈ 340M), κ по E': 'M-std-512 (≈ 38M + rows) vs A-std-1536 (≈ 340M), κ by E',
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
    return c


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


def to_tex(name, md, label, lang='en'):
    parts = []
    for i, (cap, rows) in enumerate(md_tables(md)):
        if lang == 'en':
            cap, rows = en(cap), [[en(c) for c in r] for r in rows]
        n = len(rows[0])
        body = [' & '.join(tex_cell(c) for c in rows[0]) + r' \\ \midrule'] + [' & '.join(tex_cell(c) for c in r) + r' \\' for r in rows[1:]]
        parts.append('\n'.join([r'\begin{table}[tbp]', r'\centering\small', r'\caption{' + tex_cell(cap) + '}', r'\label{tab:' + f'{label}{chr(97 + i)}' + '}',
                                r'\begin{adjustbox}{max width=\linewidth}', r'\begin{tabular}{' + 'l' * n + '}', r'\toprule'] + body
                               + [r'\bottomrule', r'\end{tabular}', r'\end{adjustbox}', r'\end{table}']))
    return f'% generated by analysis/paper_tables.py from results/ -- do not edit ({name})\n' + '\n\n'.join(parts) + '\n'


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
    for nm, fn in (('R1', r1), ('R2', r2), ('R3', r3), ('R4', r4), ('R5', r5), ('R6', r6), ('R7', r7)):
        md = fn(a.root)
        if a.out_dir:
            open(os.path.join(a.out_dir, f'{nm}.md'), 'w').write(md)
        if a.tex_dir:
            os.makedirs(a.tex_dir, exist_ok=True)
            if nm == 'R3':                        # the unloading block of R3 is a table of its own in the paper
                i = md.index('## Разгрузка')
                open(os.path.join(a.tex_dir, 'R3.tex'), 'w').write(to_tex('R3', md[:i], 'R3', a.tex_lang))
                open(os.path.join(a.tex_dir, 'R3_unloading.tex'), 'w').write(to_tex('R3, unloading', md[i:], 'R3u', a.tex_lang))
            else:
                open(os.path.join(a.tex_dir, f'{nm}.tex'), 'w').write(to_tex(nm, md, nm, a.tex_lang))
        print(f'{nm} — готово', flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
