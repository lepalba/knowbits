"""
Paper tables (owner 20.10): Tab. R3 (phase 4a, n = 3, mean ± sd), Tab. R5 (phase 4b: A-std / M-std-al / M-std-al-wm, κ-real@64 by bucket, val),
Tab. R6 (phase 4c, the width trend). Every number is read from a run's files; each table is followed by its trace (run × metric -> file,
key). Run where the runs are: writes <out-dir>/R3.md, R5.md, R6.md, R7.md.

    python analysis/paper_tables.py --root $KNOWBITS_OUT_ROOT --out-dir docs/paper/tables
    python analysis/paper_tables.py --root results --layout results --out-dir docs/paper/tables     # the release: results/<run>/*.json

`--layout results` (release, owner 21.10): a run is `<root>/<run>/` instead of `<root>/out/<run>/`, the traces name `results/<run>/…`, and the
tokens per second come from `log_summary.json` (analysis/log_summary.py: the median of log.csv, whose sha256 it carries) -- log.csv itself is
not in the repository.
"""

from __future__ import annotations

import argparse
import csv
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


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', required=True)
    ap.add_argument('--out-dir', required=True)
    ap.add_argument('--layout', choices=('out', 'results'), default='out')
    a = ap.parse_args(argv)
    if a.layout == 'results':
        LAYOUT.update(dir='', trace='results')
        TPS.update(file='log_summary.json', key='`tokens_per_s_median` (медиана `tokens_per_s` в log.csv архива)')
    os.makedirs(a.out_dir, exist_ok=True)
    for nm, fn in (('R3', r3), ('R5', r5), ('R6', r6), ('R7', r7)):
        open(os.path.join(a.out_dir, f'{nm}.md'), 'w').write(fn(a.root))
        print(f'{nm} — готово', flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
