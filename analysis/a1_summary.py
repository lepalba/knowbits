"""
Appendix A of the paper (owner 28.10): the summary of Tab. A1 (docs/paper/tables/A1.md) recounted from its rows -- for the whole project and
for the stands of the paper (phase 3.5, step 4, 4a, 4b, 4c with its controls, the release checks; since 18.11 also phase 5 -- owner; the step-6 controls inside the 4c group are
out, like step 6 itself). The rules are A1's own: the error rate is "да" / ("да" + "нет") over the predictions recorded before the numbers;
"снято" is withdrawn before the numbers; "—" is without an outcome (not checked, or within the threshold); rows recorded after the numbers are
counted apart. Writes docs/paper/tables/A1_paper.md (the paper's rows and both summaries).

    python analysis/a1_summary.py [--a1 docs/paper/tables/A1.md] [--out docs/paper/tables/A1_paper.md]
"""

from __future__ import annotations

import argparse
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PAPER_GROUPS = ('Фаза 3.5', 'Шаг 4', 'Фаза 4a', 'Фаза 4b', 'Фаза 4c', 'Релиз', 'MOE-38',     # MOE-38 -- owner 29.10 (R6, §5.3)
                # owner 18.11: phase 5 whole (A1 rows 585-747: 5a, 5a-0 and its controls, 5b, series B), the rows without an outcome included
                'Фаза 5', 'Контроль базы M-std-512', 'Гипотеза «лишние обновления»', 'Разрешение int8 по ширине', 'Разбор val по позициям',
                'Гейт выключен на оценке', 'Серия B')
TYPES = ('направление неверно', 'величина / порог', 'не различимо', 'постановка и условия')


def rows(path):
    """ the prediction block of A1: [(group, cells)] """
    out, group, on = [], None, False
    for l in open(path):
        if l.startswith('## '):
            on = l.startswith('## Предсказания')
            continue
        if not on or not l.startswith('|') or l.startswith('|---') or l.startswith('| # '):
            continue
        c = [x.strip() for x in l.strip()[1:-1].split(' | ')]
        if c[0] == '' and c[1].startswith('**'):
            group = c[1].strip('*')
            continue
        assert len(c) == 11, (len(c), l[:120])
        out.append((group, c))
    return out


def in_paper(group, c):
    return group.startswith(PAPER_GROUPS) and not c[1].startswith('шаг 6')


def kind(c):
    if c[7].startswith('ожидает'):                # owner 07.11 (phase 5a): pre-registered, not yet run -- outside every count
        return 'ожидает'
    err = c[8].split(' ')[0]
    return 'после' if c[4] == 'после' else {'да': 'да', 'нет': 'нет', 'снято': 'снято'}.get(err, '—')


def summary(rs):
    rs = [(g, c) for g, c in rs if kind(c) != 'ожидает']
    k = [kind(c) for _, c in rs]
    yes = [c for (_, c), x in zip(rs, k) if x == 'да']
    t = {ty: sum(1 for c in yes if c[9].startswith(ty)) for ty in TYPES}
    return {'predictions': len(rs), 'scored': k.count('да') + k.count('нет'), 'yes': k.count('да'), 'no': k.count('нет'),
            'withdrawn': k.count('снято'), 'none': k.count('—'), 'after': k.count('после'), 'types': t}


def table(s):
    rate = s['yes'] / s['scored'] if s['scored'] else 0
    return [f"| оценённых предсказаний (ошибка «да» / «нет») | {s['scored']} |",
            f"| не сбылись (ошибка владельца «да») | {s['yes']} ({rate * 100:.0f} %) |"] + \
           [f"| — {nm} | {s['types'][ty]} |" for ty, nm in zip(TYPES, ('направление неверно', 'величина или порог при верном направлении',
                                                                     'сравнение не различимо', 'постановка и условия'))] + \
           [f"| снято (отозвано до чисел) | {s['withdrawn']} |", f"| без исхода («не проверено», «в пределах порога») | {s['none']} |",
            f"| записаны после чисел (не предсказания) | {s['after']} |"]


TYPES_EN = ('direction wrong', 'magnitude or threshold wrong, direction right', 'not distinguishable at n = 3', 'setup and launch conditions')


def paper_en(a1_en, ids, sp, sa):
    """ the paper's rows of the English A1 (by #, with their group rows) and the two summaries (counted on the Russian rows) """
    by_id, group_of, cur, on = {}, {}, None, False
    for l in open(a1_en).read().split('\n'):
        if l.startswith('## '):
            on = l.startswith('## Predictions'); continue
        if on and l.startswith('| | **'):
            cur = l; continue
        if on and l.startswith('| ') and not l.startswith('| # ') and not l.startswith('|---'):
            i = l.split(' | ')[0].strip('| ').strip(); by_id[i] = l; group_of[i] = cur

    def tab(s):
        r = s['yes'] / s['scored'] if s['scored'] else 0
        return [s['scored'], f"{s['yes']} ({r * 100:.0f} %)"] + [s['types'][t] for t in TYPES] + [s['withdrawn'], s['none'], s['after']]
    names = ['scored predictions', 'failed (owner\'s error "yes")'] + [f'— {t}' for t in TYPES_EN] + \
            ['withdrawn before the numbers', 'without an outcome (not checked; within the threshold)', 'recorded after the numbers (not predictions)']
    L = ['# Table A1 (paper) — pre-registration over the stands of the paper: expectation — fact — owner\'s error', '',
         'A subset of Table A1 (`A1.md`; its rules apply): phase 3.5, step 4, phases 4a, 4b, 4c with their controls, the release checks and MOE-38, since 18.11 also phase 5 (5a, 5b, series B); the step-6 '
         'controls inside the 4c group (RU-25 s2 / s3) are out, as step 6 is. Recounted by `analysis/a1_summary.py` from the rows of A1.', '',
         '## Summary: the stands of the paper and the whole project', '', '| | stands of the paper | whole project |', '|---|---|---|']
    L += [f'| {n} | {x} | {y} |' for n, x, y in zip(names, tab(sp), tab(sa))]
    L += ['', f"Predictions in the block: stands of the paper {sp['predictions']}, whole project {sa['predictions']}. Error rate = yes / (yes + no).", '',
          '## Predictions over the stands of the paper', '',
          '| # | phase/step | expectation (verbatim, condensed) | source: spec · journal lines · commit | recorded | fact (number) | record of the fact | '
          'outcome | owner\'s error | error type | note |', '|---|---|---|---|---|---|---|---|---|---|---|']
    g = None
    for i in ids:
        if group_of[i] != g:
            L.append(group_of[i]); g = group_of[i]
        L.append(by_id[i])
    return '\n'.join(L) + '\n'


def numbers_tex(sa, sp):
    """ owner 18.11: the numbers of the summary that stand in the text (§4.3, Appendix A) -- macros, input in main.tex """
    rate = sa['yes'] / sa['scored'] if sa['scored'] else 0
    m = [('aonescored', sa['scored'], 'scored predictions, whole project'), ('aonefailed', sa['yes'], 'failed (owner\'s error "yes")'),
         ('aonefailedpct', f'{rate * 100:.0f}', 'failed, % of scored'), ('aonedirection', sa['types'][TYPES[0]], 'failed: direction wrong'),
         ('aonemagnitude', sa['types'][TYPES[1]], 'failed: magnitude or threshold, direction right'),
         ('aoneindist', sa['types'][TYPES[2]], 'failed: not distinguishable at n = 3'), ('aonesetup', sa['types'][TYPES[3]], 'failed: setup and launch conditions'),
         ('aonewithdrawn', sa['withdrawn'], 'withdrawn before the numbers'), ('aoneafter', sa['after'], 'recorded after the numbers'),
         ('aonepaperscored', sp['scored'], 'scored predictions, stands of the paper')]
    assert sum(sa['types'][t] for t in TYPES) == sa['yes'], 'the types of the failed do not sum to the failed'
    return ('% generated by analysis/a1_summary.py from docs/paper/tables/A1.md -- do not edit (owner 18.11: the summary numbers of the text)\n'
            + ''.join(f'\\newcommand{{\\{k}}}{{{v}}}   % {c}\n' for k, v, c in m))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--a1', default=os.path.join(ROOT, 'docs', 'paper', 'tables', 'A1.md'))
    ap.add_argument('--out', default=os.path.join(ROOT, 'docs', 'paper', 'tables', 'A1_paper.md'))
    ap.add_argument('--a1-en', default='', help='the English A1 (row by row, the same numbers): also writes --out-en, the paper\'s rows in English')
    ap.add_argument('--out-en', default='')
    ap.add_argument('--tex-dir', default='', help='also paper/tables/A1_summary.tex: the two summaries in English (paper_tables.to_tex)')
    a = ap.parse_args(argv)
    rs = rows(a.a1)
    paper = [(g, c) for g, c in rs if in_paper(g, c)]
    sa, sp = summary(rs), summary(paper)
    L = ['# Таб. A1 (статья) — предрегистрация по стендам статьи: ожидание — факт — ошибка владельца', '',
         'Подмножество Таб. A1 (`docs/paper/tables/A1.md`, правила — там же): фаза 3.5, шаг 4, фазы 4a, 4b, 4c с контролями, проверки релиза и MOE-38, с 18.11 — и фаза 5 (5a, 5b, серия B); контроли '
         'шага 6 внутри группы 4c (RU-25 s2 / s3) не входят, как и шаг 6. Пересчитано `analysis/a1_summary.py` из строк A1.', '',
         '## Сводка: стенды статьи и весь проект', '', '| | стенды статьи | весь проект |', '|---|---|---|']
    for x, y in zip(table(sp), table(sa)):
        L.append(x.rsplit(' |', 2)[0] + ' | ' + x.rsplit(' | ', 1)[1].rstrip(' |') + ' | ' + y.rsplit(' | ', 1)[1])
    L += ['', f"Предсказаний в блоке: стенды статьи {sp['predictions']}, весь проект {sa['predictions']}. Доля ошибок = «да» / («да» + «нет»).", '',
          '## Предсказания по стендам статьи', '',
          '| # | фаза/шаг | ожидание (дословно, сжато) | источник: спека · строки журнала · коммит | записано | факт (число) | запись факта | исход | '
          'ошибка владельца | тип ошибки | примечание |', '|---|---|---|---|---|---|---|---|---|---|---|']
    group = None
    for g, c in paper:
        if g != group:
            L.append(f'| | **{g}** | | | | | | | | | |'); group = g
        L.append('| ' + ' | '.join(c) + ' |')
    open(a.out, 'w').write('\n'.join(L) + '\n')
    if a.a1_en:
        open(a.out_en, 'w').write(paper_en(a.a1_en, [c[0] for _, c in paper], sp, sa))
    if a.tex_dir:
        sys.path.insert(0, ROOT)
        from analysis.paper_tables import to_tex
        i, j = L.index('## Сводка: стенды статьи и весь проект'), L.index('## Предсказания по стендам статьи')
        md = '\n'.join(['# Таб. A1 — сводка предрегистрации: стенды статьи и весь проект', ''] + L[i + 2:j]) + '\n'
        tex = re.sub(r'^--- ', r'\\quad ', to_tex('A1', md, 'A1', 'en'), flags=re.M)   # owner 22.11: the sub-items under «failed» indented, no dash
        open(os.path.join(a.tex_dir, 'A1_summary.tex'), 'w').write(tex)
        open(os.path.join(a.tex_dir, 'A1_numbers.tex'), 'w').write(numbers_tex(sa, sp))
    print('весь проект:', sa)
    print('стенды статьи:', sp)
    return 0


if __name__ == '__main__':
    sys.exit(main())
