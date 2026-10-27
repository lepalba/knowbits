"""
Appendix A of the paper (owner 28.10): the summary of Tab. A1 (docs/paper/tables/A1.md) recounted from its rows -- for the whole project and
for the stands of the paper (phase 3.5, step 4, 4a, 4b, 4c with its controls, the release checks; the step-6 controls inside the 4c group are
out, like step 6 itself). The rules are A1's own: the error rate is "да" / ("да" + "нет") over the predictions recorded before the numbers;
"снято" is withdrawn before the numbers; "—" is without an outcome (not checked, or within the threshold); rows recorded after the numbers are
counted apart. Writes docs/paper/tables/A1_paper.md (the paper's rows and both summaries).

    python analysis/a1_summary.py [--a1 docs/paper/tables/A1.md] [--out docs/paper/tables/A1_paper.md]
"""

from __future__ import annotations

import argparse
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PAPER_GROUPS = ('Фаза 3.5', 'Шаг 4', 'Фаза 4a', 'Фаза 4b', 'Фаза 4c', 'Релиз')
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
    err = c[8].split(' ')[0]
    return 'после' if c[4] == 'после' else {'да': 'да', 'нет': 'нет', 'снято': 'снято'}.get(err, '—')


def summary(rs):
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


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--a1', default=os.path.join(ROOT, 'docs', 'paper', 'tables', 'A1_ru.md'))      # the release: the counts on the original rows
    ap.add_argument('--out', default='')
    ap.add_argument('--tex-dir', default='', help='also paper/tables/A1_summary.tex: the two summaries in English (paper_tables.to_tex)')
    a = ap.parse_args(argv)
    rs = rows(a.a1)
    paper = [(g, c) for g, c in rs if in_paper(g, c)]
    sa, sp = summary(rs), summary(paper)
    L = ['# Таб. A1 (статья) — предрегистрация по стендам статьи: ожидание — факт — ошибка владельца', '',
         'Подмножество Таб. A1 (`docs/paper/tables/A1.md`, правила — там же): фаза 3.5, шаг 4, фазы 4a, 4b, 4c с контролями и проверки релиза; контроли '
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
    if a.out:
        open(a.out, 'w').write('\n'.join(L) + '\n')
    if a.tex_dir:
        sys.path.insert(0, ROOT)
        from analysis.paper_tables import to_tex
        i, j = L.index('## Сводка: стенды статьи и весь проект'), L.index('## Предсказания по стендам статьи')
        md = '\n'.join(['# Таб. A1 — сводка предрегистрации: стенды статьи и весь проект', ''] + L[i + 2:j]) + '\n'
        open(os.path.join(a.tex_dir, 'A1_summary.tex'), 'w').write(to_tex('A1', md, 'A1', 'en'))
    print('весь проект:', sa)
    print('стенды статьи:', sp)
    return 0


if __name__ == '__main__':
    sys.exit(main())
