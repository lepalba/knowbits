"""
Ворота калибровки Фазы 3: можно ли на этом бюджете что-либо измерять.

    python analysis/p3_gate.py out/p3_calib_A

Коридор записан в `the PHASE3 notes (not in this repository)` до первого прогона и живёт здесь константами, а не
словами (правило 1 из `the PLAN notes (not in this repository)`). Причина ворот — Фаза 2: при 1.0B токенов глубина давала
+0.1 п.п., при 2.0B — +11.9. Разницу сделал бюджет, и сетка, запущенная на склоне перехода,
измерила бы склон.

**Поправка на шанс, 17.09, до второй калибровки.** Все три типа вопросов бинарные
(A или B; Yes или No) с балансом 50/50, поэтому цепочка с неверными фактами даёт верный
ответ с вероятностью ½, и сырая точность равна ½ + ½·κ. Прежний коридор 0.45…0.90 по сырой
точности **лежал нижним краем ниже шанса**: модель, отвечающая монетой, проходила его.
Проверка на калибровке: ½ + ½·0.138 = 56.9 % против измеренных 58.1 % — то есть «58.1 % в
коридоре» было почти целиком монетой. Поэтому композиция везде меряется
скорректированной величиной κ = 2·acc − 1, и в ней же записаны критерии фазы.

Точность фактов на шанс **не** правится: факт — это год или город, а не выбор из двух.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

LO, HI = 0.30, 0.90          # коридор композиции в κ
RECALL_MIN = 0.90            # знание: однофактовый recall по каноническим промптам (18.09)
FACT_MARGIN = 0.05           # детектор подсказки в вопросе; НЕ ворота, только предупреждение
CHANCE = 0.5                 # все типы вопросов бинарные, баланс ответов 50/50
N_SEEDS = 3                  # при n < 3 вердикт не печатается (правило 4 из the PLAN notes (not in this repository))
CHANCE_K = {2: 0.5, 3: 1 / 3}   # шанс при k вариантах ответа; κ = (acc − 1/k)/(1 − 1/k)
THR_K = 2 * (2 / 3) ** 0.5   # порог фазы = 2*SE разницы средних при n=3 на сторону ~ 1.633*sd

# Снято 18.09: FACTS_MIN = 0.80 -- «плотный эталон обязан знать оба факта пары».
#
# Условие писалось, чтобы отсечь стенд, где модель не помнит биографии. На N=20000 это
# отсечено: однофактовый recall 98-99 % по каноническим промптам. Но `facts_accuracy`
# измеряет другое -- извлечение двух фактов подряд в одной последовательности, то есть
# ТРАНСПОРТ, то есть зависимую переменную фазы: ровно то, на чём рука C сравнивается с A.
# Ворота, стоящие на зависимой переменной, закрываются именно тогда, когда есть что мерить.
#
# Амендмент законен, потому что ни одна рука кроме эталона ещё не запускалась: сравнения не
# было, подгонять нечего. Незаконным было бы зачесть «κ ≈ 51 % с поправкой по первому
# токену» как прохождение -- поправка объясняет, почему прежнее число было бессмысленным, а
# прохождение измеряется на исправленном стенде.
#
# Двухфактовое извлечение теперь ИЗМЕРЕНИЕ: печатается с тем же коридором как справка, кода
# возврата не меняет и отчитывается как вторая ось сравнения C против A.


def kappa(acc, chance=CHANCE):
    """ Точность, скорректированная на шанс: доля пар, решённых не монетой.

    acc = chance + (1 - chance)·κ, откуда κ = (acc - chance) / (1 - chance). При chance = ½
    это ровно 2·acc − 1. Отрицательная κ значит «хуже монеты» и не обрезается: обрезание
    спрятало бы поломку стенда.
    """
    return (acc - chance) / (1 - chance)


def se_kappa(acc, n, chance=CHANCE):
    """ SE(κ) = SE(acc)/(1-chance) — поправка на шанс удваивает SE при chance = ½. """
    if not n:
        return float('inf')
    return (acc * (1 - acc) / n) ** 0.5 / (1 - chance)


def recall(run_dir):
    """ Однофактовый recall по каноническим промптам Фазы 0 из последней записи bits.jsonl.

    Добавлено 17.09. В первой калибровке это число **уже было посчитано** и не прочитано, а
    разбор объяснял 13.8 % через «модель знает 42 % фактов» — величину, которая на деле была
    отношением ёмкостей (2.4 / 5.7 Мбит). Измеренный recall оказался 0.6-5.0 %. С тех пор он
    печатается рядом с воротами: число, объясняющее наблюдение, обязано быть измеренным.
    """
    path = os.path.join(run_dir, 'bits.jsonl')
    if not os.path.exists(path):
        return None
    last = None
    for line in open(path):
        line = line.strip()
        if line:
            last = line
    if last is None:
        return None
    rec = json.loads(last)
    acc = rec.get('acc_by_attr') or {}
    if not acc:
        return None
    # bits_by_attr покрывает шесть атрибутов; биты имени лежат отдельно (`bits_name`), и
    # сумма по атрибутам занижает итог. У прогона на N=100K это дало 8.99 вместо 17.16 --
    # число уехало в журнал и на страницу, и на нём был построен вывод «ёмкость заполнена
    # на 37 %» (на деле 71 %). Готовое поле `bits_per_person` считает то же, что печатает
    # обучение, поэтому берётся оно, а сумма — только как запасной путь.
    bits = rec.get('bits_per_person')
    if bits is None and rec.get('n_persons'):
        bits = (sum(rec['bits_by_attr'].values()) + rec.get('bits_name', 0)) / rec['n_persons']
    return {'iter': rec.get('iter'), 'acc_by_attr': acc, 'bits_per_person': bits}


def read(run_dir, key='eval_pairs'):
    path = os.path.join(run_dir, 'compose.json')
    if not os.path.exists(path):
        return None
    return json.load(open(path)).get(key)


def verdict(rep, rc=None):
    """ (ок, строки отчёта) — чистая функция над отчётом оценщика и recall из bits.jsonl.

    Ворота стоят только на переменных, которые фаза не изучает: знание (однофактовый recall)
    и положение на кривой перехода (κ композиции). Всё, что фаза изучает, отчитывается, но
    не гейтит.
    """
    # ось композиции -- выбор человека (`eval.compose.person_choice`), объявленная до
    # прогона. Строгое сравнение ответа у типа `older` мерит воспроизведение имени, а не
    # сравнение годов: 17.9 % против 72.7 % на калибровке 17.09.
    acc = rep.get('choice_accuracy', rep['accuracy'])
    facts = rep['facts_accuracy']
    k, se = kappa(acc), se_kappa(acc, rep['n'])
    lines = [f"выбор человека {acc:.1%} -> композиция κ {k:.1%} ± {se:.1%} (SE), "
             f"факты {facts:.1%} (n={rep['n']}, неразобрано {rep.get('unparsed_rate', 0):.1%})",
             f"монета дала бы {CHANCE:.0%}; сырая точность без поправки читается как "
             f"{CHANCE + (1 - CHANCE) * k:.1%}"]
    ok = True

    # --- ворота 1: знание -----------------------------------------------------------
    if rc is None:
        ok = False
        lines.append("НЕТ однофактового recall (bits.jsonl без acc_by_attr): ворота знания "
                     "не проверяются, а без них κ не читается")
    else:
        lo = min(rc['acc_by_attr'].values())
        lines.append(f"однофактовый recall: минимум по атрибутам {lo:.1%} "
                     f"(порог {RECALL_MIN:.0%})")
        if lo < RECALL_MIN:
            ok = False
            lines.append(f"НИЖЕ {RECALL_MIN:.0%}: модель не помнит биографии — сравнивать в "
                         f"петле нечего, и это вопрос к стенду, а не к архитектуре")

    # --- ворота 2: положение на кривой перехода -------------------------------------
    if k < LO:
        ok = False
        lines.append(f"НИЖЕ коридора κ {LO:.0%}: композиция не выучивается на этом бюджете — "
                     f"сетку не запускать, править бюджет (больше итераций) или N")
    elif k > HI:
        ok = False
        lines.append(f"ВЫШЕ коридора κ {HI:.0%}: насыщение — на потолке петля и глубина "
                     f"неразличимы по построению; править N или итерации")
    else:
        lines.append(f"в коридоре κ {LO:.0%}–{HI:.0%}: бюджет годен, сетку можно запускать")

    # --- измерение, а не ворота: двухфактовое извлечение ----------------------------
    where = "в коридоре" if LO <= facts <= HI else ("ниже коридора" if facts < LO else "выше")
    lines.append(f"двухфактовое извлечение {facts:.1%} — {where} {LO:.0%}–{HI:.0%}. "
                 f"ИЗМЕРЕНИЕ, не ворота: это транспорт, то есть зависимая переменная фазы, "
                 f"вторая ось сравнения C против A")
    if rc is not None:
        one = min(rc['acc_by_attr'].values())
        if one > 0 and facts < one ** 2 * 0.9:
            lines.append(f"  при независимости было бы ≈ {one ** 2:.0%} ({one:.0%} на факт): "
                         f"извлечение двух фактов в одной последовательности стоит заметно "
                         f"дороже одного — потолка у эталона нет, мерить есть что")

    # --- предупреждение, не ворота: подсказка в вопросе -----------------------------
    if facts < k + FACT_MARGIN:
        lines.append(f"ПРЕДУПРЕЖДЕНИЕ: факты не опережают композицию κ на {FACT_MARGIN:.0%} — "
                     f"композиция «обгоняет» извлечение, чего быть не может. Так выглядел "
                     f"снятый тип born_in. Не ворота (обе величины — предмет фазы), но "
                     f"формат вопросов проверить")
    return ok, lines


def contrast(a_reps, m_reps):
    """ Второе условие ворот стенда: A_κ − mix_κ > 2·SE по трём сидам на сторону.

    Записано 18.09, до прогонов. Коридор 0.30…0.90 говорит, что эталон измерим, но не
    говорит, что глубина на этом стенде что-то значит. Если mix_L2 (та же рука C с одной
    итерацией) даёт то же, что dense L=6, то вопрос «заменяет ли петля глубину» не имеет
    ответа ни при какой рабочей точке: заменять нечего, и это вывод о стенде.
    """
    ka = [kappa(r.get('choice_accuracy', r['accuracy'])) for r in a_reps]
    km = [kappa(r.get('choice_accuracy', r['accuracy'])) for r in m_reps]
    n = min(len(ka), len(km))
    ma, mm = sum(ka) / len(ka), sum(km) / len(km)
    gap = ma - mm
    lines = [f"A κ {ma:.1%} ({', '.join(f'{k:.1%}' for k in ka)})",
             f"mix_L2 κ {mm:.1%} ({', '.join(f'{k:.1%}' for k in km)})",
             f"контраст A − mix = {gap:+.1%}"]
    if n < N_SEEDS:
        lines.append(f"сидов {n} < {N_SEEDS}: вердикт по контрасту не печатается")
        return None, gap, lines
    sd = (sum((k - ma) ** 2 for k in ka) / (len(ka) - 1)) ** 0.5
    thr = THR_K * sd
    lines.append(f"порог 2·SE = 1.633·sd(A) = {thr:.1%}")
    ok = gap > thr
    lines.append("глубина на этом стенде значима: контраст выше порога" if ok else
                 "КОНТРАСТ ВНУТРИ ПОРОГА: глубина на этом стенде ничего не даёт, и тогда "
                 "«заменяет ли петля глубину» не имеет ответа — заменять нечего")
    return ok, gap, lines


def across_seeds(reps, recalls=None):
    """ Ворота по среднему κ трёх сидов плюс порог фазы из их разброса.

    Форма чтения объявлена до прогонов WSD-калибровки. На косинусе один и тот же эталон дал
    κ = 57.0 % и 22.6 %, и вердикт переворачивался сидом; при n < 3 он не печатается вовсе.
    Печатается и порог фазы 1.633*sd: если он больше самой κ, критерий `C_κ >= 0.9·A_κ`
    неизмерим, и это вывод о стенде, а не о руке.
    """
    # ворота знания проверяются и здесь. В первой редакции многосидовой ветки их не было, и
    # 18.09 она напечатала вердикт, не заметив, что у третьего сида recall 64.7 % при пороге
    # 90 %. Ворота, которые молчат о своём же условии, хуже отсутствующих.
    ks = [kappa(r.get('choice_accuracy', r['accuracy'])) for r in reps]
    n = len(ks)
    mean = sum(ks) / n
    sd = (sum((k - mean) ** 2 for k in ks) / (n - 1)) ** 0.5 if n > 1 else float('nan')
    lines = ["сиды κ: " + ", ".join(f"{k:.1%}" for k in ks),
             f"среднее κ {mean:.1%}" + (f", sd {sd:.1%}" if n > 1 else "")]
    if n < N_SEEDS:
        lines.append(f"сидов {n} < {N_SEEDS}: вердикт не печатается (правило 4 из the PLAN notes (not in this repository))")
        return None, mean, sd, lines
    thr = THR_K * sd
    lines.append(f"порог фазы 1.633·sd = {thr:.1%} по κ")
    if thr > abs(mean):
        lines.append(f"ПОРОГ БОЛЬШЕ САМОЙ κ ({thr:.1%} > {abs(mean):.1%}): критерий "
                     f"C_κ >= 0.9·A_κ на этом стенде неизмерим — это вывод о стенде")
    ok = LO <= mean <= HI
    lines.append(f"среднее κ {'в коридоре' if ok else 'ВНЕ коридора'} {LO:.0%}–{HI:.0%}")
    if recalls:
        low = [(i, r) for i, r in enumerate(recalls) if r is not None and r < RECALL_MIN]
        if low:
            ok = False
            lines.append("ворота знания НЕ пройдены у сидов "
                         + ", ".join(f"#{i + 1} ({r:.1%})" for i, r in low)
                         + f" при пороге {RECALL_MIN:.0%}: модель не помнит биографии")
        elif any(r is None for r in recalls):
            ok = False
            lines.append("у части сидов нет acc_by_attr: ворота знания не проверяются")
    return ok, mean, sd, lines


def main(argv=None):
    ap = argparse.ArgumentParser(description='ворота калибровки Фазы 3')
    ap.add_argument('run_dir', nargs='+')
    ap.add_argument('--shallow', nargs='+', default=None,
                    help='каталоги контрастной руки mix_L2: второе условие ворот стенда')
    ap.add_argument('--set', default='eval_pairs')
    args = ap.parse_args(argv)
    if args.shallow:
        a = [read(d, args.set) for d in args.run_dir]
        m = [read(d, args.set) for d in args.shallow]
        if any(x is None for x in a + m):
            print("нет compose.json у части прогонов — прогнать eval/compose.py")
            return 1
        ok, gap, lines = contrast(a, m)
        print("=== ворота стенда: контраст по глубине ===")
        for line in lines:
            print(" ", line)
        print("КОНТРАСТ:", "пройден" if ok else ("НЕ пройден" if ok is False
                                                 else "вердикт не печатается"))
        return 0 if ok else 2

    if len(args.run_dir) > 1:
        reps, bad = [], []
        for d in args.run_dir:
            r = read(d, args.set)
            (reps.append(r) if r is not None else bad.append(d))
        print("=== ворота калибровки Фазы 3, по сидам ===")
        for d, r in zip([d for d in args.run_dir if read(d, args.set) is not None], reps):
            rcx = recall(d)
            lo = min(rcx['acc_by_attr'].values()) if rcx else float('nan')
            print(f"  {os.path.basename(d):<16} κ {kappa(r.get('choice_accuracy', r['accuracy'])):>7.1%}"
                  f"  факты {r['facts_accuracy']:>6.1%}  recall {lo:>6.1%}")
        for d in bad:
            print(f"  {os.path.basename(d):<16} нет compose.json — прогнать eval/compose.py")
        recalls = []
        for d in args.run_dir:
            if read(d, args.set) is None:
                continue
            rcx = recall(d)
            recalls.append(min(rcx['acc_by_attr'].values()) if rcx else None)
        ok, mean, sd, lines = across_seeds(reps, recalls)
        for line in lines:
            print(" ", line)
        print("ВОРОТА:", "пройдены" if ok else ("НЕ пройдены" if ok is False
                                                else "вердикт не печатается"))
        return 0 if ok else 2

    rep = read(args.run_dir[0], args.set)
    if rep is None:
        print(f"нет compose.json в {args.run_dir[0]} — прогнать eval/compose.py")
        return 1
    args.run_dir = args.run_dir[0]
    rc = recall(args.run_dir)
    ok, lines = verdict(rep, rc)
    print("=== ворота калибровки Фазы 3 ===")
    for line in lines:
        print(" ", line)
    pair_facts = {}
    for t, b in sorted(rep.get('by_type', {}).items()):
        if b.get('n'):
            print(f"  {t:<10} ответ {b['accuracy']:.1%}  κ {kappa(b['accuracy']):.1%}"
                  f"  факты {b['facts_accuracy']:.1%}")
            pair_facts[t] = b['facts_accuracy']

    if rc is None:
        print("  однофактовый recall не прочитан: нет bits.jsonl или acc_by_attr")
    else:
        print(f"  однофактовый recall (канонические промпты, итерация {rc['iter']}): "
              + ", ".join(f"{a} {v:.1%}" for a, v in rc['acc_by_attr'].items()))
        if rc['bits_per_person'] is not None:
            print(f"  бит на человека {rc['bits_per_person']:.2f}")
        # подпись формат-специфичного знания: пара требует ДВУХ фактов и не может
        # обгонять один факт, если знание одно и то же
        for qtype, attr in (('same_city', 'work_city'), ('same_birth', 'birth_city')):
            one = rc['acc_by_attr'].get(attr)
            both = pair_facts.get(qtype)
            if one is not None and both is not None and both > one:
                print(f"  ВНИМАНИЕ: {qtype} даёт {both:.1%} на ДВУХ фактах при {one:.1%} на "
                      f"одном ({attr}) — знание формат-специфично, и «точность фактов» "
                      f"меряет не ту же память, что биты Фазы 0")
    print("ВОРОТА:", "пройдены" if ok else "НЕ пройдены — решение владельца до сетки")
    return 0 if ok else 2


if __name__ == '__main__':
    sys.exit(main())
