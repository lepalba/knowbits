"""
Композиция двух фактов: точность финального ответа и точность промежуточных фактов.

    python eval/compose.py out/p3_calib --data data/bios/N100000_s1

Вопрос подаётся как промпт, ответ достраивается жадно. Считаются две разные вещи, и их
нельзя смешивать:

    ответ      верен ли финальный вывод («A.», «Yes.») -- это и есть композиция
    факты      верны ли оба промежуточных значения, выписанных до вывода -- это извлечение

**Почему обе.** Часть 3.2 Allen-Zhu показывает, что без CoT композиция не выучивается вовсе;
значит разделение «достал факты» и «сравнил их» — единственный способ понять, что именно не
работает, когда ответ неверен. Модель, у которой факты верны, а вывод нет, не умеет
сравнивать; модель, у которой неверны факты, просто не помнит биографию, и петля с памятью
тут ни при чём.

**Что НЕ печатается.** Вердикт фазы по этим числам не печатается, пока по ним не прошёл
конвейер разбора судьи из `the PHASE3 notes (not in this repository)` (α-переименование → тождества → числа → везение).
Фаза 2 показала, что между первым и четвёртым шагом число падает втрое.

Отчёт кладётся рядом с прогоном в `compose.json`, по одному ключу на набор, и существующий
ключ не перезаписывается без `--force` — тот же формат самоописания, что у `igsm.json`
(`n`, `accuracy`, флаг судьи, `evaluator_sha`).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from data.bios.compose import QTYPES                                   # noqa: E402
from data.bios.tokenizer import BPETokenizer, path_in                  # noqa: E402
from eval.generate import greedy                                       # noqa: E402

SCHEMA = 1


def evaluator_sha():
    h = hashlib.sha256()
    for p in ('eval/compose.py', 'eval/generate.py', 'data/bios/compose.py'):
        h.update(open(os.path.join(ROOT, p), 'rb').read())
    return h.hexdigest()[:12]


def split_answer(text, eot='<|endoftext|>'):
    """ ' A: 1974. B: 1981. A.' -> (['1974', '1981'], 'A') или (None, None).

    EOT отрезается здесь, а не у вызывающего: жадная генерация останавливается ПОСЛЕ него,
    и он попадает в последнюю часть — ту самую, в которой лежит финальный вывод. Без этого
    сравнение с эталоном ложно всегда, а точность печатается как ровно 0.0 % при живых
    промежуточных фактах (так закрылись ворота калибровки 17.09 в 04:54).
    """
    text = (text or '').split(eot)[0]
    parts = [p.strip() for p in text.strip().split('. ') if p.strip()]
    if len(parts) < 3:
        return None, None
    facts = []
    for p in parts[:2]:
        if ': ' not in p:
            return None, None
        facts.append(p.split(': ', 1)[1].strip())
    return facts, parts[2].rstrip('.').strip()


def person_choice(qtype, got_ans, want_ans):
    """ Выбран ли верный человек — ось композиции, объявленная до прогона (`the PHASE3 notes (not in this repository)`).

    У типов Yes/No ответ и так один токен, и это обычная точность. У `older` ответ — полное
    имя, и строгое сравнение мерит не сравнение годов, а воспроизведение имени: 17.9 % против
    72.7 % по выбору человека на калибровке 17.09. Поэтому здесь сравнивается **первое слово**
    имени; пары, у которых оно совпадает у обоих, генератор отбраковывает, иначе ось не
    определена.

    Метрика объявлена ДО прогона, на котором читается: число, полученное поправкой задним
    числом на том же прогоне, где поправка придумана, воротами не засчитывается.
    """
    if got_ans is None or want_ans is None:
        return False
    if qtype != 'older':
        return got_ans == want_ans
    return got_ans.split()[:1] == want_ans.split()[:1]


def evaluate(model, rows, tok, device, batch_size=32, max_new=None, loop_iters=None,
             dump=None):
    budget = max_new or int(max(len(tok.encode_chunk(r['a'])) for r in rows) * 1.5)
    prompts = [[tok.eot_id] + tok.encode_chunk(r['q']) for r in rows]
    outs, cut = greedy(model, prompts, tok, budget, device, batch_size, loop_iters)
    rep = {'schema': SCHEMA, 'n': len(rows), 'max_new': budget, 'loop_iters': loop_iters,
           'answer_correct': 0, 'facts_correct': 0, 'unparsed': 0, 'truncated': 0,
           'facts_swapped': 0, 'choice_correct': 0,
           'by_type': {t: {'n': 0, 'answer': 0, 'facts': 0, 'swapped': 0, 'choice': 0}
                       for t in QTYPES}}
    dump_limit = 10 ** 9 if dump is None else 200
    # greedy возвращает только новые токены (row[width:]), промпт обрезать не нужно
    for r, out, was_cut in zip(rows, outs, cut):
        want_facts, want_ans = split_answer(r['a'])
        gen = tok.decode(out)
        got_facts, got_ans = split_answer(gen)
        ok_ans = got_ans is not None and got_ans == want_ans
        ok_facts = got_facts is not None and got_facts == want_facts
        # Перестановка фактов считается отдельно: она -- НЕ незнание. Вид отказа назван в
        # `the PHASE3 notes (not in this repository)` до прогона: оба факта верны как множество, но приписаны не тем
        # людям. У симметричных типов (Yes/No) это ответа не меняет, у «кто старше» --
        # меняет на противоположный, и тогда точность уходит НИЖЕ монеты.
        swapped = (not ok_facts and got_facts is not None
                   and len(got_facts) == 2 and got_facts == want_facts[::-1])
        rep['facts_swapped'] += swapped
        rep['by_type'][r['type']]['swapped'] += swapped
        ok_choice = person_choice(r['type'], got_ans, want_ans)
        rep['choice_correct'] += ok_choice
        rep['by_type'][r['type']]['choice'] += ok_choice
        if dump is not None and len(dump) < dump_limit:
            dump.append({'type': r['type'], 'q': r['q'], 'want': r['a'], 'got': gen,
                         'ok_ans': bool(ok_ans), 'ok_facts': bool(ok_facts),
                         'swapped': bool(swapped), 'truncated': bool(was_cut)})
        rep['answer_correct'] += ok_ans
        rep['facts_correct'] += ok_facts
        rep['unparsed'] += got_ans is None
        rep['truncated'] += was_cut
        b = rep['by_type'][r['type']]
        b['n'] += 1
        b['answer'] += ok_ans
        b['facts'] += ok_facts
    n = rep['n']
    rep['accuracy'] = rep['answer_correct'] / n
    rep['facts_accuracy'] = rep['facts_correct'] / n
    rep['unparsed_rate'] = rep['unparsed'] / n
    rep['truncation_rate'] = rep['truncated'] / n
    rep['swap_rate'] = rep['facts_swapped'] / n
    rep['choice_accuracy'] = rep['choice_correct'] / n
    for t, b in rep['by_type'].items():
        if b['n']:
            b['accuracy'] = b['answer'] / b['n']
            b['facts_accuracy'] = b['facts'] / b['n']
            b['swap_rate'] = b['swapped'] / b['n']
            b['choice_accuracy'] = b['choice'] / b['n']
    return rep


def main(argv=None):
    ap = argparse.ArgumentParser(description='композиция двух фактов на bioS')
    ap.add_argument('run_dir')
    ap.add_argument('--data', required=True)
    ap.add_argument('--set', default='eval_pairs')
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--batch-size', type=int, default=32)
    ap.add_argument('--loop-iters', type=int, default=None)
    ap.add_argument('--ckpt', default=None)
    ap.add_argument('--force', action='store_true')
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    ap.add_argument('--dump', default=None,
                    help='файл jsonl с генерациями (до 200 штук) для разбора глазами')
    args = ap.parse_args(argv)

    from model import GPT, GPTConfig
    out_path = os.path.join(args.run_dir, 'compose.json')
    stored = json.load(open(out_path)) if os.path.exists(out_path) else {}
    # Ключ включает чекпоинт: два снимка одного прогона -- две разные записи, а не одна.
    # В Фазе 2 вторая команда оценки затирала igsm.json первой вместе с числом ворот, и это
    # стоило дня. Здесь та же ошибка ловится форматом, а не памятью.
    ckpt_tag = ('@' + os.path.splitext(os.path.basename(args.ckpt))[0]) if args.ckpt else ''
    key = args.set + ckpt_tag + (f'_loop{args.loop_iters}' if args.loop_iters else '')
    sha = evaluator_sha()
    if key in stored and stored[key].get('evaluator_sha') == sha and not args.force:
        print(f"{key}: уже посчитан этим оценщиком — пропуск (--force чтобы пересчитать)")
        return 0

    rows = [json.loads(l) for l in open(os.path.join(args.data, f'{args.set}.jsonl'))]
    if args.limit:
        rows = rows[:args.limit]
    tok = BPETokenizer.load(path_in(args.data))
    ckpt_path = args.ckpt or os.path.join(args.run_dir, 'ckpt.pt')
    ckpt = torch.load(ckpt_path, map_location=args.device, weights_only=False)
    model = GPT(GPTConfig(**ckpt['model_args']))
    model.load_state_dict({k[len('_orig_mod.'):] if k.startswith('_orig_mod.') else k: v
                           for k, v in ckpt['model'].items()})
    model.eval().to(args.device)

    dump = [] if args.dump else None
    rep = evaluate(model, rows, tok, args.device, args.batch_size, loop_iters=args.loop_iters,
                   dump=dump)
    if args.dump:
        with open(args.dump, 'w') as f:
            for row in dump:
                f.write(json.dumps(row, ensure_ascii=False) + '\n')
        print(f"дамп: {len(dump)} генераций -> {args.dump}")
    rep.update(set=args.set, ckpt=os.path.basename(ckpt_path), evaluator_sha=sha,
               at_iter=ckpt.get('iter_num'))
    stored[key] = rep
    with open(out_path, 'w') as f:
        json.dump(stored, f, indent=2, ensure_ascii=False)
    print(f"{key}: ответ {rep['accuracy']:.1%}, факты {rep['facts_accuracy']:.1%} "
          f"(n={rep['n']}, неразобрано {rep['unparsed_rate']:.1%}, "
          f"оборвано {rep['truncation_rate']:.1%}, перестановка {rep['swap_rate']:.1%})\n"
          f"  выбор человека {rep['choice_accuracy']:.1%} — ось композиции")
    for t in QTYPES:
        b = rep['by_type'][t]
        if b['n']:
            print(f"  {t:<10} выбор {b['choice_accuracy']:.1%}  ответ {b['accuracy']:.1%}"
                  f"  факты {b['facts_accuracy']:.1%}  (n={b['n']})")
    return 0


if __name__ == '__main__':
    sys.exit(main())
