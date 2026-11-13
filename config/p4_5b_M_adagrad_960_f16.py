# Вариант p4_5b_M_adagrad_960 с накопителем AdaGrad в fp16 (если 8-битный не прошёл тест тождества с fp32 на 200 шагах; журнал 10.11 — not in this repository).
exec(open('config/p4_5b_M_adagrad_960.py').read())
out_dir = 'out/p4_5b_M_adagrad_960_f16'
mem_row_adagrad_acc = 'fp16'
