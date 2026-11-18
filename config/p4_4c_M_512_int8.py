# Фаза 5a-0 (владелец 07.11): M-std-512 (сид 1, mem_seed 1235) со строками на хосте в int8 с per-row absmax scale — деквантование в bf16 при отправке на карту,
# квантование с округлением к ближайшему после шага 8-битного Adam; Adam-состояния — как у M-std-512. Ожидания владельца — журнал 07.11 — not in this repository, до реализации.
exec(open('config/p4_4c_M_512.py').read())
out_dir = 'out/p4_4c_M_512_int8'
mem_rows_int8 = 'nearest'
