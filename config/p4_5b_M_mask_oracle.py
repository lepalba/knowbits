# Фаза 5b (владелец 08.11), рука M-mask-oracle (оракул, верхняя граница): M-std-960 (сид 1, mem_seed 1235); градиент в сумму строк (точка «e», как у -wm) —
# только на позициях, где целевой токен — значение атрибута биографии (разметка генератора: analysis/value_mask.py); читатель — полный градиент.
exec(open('config/p4_M_std.py').read())
out_dir = 'out/p4_5b_M_mask_oracle'
mem_wgrad = True
mem_wgrad_at = 'e'
mem_wgrad_oracle = 'phase4/mix_4a/value_mask.npy'
rows_save_adam = False             # 09.11, отклонение исполнителя (диск): rows.pt — только строки, без состояний Adam (как у сидов 2–3 фазы 5a)
