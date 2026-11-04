# MOE-38, сид 3 (владелец 03.11): MoE-512 + общий эксперт + память — конфиг сида 1 (p4_4c_MoE_M_shared_512), меняются только seed, mem_seed, moe_seed — как сиды 4a (mem_seed = 1234 + k;
# moe_seed = 4242 + 2(k − 1): + 1 занят экспертами руки с общим экспертом). Ожидания владельца — записаны до запуска (журнал — not in this repository).
exec(open('config/p4_4c_MoE_M_shared_512.py').read())
out_dir = 'out/p4_4c_MoE_M_shared_512_s3'
seed = 3
mem_seed = 1237
moe_seed = 4246
