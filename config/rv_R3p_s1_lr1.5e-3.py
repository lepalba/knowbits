# Ревизия, стенд фазы 3, рука rv_R3′ (решение владельца 30.09, iso-param): LoopLM 2⊗3 -- общий
# стек из двух блоков, три прохода, без подмешивания входа и без норм на итерацию, лосс на
# каждой итерации (REVISION_2909 §2). d = 222: backbone 1 183 926 против 1 181 312 у dense_L6
# (+0.22 %). FLOP на токен ~3.4x от R1 -- осознанное отклонение от iso-FLOP (журнал 30.09).
# lr 1.5e-3: перенос из Mano отношением lr_loop/lr_dense = 1 даёт 3e-3, это и потолок стенда
# (фаза 0); ЭТОТ вариант -- после срабатывания страховки ÷2.
exec(open('config/p3_common.py').read())

out_dir = 'out/rv_R3p_s1_lr1.5e-3'

n_layer = 2
n_embd = 222
memory = False
loop_iters = 3
loop_style = 'looplm'
loop_loss = 'mean'
learning_rate = 1.5e-3
seed = 1
ckpt_every = 2000
