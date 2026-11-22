"""
Appendix B, «Backbone and training configuration» (owner 17.11): the backbone and the training recipe of every stand and backbone of the paper,
read from the run records in results/ (config.json, result.json) -- tables/cfg_arch.tex and tables/cfg_train.tex, and with --out-dir
docs/paper/tables/B5_config.md (the same tables with the trace: row -> runs -> keys). Called from analysis/paper_tables.main.

    the records    bioS (executables/python/train.py): config.json {'config': …, 'bios': …, 'tokens_per_iter', 'max_iters'}, result.json 'params';
                   the text stands (executables/python/train_p4.py): a flat config.json ('params' -- every parameter on the device)
    not recorded   what the run records do not carry is the code of every run, named in the trace as such (CODE): the precision of the text
                   stands (train_p4: bf16 autocast), the optimizer classes (AdamW of the backbone, model.configure_optimizers; the 8-bit Adam of
                   the rows behind the bus, memory_bus.Adam8bit; the table as a parameter -- its own group of the same AdamW with no weight
                   decay), the form of the schedules (cosine) and the init of the bioS rows (memory.py: N(0, 1) when mem_init_std is not set)
    a cell         the distinct values over the runs of a row, joined by « / » in the order of the row's runs (one value -- one value)
"""

from __future__ import annotations

import os

from analysis import paper_tables as pt

S3 = lambda b: [b, b + '_s2', b + '_s3']

# (stand, backbone, runs) -- one row per backbone of a stand; the runs are those the paper's tables and figures read (the arms of the backbone)
S3N = lambda b: [f'{b}_s{k}' for k in (1, 2, 3)]
ROWS = [
    ('bioS 40K', '', ['p35_cal36_N40k_s1']),   # owner 17.11: the runs at E = 1 000 (p35_cal_N20k_s1, p35_cal_N40k_s1) left with Fig. R1
    ('bioS 80K', '', ['p35_cal36_N80k_s1', 'p35_A_N80k_s2', 'p35_A_N80k_s3', *S3N('p35_C_N80k'), *S3N('s4_Isum_N80k'),
                                                         's4_Iatt_N80k_s1', 's4_Iattmax_N80k_s1']),
    ('bioS 80K', 'wide', ['p35_B_N80k_s1']),
    ('bioS 20K, App.~\\ref{app:loop}', '', ['p3c_A_s1', 'p3c_A_s2', 'p3c_A_s3', 'rv_R1_s4']),
    ('bioS 20K, App.~\\ref{app:loop}', '', ['rv_R2p_s1', 'rv_R2p_s2', 'rv_R2p_s3']),
    ('bioS 20K, App.~\\ref{app:loop}', '', ['rv_R3p_s1_lr1.5e-3', 'rv_R3p_s2_lr1.5e-3', 'rv_R3p_s3_lr1.5e-3']),
    ('pre-check', '', ['p4_step0b_M0', 'p4_step0b_M0_d64', 'p4_step0b_M0_rB', 'p4_step0b_M0_rB_d64']),
    ('pre-check, low $E$', '', ['p4_step0c_A0_lowE', 'p4_step0c_M0_lowE', 'p4_5b_M0_dump_lowE', 'p4_5b_M0_sqrt_a003', 'p4_5b_M0_sqrt_a005',
                                                             'p4_5b_M0_sqrt_a008', 'p4_5b_M0_sqrt_a012', 'p4_5b_M0_sqrt_a020', 'p4_5b_M0_adagrad_008']),
    ('text', '38M', [*S3('p4_4c_A_512'), *S3('p4_4c_M_512'), 'p4_4c_M_512_rerun', 'p4_4c_M_512_W1', 'p4_4c_M_512_W4', 'p4_4c_M_512_W16', 'p4_4c_M_512_W64',
                     *S3('p4_5b_M_lr_sqrt_512')]),
    ('text', '133M', [*S3('p4_A_std'), *S3('p4_M_std'), 'p4_G_std', 'p4_MG', 'p4_A_std_text', 'p4_A_std_text750', *S3('p4_5b_M_lr_sqrt_a008'),
                      'p4_5b_M_lr_df', 'p4_5b_M_lr_bio', 'p4_5b_M_mask_oracle', 'p4_5b_M_adagrad_960_f16']),
    ('text', '340M', [*S3('p4_4c_A_1536'), *S3('p4_4c_M_1536'), *S3('p4_5b_M_lr_sqrt_1536')]),
    ('text', '760M', [*S3('p4_5a_A_2304'), 'p4_5a_M_2304_int8', *S3('p4_5b_M_lr_sqrt_2304_int8')]),
    ('text', 'looped', ['p4_A', 'p4_G', 'p4_M']),
    ('text', 'MoE', [*S3('p4_4c_MoE_512'), 'p4_4c_MoE_M_512']),
    ('text', 'MoE + shared', ['p4_4c_MoE_shared_512', *S3('p4_4c_MoE_M_shared_512')]),
    ('Wikipedia', '133M', [*S3('p4b_A_std'), *S3('p4b_M_std_al'), 'p4b_M_std_al_wm', *S3('p4b_M_rec_wiki_oracle_sqrt')]),
]

LROWS = [(s + (f' {b}' if b else ''), '', rs) for s, b, rs in ROWS]   # one label column: the stand and the backbone

CODE = {   # what the run records do not carry: the code of the runs (the trace names it so)
    'prec_text': ('bf16', 'train_p4.py: torch.autocast(dtype=torch.bfloat16)'),
    'prec_bios': ('bf16', 'train.py: dtype = bfloat16 (config.json) under torch.autocast'),
    'opt': ('AdamW', 'model.configure_optimizers: torch.optim.AdamW'),
    'cos_bios': ('cosine', 'train.py get_lr: lr_schedule = cosine'),
    'cos_text': ('cosine', 'train_p4.py lr_at: cosine to learning_rate · min_lr_frac'),
    'row_bus': ('8-bit Adam, host', 'memory_bus.Adam8bit (betas of the backbone, no weight decay)'),
    'row_param': ('Adam, device', 'train_p4.py: the table -- a group of the AdamW, weight decay 0'),
    'row_bios': ('Adam, device', 'model.configure_optimizers: the memory group, weight decay 0'),
    'wu_bios': ('warm-up steps', 'train.py: warmup_iters = max(1, int(warmup_frac · max_iters)) when warmup_iters = 0 (config.json keeps warmup_frac)'),
    'init_bios': ('1', 'memory.py: PersonMemory randn; IndexMemory randn · mem_init_std, default 1.0 (model.GPTConfig)'),
}


def cfg(root, r):
    c = pt.jload(root, r, 'config.json')
    assert c is not None, f'{r}: no config.json'
    return c


def is_bios(c):
    return 'config' in c and 'bios' in c


def fmt_int(x):
    return f'{x:,}'.replace(',', '\\,')


def fmt_m(x):
    return f'{x / 1e6:.2f}M' if x < 1e7 else f'{x / 1e6:.0f}M'


def lr_s(x):
    m, e = f'{x:.1e}'.split('e')
    m = m.rstrip('0').rstrip('.')
    return f'{m}e{int(e)}'


def join(vals):
    out = []
    for v in vals:
        if v not in out:
            out.append(v)
    return ' / '.join(out)


def backbone_params(root, r, c):
    """ the backbone without the embeddings (the paper's convention): bioS -- result.json params.backbone; the text stands -- the dense arm's
    config params − (vocab + context) · d (wte, tied with the head, and wpe); a mixture of experts -- total / active per token """
    if is_bios(c):
        return fmt_m(pt.jload(root, r)['params']['backbone'])
    emb = (c['vocab_size'] + c['block_size']) * c['n_embd']
    mem = 0
    if c.get('mem_mode') not in (None, 'none'):          # no dense arm on the stand: − the table ('param': a parameter on the device) − W_o, W_g
        dv = c.get('mem_dim') or c['n_embd']
        mem = (c['rows'] * dv if c['mem_mode'] == 'param' else 0) + 2 * c['n_embd'] * dv
    p = fmt_m(c['params'] - emb - mem)
    act = (pt.jload(root, r).get('moe') or {}).get('params_active_per_token')
    return p + (f' ({fmt_m(act - emb)} active)' if act else '')


def arch_row(root, rs):
    cs = [cfg(root, r) for r in rs]
    dense = [r for r, c in zip(rs, cs) if (is_bios(c) and not c['config'].get('memory')) or (not is_bios(c) and c.get('mem_mode') in (None, 'none'))]
    g = lambda c, k: c['config'][k] if is_bios(c) else c[k]
    layers = join([str(g(c, 'n_layer')) + (f' $\\times$ {g(c, "loop_iters")}' if g(c, 'loop_iters') > 1 else '') for c in cs])
    pr = join([backbone_params(root, r, cfg(root, r)) for r in (dense or rs[:1])])
    vocab = join([fmt_int(c['bios']['vocab_size'] if is_bios(c) else c['vocab_size']) for c in cs])
    return [layers, join([str(g(c, 'n_embd')) for c in cs]), join([str(g(c, 'n_head')) for c in cs]), pr,
            join([fmt_int(g(c, 'block_size')) for c in cs]), vocab], dense or rs[:1]


def train_row(root, rs):
    cs = [cfg(root, r) for r in rs]
    out = []
    for c in cs:
        if is_bios(c):
            k = c['config']
            wu = fmt_int(k['warmup_iters'] or max(1, int(k['warmup_frac'] * c['max_iters'])))    # steps: train.py, warmup_iters = max(1, int(warmup_frac · max_iters))
            mn = '0' if not k['min_lr'] else lr_s(k['min_lr'])
            out.append((fmt_int(c['tokens_per_iter']), fmt_int(c['max_iters']), lr_s(k['learning_rate']), wu, f"{CODE['cos_bios'][0]} to {mn}",
                        str(k['weight_decay']), CODE['prec_bios'][0] if k['dtype'] == 'bfloat16' else k['dtype'],
                        f"{CODE['opt'][0]} ({k['beta1']}, {k['beta2']})", str(k['grad_clip'])))
        else:
            out.append((fmt_int(c['batch_tokens']), fmt_int(c['n_steps']), lr_s(c['learning_rate']), fmt_int(c['warmup']),
                        f"{CODE['cos_text'][0]} to {c['min_lr_frac']}$\\times$", str(c['weight_decay']), CODE['prec_text'][0],
                        f"{CODE['opt'][0]} ({c['beta1']}, {c['beta2']})", str(c['grad_clip'])))
    return [join([o[i] for o in out]) for i in range(9)]


def row_recipe(root, r):
    """ (d_v, init, step, optimizer) of a memory arm, or None for a dense one """
    c = cfg(root, r)
    if is_bios(c):
        k = c['config']
        if not k.get('memory'):
            return None
        return (str(k['mem_dim']), f"$\\mathcal{{N}}(0, {CODE['init_bios'][0]})$", f"{k['mem_lr_mult']:g}$\\times$ backbone lr", CODE['row_bios'][0])
    mode = c.get('mem_mode')
    if mode in (None, 'none'):
        return None
    dv = str(c.get('mem_dim') or c['n_embd'])
    s = c['mem_init_std']
    init = f'$\\mathcal{{N}}(0, {s:g}^2)$' if s != 1 else '$\\mathcal{N}(0, 1)$'
    if c.get('mem_init_rows'):
        init += '; full names: dense dump'
    if c.get('mem_row_opt') == 'adagrad':
        step = f"$\\eta$ = {c['mem_row_adagrad_lr']:g}" + (f", {c['mem_row_adagrad_acc']} accumulator" if c.get('mem_row_adagrad_acc') else '')
        opt = 'AdaGrad, ' + ('host' if mode == 'bus' else 'device')
    else:
        if c.get('mem_row_lr_sqrt_a'):
            step = f"max({lr_s(c['mem_row_lr'])}, {c['mem_row_lr_sqrt_a']:g}/$\\sqrt{{t}}$)"
        elif c.get('mem_row_lr_mult'):
            step = f"{c['mem_row_lr_mult']:g}$\\times$ backbone lr"
        elif c.get('mem_row_lr_df_max'):
            step = (f"{lr_s(c['mem_row_lr_df'])} at df $\\le$ {c['mem_row_lr_df_max']}" + (' (entities)' if c.get('mem_row_lr_df_bio') else '')
                    + f", else {lr_s(c['mem_row_lr'])}")
        else:
            step = f"{lr_s(c['mem_row_lr'])}, constant"
        opt = CODE['row_bus'][0] if mode == 'bus' else CODE['row_param'][0]
    if c.get('mem_rows_int8'):
        opt += ', int8 rows'
    return (dv, init, step, opt)


def mem_rows(root):
    """ one line per distinct row recipe of a stand: (stand, recipe, runs) """
    out = []
    for stand, bb, rs in LROWS:
        groups = {}
        for r in rs:
            rec = row_recipe(root, r)
            if rec is not None:
                groups.setdefault(rec, []).append(r)
        for rec, g in groups.items():
            out.append((stand, rec, g))
    return out


def _table(label, caption, cols, head, rows, panels=None):
    from analysis import paper_layout
    s = paper_layout.table(label, caption, cols, head, rows, panels, full=False).replace('analysis/paper_layout.py', 'analysis/paper_config.py')
    return s.replace('\\begin{table}[t]', '\\begin{table}[!htbp]')   # owner 17.11: the appendix tables -- [!htbp], \\FloatBarrier before the headings


def tex(root):
    arch, train = [], []
    for stand, bb, rs in LROWS:
        a, _ = arch_row(root, rs)
        arch.append(' & '.join([stand] + a) + ' \\\\')
        train.append(' & '.join([stand] + train_row(root, rs)) + ' \\\\')
    t1 = _table('cfgA', 'Backbones of the stands, from the run records: layers (blocks $\\times$ passes for a looped backbone), parameters without the embeddings.',
                'lrrrrrr', ['stand & layers & $d$ & heads & parameters & context & vocabulary \\\\'], arch)
    mem = [' & '.join([s, *rec]) + ' \\\\' for s, rec, _ in mem_rows(root)]
    t2 = _table('cfgB', 'Training of the backbone (a) and of the memory rows (b), from the run records.', None, None, None, panels=[
        ('(a) backbone', 'lrrrrlrlll', ['stand & tokens / step & steps & peak lr & warm-up steps & schedule & wd & precision & optimizer & clip \\\\'],
         train),
        ('(b) memory rows', 'lllll', ['stand & $d_v$ & init & step & optimizer \\\\'], mem)])
    return t1, t2


def md(root):
    L = ['# Таб. B5 — ствол и обучение по стендам (приложение B, «Backbone and training configuration»); из записей прогонов', '']
    L += ['| стенд | слои | d | головы | параметры | контекст | словарь | токенов / шаг | шагов | пиковый lr | прогрев, шагов | расписание | wd | точность | оптимизатор | clip |',
          '|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|']
    for stand, bb, rs in LROWS:
        a, _ = arch_row(root, rs)
        L.append('| ' + ' | '.join([stand] + a + train_row(root, rs)) + ' |')
    L += ['', '**Строки памяти:**', '', '| стенд | d_v | инициализация | шаг | оптимизатор | руки |', '|---|---|---|---|---|---|']
    for s, rec, g in mem_rows(root):
        L.append('| ' + ' | '.join([s, *rec, ', '.join(g)]) + ' |')
    L += ['', '**Трассировка:**', '', '| строка | прогоны | файл | записи |', '|---|---|---|---|']
    for stand, bb, rs in LROWS:
        L.append(f'| {stand} | {", ".join(rs)} | `{pt.T()}/<run>/config.json`, `result.json` | ' + ('bioS' if is_bios(cfg(root, rs[0])) else 'текст') + ' |')
    L += ['', 'Ключи — bioS: `config.{n_layer, loop_iters, n_embd, n_head, block_size, '
                 'learning_rate, warmup_frac, warmup_iters, min_lr, weight_decay, beta1, beta2, grad_clip, dtype, memory, mem_dim, mem_lr_mult}`, `bios.vocab_size`, '
                 '`tokens_per_iter`, `max_iters`, result `params.backbone`; текст: `n_layer, loop_iters, n_embd, n_head, block_size, vocab_size, batch_tokens, n_steps, '
                 'learning_rate, warmup, min_lr_frac, weight_decay, beta1, beta2, grad_clip, params, mem_mode, mem_dim, mem_init_std, mem_row_lr, mem_row_lr_mult, '
                 'mem_row_lr_sqrt_a, mem_row_lr_df(_max, _bio), mem_init_rows, mem_row_opt, mem_row_adagrad_lr, mem_row_adagrad_acc, mem_rows_int8`, result `moe.params_active_per_token`.']
    L += ['', '**Не из записей (код прогонов):**', '']
    L += [f'- {v[0]} — {v[1]}' for v in CODE.values()]
    return '\n'.join(L) + '\n'


def write(root, tex_dir='', out_dir='', layout=None):
    if layout:                                    # the calling paper_tables' layout (run as __main__ it is another module object)
        pt.LAYOUT.update(layout)
    if tex_dir:
        t1, t2 = tex(root)
        open(os.path.join(tex_dir, 'cfg_arch.tex'), 'w').write(t1)
        open(os.path.join(tex_dir, 'cfg_train.tex'), 'w').write(t2)
        print('cfg_arch, cfg_train — готово', flush=True)
    if out_dir:
        open(os.path.join(out_dir, 'B5_config.md'), 'w').write(md(root))
        print('B5_config — готово', flush=True)
