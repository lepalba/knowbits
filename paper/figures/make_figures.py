"""
The figures of the paper (the paper plan, section 3 -- not in this repository) drawn from the release's results/ -- no number is typed in by hand. Markers, line styles
and hatches tell the arms apart in black and white; the colour of an arm (owner 17.11: one palette for every figure, agreed with Fig. 1) is
added to them; whiskers = sd over seeds where a point has n = 3, in the colour of their curve or bar.

    python paper/figures/make_figures.py --results results --out paper/figures

Writes fig_R1.pdf (calibration recall / κ against N), fig_R2.pdf (κ(E) on text, the arms of the standard backbone), fig_R3.pdf (bioS-RU: κ
within / cross against f), fig_R4.pdf (phase 4b: κ-real@64 by bucket of N_fact, test and QA), fig_R5.pdf (the floor by exposures, M₀ vs A₀), fig_R6.pdf (κ at
E = 10 against the width), fig_R7.pdf (recall at E = 10 against the width). Fig. M1 (the pipeline) is a diagram, drawn separately.
"""

from __future__ import annotations

import argparse
import os
import statistics as st
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt                                            # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from analysis import paper_tables as pt                                    # noqa: E402

plt.rcParams.update({'font.size': 8, 'axes.linewidth': 0.6, 'lines.linewidth': 1.0, 'lines.markersize': 4, 'legend.frameon': False,
                     'figure.dpi': 150, 'savefig.bbox': 'tight', 'pdf.fonttype': 42,
                     'font.family': 'serif', 'font.serif': ['Times New Roman', 'Nimbus Roman', 'STIXGeneral'], 'mathtext.fontset': 'stix'})   # owner 17.11: the font of the text
K, G1, G2 = '0.0', '0.45', '0.7'          # grey levels
# owner 17.11: the palette of the arms (agreed with Fig. 1)
C_DENSE, C_MEM, C_ROW, C_HASH, C_BOTH = '#C8642A', '#4A90D9', '#12355B', '#888888', '#444444'
C_E3610, C_E1000 = '#C8642A', '#E3A77F'   # «Saturating the weights»: the dense backbone at E ≈ 3 610 and E = 1 000
W1, H1 = 3.3, 2.2                         # one column


def msd(xs, k=100):
    xs = [x * k for x in xs if x is not None]
    return (st.mean(xs), st.stdev(xs) if len(xs) > 1 else 0.0) if xs else (None, None)


def load(root, run, name='result.json'):
    return pt.jload(root, run, name)


def series(ax, xs, ys, es, label, sty, capsize=2):
    """ Owner 25.11: a one-seed series gets no error bars, so its legend key is the marker
    and the line only. The curve itself is unchanged -- `plot` draws the same line, colour
    and marker as `errorbar` with a zero `yerr` did. """
    if es is None or all(not e for e in es):
        return ax.plot(xs, ys, label=label, **sty)
    return ax.errorbar(xs, ys, yerr=es, capsize=capsize, label=label, **sty)


def fig_r1(root, out):
    """ calibration recall(N): arm A (R3′, no memory) -- E = 1 000 and E ≈ 3 610; 20K of the second edition = R3′ ×3, 80K = A ×3 """
    e1000 = [(20, ['p35_cal_N20k_s1']), (40, ['p35_cal_N40k_s1'])]
    e3610 = [(20, ['rv_R3p_s1_lr1.5e-3', 'rv_R3p_s2_lr1.5e-3', 'rv_R3p_s3_lr1.5e-3']), (40, ['p35_cal36_N40k_s1']),
             (80, ['p35_cal36_N80k_s1', 'p35_A_N80k_s2', 'p35_A_N80k_s3'])]
    fig, axs = plt.subplots(1, 2, figsize=(2 * W1, H1))
    fig.subplots_adjust(wspace=0.35)          # owner 17.11: the y label of the right panel clear of the left panel
    for ax, key, lab in ((axs[0], 'recall', 'recall, worst attribute (%)'), (axs[1], 'kappa', 'κ, bio-only pairs (%)')):
        for pts, sty, name in ((e1000, dict(color=C_E1000, ls='--', marker='s', mfc='white'), 'E = 1 000'),
                               (e3610, dict(color=C_E3610, ls='-', marker='o'), 'E ≈ 3 610')):
            xs, ys, es = [], [], []
            for n, runs in pts:
                m, s = msd([load(root, r)[key] for r in runs])
                xs.append(n); ys.append(m); es.append(s)
            series(ax, xs, ys, es, name, sty)
        ax.set_xscale('log', base=2); ax.set_xticks([20, 40, 80]); ax.set_xticklabels(['20K', '40K', '80K'])
        ax.set_xlabel('people N'); ax.set_ylabel(lab); ax.set_ylim(0, 105)
    axs[0].legend(loc='lower left')
    fig.savefig(os.path.join(out, 'fig_R1.pdf')); plt.close(fig)
    return 'fig_R1.pdf'


def fig_r2(root, out):
    """ κ by exposure class E on FineWeb-Edu + bioS, four arms of the standard backbone 12 × 960 (owner 28.10): A-std, M-std -- whiskers = sd
    over the three seeds; G-std, M+G-std -- one seed each """
    ES = [10, 30, 100, 300]
    arms = [('dense', ['p4_A_std', 'p4_A_std_s2', 'p4_A_std_s3'], dict(color=C_DENSE, ls='--', marker='s', mfc='white')),
            ('memory', ['p4_M_std', 'p4_M_std_s2', 'p4_M_std_s3'], dict(color=C_MEM, ls='-', marker='o')),
            ('hashed key', ['p4_G_std'], dict(color=C_HASH, ls='-.', marker='D', mfc=C_HASH)),
            ('both keys', ['p4_MG'], dict(color=C_BOTH, ls=':', marker='^', mfc='white'))]
    fig, ax = plt.subplots(figsize=(W1, H1))
    for name, runs, sty in arms:
        rs = [load(root, r) for r in runs]
        ms = [msd([x['by_class'][str(e)]['kappa'] for x in rs]) for e in ES]
        series(ax, ES, [m for m, _ in ms], [s for _, s in ms], name, sty)
    ax.set_xscale('log'); ax.set_xticks(ES); ax.set_xticklabels([str(e) for e in ES])
    ax.set_xlabel('exposures per biography E'); ax.set_ylabel('κ (%)'); ax.set_ylim(-5, 105); ax.legend(loc='lower right')   # owner 17.11: the legend font as in the other figures
    fig.savefig(os.path.join(out, 'fig_R2.pdf')); plt.close(fig)
    return 'fig_R2.pdf'


def fig_r3(root, out):
    """ bioS-RU: κ within (own language) and cross (the other language) against the share f of bilingual people; f = 0.25 -- n = 3 """
    pts = [(0.0, ['s6_RU0_N80k_s1']), (0.05, ['s6_RU5_N80k_s1']), (0.25, ['s6_RU25_N80k_s1', 's6_RU25_N80k_s2', 's6_RU25_N80k_s3'])]
    fig, ax = plt.subplots(figsize=(W1, H1))
    for nm, keys, sty in (('within (EN, RU)', ('kappa_within_en', 'kappa_within_ru'), dict(color=G1, ls='--', marker='s', mfc='white')),
                          ('cross (EN→RU, RU→EN)', ('kappa_cross_en_ru', 'kappa_cross_ru_en'), dict(color=K, ls='-', marker='o'))):
        xs, ys, es = [], [], []
        for f, runs in pts:
            v = [st.mean(load(root, r, 'eval_ru.json')['ckpt.pt'][k] for k in keys) for r in runs]
            m, s = msd(v); xs.append(f); ys.append(m); es.append(s)
        series(ax, xs, ys, es, nm, sty)
    ax.set_xticks([0, 0.05, 0.25]); ax.set_xlabel('share of bilingual people f'); ax.set_ylabel('κ (%)'); ax.set_ylim(0, 105)
    ax.legend(loc='lower right')
    fig.savefig(os.path.join(out, 'fig_R3.pdf')); plt.close(fig)
    return 'fig_R3.pdf'


def fig_r4(root, out):
    """ phase 4b: κ-real@64 by bucket of N_fact (mean over attributes), test and QA entities. Owner 17.11 (after the merge of release item 35):
    A-std, M-std-al and M-rec-wiki-oracle at n = 3, whiskers = sd over the seeds (M-std-al-wm out of the figure -- Appendix B); without those
    results -- the figure of the three arms at one seed, as before """
    B = ['1', '2-3', '4-10+11-30+31-100+>100']
    sty = [dict(color=C_DENSE, edgecolor=K, hatch=''), dict(color=C_MEM, edgecolor=K, hatch='//'), dict(color=C_ROW, edgecolor=K, hatch='')]
    n3 = [(nm, [b, b + '_s2', b + '_s3']) for nm, b in (('dense', 'p4b_A_std'), ('memory', 'p4b_M_std_al'), ('memory, row step', 'p4b_M_rec_wiki_oracle_sqrt'))]   # owner 17.11: the names of Tab. R5
    if all(load(root, r, 'p4b_eval.json') is not None for _, ns in n3 for r in ns):
        arms = n3
    else:
        arms = [('A-std', ['p4b_A_std']), ('M-std-al', ['p4b_M_std_al']), ('M-std-al-wm', ['p4b_M_std_al_wm'])]
    fig, axs = plt.subplots(1, 2, figsize=(2 * W1, H1), sharey=True)
    for ax, part, ttl in ((axs[0], 'test', 'test entities (text only)'), (axs[1], 'qa', 'QA entities')):
        for i, ((nm, ns), s) in enumerate(zip(arms, sty)):
            v = [[pt.k64(load(root, r, 'p4b_eval.json'), part, b) * 100 for r in ns] for b in B]
            kw = dict(yerr=[st.stdev(x) for x in v], error_kw=dict(elinewidth=0.6, capsize=1.5, ecolor=s['color'])) if len(ns) > 1 else {}
            ax.bar([j + (i - 1) * 0.27 for j in range(len(B))], [st.mean(x) for x in v], width=0.27, label=nm, linewidth=0.6, **kw, **s)
        ax.set_xticks(range(len(B))); ax.set_xticklabels(['1', '2–3', '4+']); ax.set_xlabel('bucket of $N_\\mathrm{fact}$'); ax.set_title(ttl, fontsize=8)
    axs[0].set_ylabel('κ-real@64 (%)'); axs[0].legend(loc='upper left')
    fig.savefig(os.path.join(out, 'fig_R4.pdf')); plt.close(fig)
    return 'fig_R4.pdf'


def fig_r5(root, out):
    """ the floor by exposures in the regular form (phase 4a, step 0, backbone 3⊗4, d = 384): M₀ and A₀ on the lowE stand, E = 1 … 300
    (owner 21.10: both arms from E = 1, the same stand; A₀ is one run, not joined with p4_step0b_A0); one seed each; log axis. Owner 17.11: with the
    result of p4_5b_M0_sqrt_a008 in results/ (release item 34) -- a third curve, the memory with the row step """
    fig, ax = plt.subplots(figsize=(W1, H1))
    arms = [('dense', 'p4_step0c_A0_lowE', dict(color=C_DENSE, ls='--', marker='s', mfc='white')),
            ('memory, constant step', 'p4_step0c_M0_lowE', dict(color=C_MEM, ls='-', marker='o'))]
    if load(root, 'p4_5b_M0_sqrt_a008') is not None:          # owner 17.11: the third curve -- the memory with the row step (a = 0.08), where its result exists
        arms.append(('memory, row step', 'p4_5b_M0_sqrt_a008', dict(color=C_ROW, ls=':', marker='^', mfc='white')))
    for nm, run, sty in arms:
        bc = load(root, run)['by_class']
        es = sorted(bc, key=float)
        ax.plot([float(e) for e in es], [bc[e]['kappa'] * 100 for e in es], label=nm, **sty)
    ax.set_xscale('log'); ax.set_xticks([1, 3, 5, 10, 30, 100, 300]); ax.set_xticklabels(['1', '3', '5', '10', '30', '100', '300'])
    ax.set_xlabel('exposures per biography E'); ax.set_ylabel('κ (%)'); ax.set_ylim(-5, 105)
    ax.legend(loc='upper left', bbox_to_anchor=(0.25, 0.54), labelspacing=0.3, handlelength=1.6, handletextpad=0.4, borderaxespad=0, borderpad=0.2)   # owner 17.11: in the empty area between the memory curves and dense, left of E = 100
    fig.savefig(os.path.join(out, 'fig_R5.pdf')); plt.close(fig)
    return 'fig_R5.pdf'


def fig_r6(root, out):
    """ κ at E = 10 against the width of the backbone (12 layers); every width at n = 3 where the seeds 2, 3 are in results/ (owner 07.11) """
    sd = lambda b: [r for r in (b, b + '_s2', b + '_s3') if os.path.exists(os.path.join(root, r, 'result.json'))]
    D = [(512, sd('p4_4c_A_512'), sd('p4_4c_M_512')), (960, ['p4_A_std', 'p4_A_std_s2', 'p4_A_std_s3'], ['p4_M_std', 'p4_M_std_s2', 'p4_M_std_s3']),
         (1536, sd('p4_4c_A_1536'), sd('p4_4c_M_1536'))]
    fig, ax = plt.subplots(figsize=(W1, H1))
    for j, nm, sty in ((1, 'dense', dict(color=C_DENSE, ls='--', marker='s', mfc='white')), (2, 'memory', dict(color=C_MEM, ls='-', marker='o'))):   # owner 17.11: the names of the tables
        xs, ys, es = [], [], []
        for d in D:
            m, s = msd([load(root, r)['by_class']['10']['kappa'] for r in d[j]])
            xs.append(d[0]); ys.append(m); es.append(s)
        series(ax, xs, ys, es, nm, sty)
        if j == 2:                             # owner 07.11 (the caption of Fig. R6): the dashed level of the 38M backbone with memory
            ax.axhline(ys[0], color=C_MEM, ls=(0, (6, 3)), lw=0.6, zorder=0)   # the level of the memory curve: its colour
    ax.set_xscale('log', base=2); ax.set_xticks([512, 960, 1536]); ax.set_xticklabels(['512', '960', '1536'])
    ax.set_xlabel('width d of the backbone'); ax.set_ylabel('κ at E = 10 (%)'); ax.set_ylim(0, 105); ax.legend(loc='lower right')
    fig.savefig(os.path.join(out, 'fig_R6.pdf')); plt.close(fig)
    return 'fig_R6.pdf'


def fig_r7(root, out):
    """ recall at E = 10 against the width (owner 11.11; the draft of analysis/p5_drafts.py, moved here 17.11): A-std, M-std and (owner 19.11) the
    row step at 512 / 960 / 1536 / 2304 (n = 3; owner 22.11: at 2304 the dense backbone and the row step three seeds, the constant step one; int8 rows) """
    seeds = lambda b: [b, b + '_s2', b + '_s3']
    D = [(512, seeds('p4_4c_A_512'), seeds('p4_4c_M_512'), seeds('p4_5b_M_lr_sqrt_512')),
         (960, seeds('p4_A_std'), seeds('p4_M_std'), seeds('p4_5b_M_lr_sqrt_a008')),
         (1536, seeds('p4_4c_A_1536'), seeds('p4_4c_M_1536'), seeds('p4_5b_M_lr_sqrt_1536')),
         (2304, seeds('p4_5a_A_2304'), ['p4_5a_M_2304_int8'], seeds('p4_5b_M_lr_sqrt_2304_int8'))]     # owner 19.11 / 22.11: + the row step at every width
    fig, ax = plt.subplots(figsize=(W1, H1))
    for j, nm, sty in ((1, 'dense', dict(color=C_DENSE, ls='--', marker='s', mfc='white')), (2, 'memory, constant step', dict(color=C_MEM, ls='-', marker='o')),
                       (3, 'memory, row step', dict(color=C_ROW, ls=':', marker='^', mfc='white'))):   # owner 17.11 / 19.11: the names of the tables
        xs, ys, es = [], [], []
        for d in D:
            m, s = msd([load(root, r)['by_class']['10']['recall']['mean'] for r in d[j]])
            xs.append(d[0]); ys.append(m); es.append(s)
        series(ax, xs, ys, es, nm, sty)
    ax.set_xscale('log', base=2); ax.set_xticks([512, 960, 1536, 2304]); ax.set_xticklabels(['512', '960', '1536', '2304'])
    ax.set_xlabel('width d of the backbone'); ax.set_ylabel('recall at E = 10 (%)'); ax.set_ylim(0, 105)
    ax.legend(loc='lower right', bbox_to_anchor=(1.0, 0.0), labelspacing=0.3, handlelength=1.6, handletextpad=0.4, borderaxespad=0.1, borderpad=0.1)   # owner 19.11: clear of the three curves
    fig.savefig(os.path.join(out, 'fig_R7.pdf')); plt.close(fig)
    return 'fig_R7.pdf'


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', required=True, help='the release results/ directory (one directory per run)')
    ap.add_argument('--out', default=os.path.join(ROOT, 'paper', 'figures'))
    a = ap.parse_args(argv)
    pt.LAYOUT.update(dir='', trace='results')
    os.makedirs(a.out, exist_ok=True)
    unused = os.path.join(a.out, '..', 'unused', 'figures')          # Fig. R3 is not in the paper since 28.10, Fig. R1 since 17.11 (owner): kept there
    os.makedirs(unused, exist_ok=True)
    for fn in (fig_r1, fig_r2, fig_r3, fig_r4, fig_r5, fig_r6, fig_r7):
        print(fn(a.results, unused if fn in (fig_r1, fig_r3) else a.out), '— готово')
    return 0


if __name__ == '__main__':
    sys.exit(main())
