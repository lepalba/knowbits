"""docs/PAPER_MAP.md: every table and figure of the paper -> its number in the paper, the internal name, the run keys behind it and the
reproduction guide that gives their commands.

    python analysis/paper_map.py --paper <paper sources, built> --out docs/PAPER_MAP.md

--paper is the directory of the paper's LaTeX sources after a build (main.aux, tables/*.tex, sections/*.tex -- e.g. the arXiv source
package, compiled once). The numbers and pages come from main.aux; the file of each table from its \\label; the run keys of a table from
the trace of its markdown table (docs/paper/tables/<name>.md, written by analysis/paper_tables.py from results/); the run keys of a figure
by running paper/figures/make_figures.py on results/ and recording the run directories it reads; the guide of a run key -- the file of
docs/reproduce/ that names it (or, for seeds 2 / 3, its seed-1 key)."""
import argparse, builtins, os, re, sys, tempfile
from collections import OrderedDict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# the LaTeX file of a table (paper/tables/<file>.tex) -> the markdown table whose trace lists its runs
TEX_TO_MD = {'R12': 'R12', 'full_R12': 'R12', 'R3': 'R3', 'R3_unloading': 'R3', 'full_R3': 'R3', 'R6': 'R6', 'full_R6': 'R6',
             'R5': 'R5_n3', 'full_R5': 'R5_n3', 'gradmask': 'R5', 'R7_rowstep': 'R7_rowstep', 'full_R7_rowstep': 'R7_rowstep',
             'R8': 'R8', 'full_R8': 'R8', 'B1': 'B1', 'B2': 'B2', 'B3': 'B3', 'B4': 'B4', 'C1': 'C1', 'C2': 'C2', 'E1': 'E1',
             'cfg_arch': 'B5_config', 'cfg_train': 'B5_config', 'A1_summary': None}
FIGURE_FN = {'R2': 'fig_r2', 'R4': 'fig_r4', 'R5': 'fig_r5', 'R6': 'fig_r6', 'R7': 'fig_r7', 'M1': None}   # M1: a diagram, no runs


def aux_labels(path):
    """ label -> (number, page) for the tab: / fig: labels of the build """
    out = {}
    for m in re.finditer(r'\\newlabel\{((?:tab|fig):[^}]+)\}\{\{([^}]*)\}\{([^}]*)\}', open(path, encoding='utf-8').read()):
        out[m.group(1)] = (m.group(2), m.group(3))
    return out


def label_files(paper):
    """ label -> the .tex file (without extension) that defines it """
    out = {}
    for sub in ('tables', 'sections'):
        d = os.path.join(paper, sub)
        for f in sorted(os.listdir(d)):
            if f.endswith('.tex'):
                for lab in re.findall(r'\\label\{((?:tab|fig):[^}]+)\}', open(os.path.join(d, f), encoding='utf-8').read()):
                    out[lab] = (sub, f[:-4])
    return out


def trace_runs(md_name):
    txt = open(os.path.join(ROOT, 'docs', 'paper', 'tables', md_name + '.md'), encoding='utf-8').read()
    keys = []
    for k in re.findall(r'results/([^/`\s|]+)/', txt):
        keys += braces(k)
    return list(OrderedDict.fromkeys(keys))


def braces(s):
    """ the shell brace patterns of the traces: p4_{A,M}_std{,_s2,_s3} -> six keys """
    m = re.search(r'\{([^{}]*)\}', s)
    if not m:
        return [s]
    return [x for alt in m.group(1).split(',') for x in braces(s[:m.start()] + alt + s[m.end():])]


def figure_runs(fn_name):
    """ run make_figures.<fn_name> on results/ and record every run directory it opens or checks """
    sys.path.insert(0, os.path.join(ROOT, 'paper', 'figures'))
    sys.path.insert(0, ROOT)
    import make_figures as mf
    mf.pt.LAYOUT.update(dir='', trace='results')                  # as make_figures.main: results/<run>/ directly
    res = os.path.join(ROOT, 'results') + os.sep
    seen = OrderedDict()
    def note(p):
        p = os.path.abspath(str(p))
        if p.startswith(res):
            seen[p[len(res):].split(os.sep)[0]] = 1
    real_open, real_exists = builtins.open, os.path.exists
    def open_(p, *a, **k):
        note(p); return real_open(p, *a, **k)
    def exists_(p):
        note(p); return real_exists(p)
    builtins.open, os.path.exists = open_, exists_
    try:
        with tempfile.TemporaryDirectory() as tmp:
            getattr(mf, fn_name)(res.rstrip(os.sep), tmp)
    finally:
        builtins.open, os.path.exists = real_open, real_exists
    return list(seen)


def guides():
    d = os.path.join(ROOT, 'docs', 'reproduce')
    return [(f, open(os.path.join(d, f), encoding='utf-8').read()) for f in sorted(os.listdir(d)) if re.match(r'\d_.*\.md$', f)]


def guide_of(run, gs):
    """ the guide that names the run key; the guides name seeds 2 / 3 and variants by their suffix next to the first key
    (`p4_5b_M_lr_sqrt_512` (`_s2.py`, `_s3.py`); `p4_5b_M0_sqrt_a008` (`_a005`, `_a012`, `_a020`)) """
    word = lambda k, t: re.search(r'(?<![\w.])' + re.escape(k) + r'(?![\w])', t)
    for key in (run, re.sub(r'_s[23](?=_|$)', '_s1', run), re.sub(r'_s[23]$', '', run)):
        for f, txt in gs:
            if word(key, txt):
                return f
    stem, _, suf = run.rpartition('_')
    for f, txt in gs:
        if stem and re.search(r'(?<![\w.])' + re.escape(stem) + r'_\w', txt) and re.search(r'`_' + re.escape(suf) + r'(\.py)?`', txt):
            return f
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--paper', required=True)
    ap.add_argument('--out', default=os.path.join(ROOT, 'docs', 'PAPER_MAP.md'))
    a = ap.parse_args()
    labels, files, gs = aux_labels(os.path.join(a.paper, 'main.aux')), label_files(a.paper), guides()
    rows = []
    for lab, (num, page) in labels.items():
        kind = 'Table' if lab.startswith('tab:') else 'Figure'
        sub, f = files[lab]
        if kind == 'Table':
            name, md = f, TEX_TO_MD[f]
            runs = trace_runs(md) if md else []
            src = f'`docs/paper/tables/{md}.md` (trace)' if md else 'Table A1 (`docs/paper/tables/A1_paper.md`)'
        else:
            name = lab[4:]
            fn = FIGURE_FN[name]
            runs = figure_runs(fn) if fn else []
            src = f'`paper/figures/make_figures.py` ({fn})' if fn else 'a diagram'
        rows.append((kind, int(num) if num.isdigit() else num, page, name, runs, src))
    rows.sort(key=lambda r: (r[0] != 'Figure', r[1]))
    out = ['# The paper and this repository', '',
           'Every table and figure of the paper: its number and page in the paper, the internal name (the file of `paper/tables/` or',
           '`paper/figures/`), the run keys (directories of `results/`) and the guide in `docs/reproduce/` that gives the commands of each run.',
           'Written by `python analysis/paper_map.py --paper <the paper sources, built>`; the run keys of a table are those of its trace in',
           '`docs/paper/tables/`, those of a figure are the run directories `paper/figures/make_figures.py` reads. The tables are rebuilt from',
           '`results/` by `analysis/paper_tables.py`, the figures by `paper/figures/make_figures.py`.', '']
    missing = []
    for kind, num, page, name, runs, src in rows:
        out.append(f'## {kind} {num} — {name} (page {page})')
        out.append('')
        out.append(f'Source: {src}.')
        out.append('')
        if not runs:
            out.append('No runs.' if src == 'a diagram' else 'No runs of its own: a summary of the pre-registration tables.')
            out.append('')
            continue
        by_guide = OrderedDict()
        for r in runs:
            g = guide_of(r, gs)
            if g is None:
                missing.append((kind, num, r))
            by_guide.setdefault(g, []).append(r)
        out.append('| guide | run keys |')
        out.append('|---|---|')
        for g, rs in by_guide.items():
            gl = f'[`docs/reproduce/{g}`](reproduce/{g})' if g else 'not named in a guide'
            out.append(f'| {gl} | ' + ', '.join(f'`{r}`' for r in rs) + ' |')
        out.append('')
    open(a.out, 'w', encoding='utf-8').write('\n'.join(out).rstrip('\n') + '\n')
    print(f'{len(rows)} objects ({sum(r[0] == "Table" for r in rows)} tables, {sum(r[0] == "Figure" for r in rows)} figures) -> {a.out}')
    for m in missing:
        print('no guide:', *m)


if __name__ == '__main__':
    main()
