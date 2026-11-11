"""
analysis/paper_tables.py is the single source of Tab. R1–R7 (release, owner 21.10): rebuilt from results/ (one directory per run,
json only) they must equal the committed docs/paper/tables byte for byte -- a table edited by hand, or a result file that drifted, fails here.
Where there is no results/ (the working repository: the runs live on the GPU machine) the comparison is skipped. log_summary (the tokens
per second without log.csv) is checked on a tiny log.
"""

import json
import os

import pytest

from analysis import log_summary, paper_tables

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, 'results')
TABLES = os.path.join(ROOT, 'docs', 'paper', 'tables')


@pytest.mark.skipif(not os.path.isdir(RESULTS), reason='no results/ here')
def test_tables_rebuild_from_results(tmp_path):
    saved = dict(paper_tables.LAYOUT), dict(paper_tables.TPS)
    try:
        assert paper_tables.main(['--root', RESULTS, '--layout', 'results', '--out-dir', str(tmp_path)]) == 0
    finally:
        paper_tables.LAYOUT.update(saved[0]); paper_tables.TPS.update(saved[1])
    for t in ('R1', 'R2', 'R3', 'R4', 'R5', 'R6', 'R7', 'R8', 'R12', 'C1', 'C1_4a', 'B1', 'B2', 'B3', 'C2', 'E1', 'R7_rowstep', 'B4'):
        assert (tmp_path / f'{t}.md').read_text() == open(os.path.join(TABLES, f'{t}.md')).read(), f'{t}.md differs from results/'


def test_log_summary(tmp_path):
    raw = b'step,tokens_per_s\r\n0,10\r\n10,30\r\n20,20\r\n'          # csv writes CRLF: the hash is of these bytes
    (tmp_path / 'log.csv').write_bytes(raw)
    assert log_summary.main([str(tmp_path)]) == 0
    s = json.load(open(tmp_path / 'log_summary.json'))
    assert s['tokens_per_s_median'] == 20 and s['column'] == 'tokens_per_s' and s['log_csv']['rows'] == 3 and s['log_csv']['bytes'] == len(raw)
