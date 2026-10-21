""" data/phase4b/wikidata.py: the QLever TSV and enwiki SQL parsers on tiny fixtures in the real formats """
import gzip

from data.phase4b.wikidata import literal, load, qid, redirects, year

E = 'http://www.wikidata.org/entity/'


def _w(path, header, rows):
    path.write_text(header + '\n' + ''.join('\t'.join(r) + '\n' for r in rows), encoding='utf-8')


def test_cells():
    assert qid(f'<{E}Q42>') == 'Q42'
    assert literal('"Douglas Adams"@en') == 'Douglas Adams'
    assert literal('""Scarface" John Williams"@en') == '"Scarface" John Williams'
    assert year('1952-03-11T00:00:00Z') == '1952' and year('"1952-03-11T00:00:00Z"^^<x>') == '1952' and year('-0500-01-01T00:00:00Z') is None


def test_load(tmp_path):
    _w(tmp_path / 'people.tsv', '?p\t?title\t?label', [[f'<{E}Q42>', '"Douglas Adams"@en', '"Douglas Adams"@en']])
    _w(tmp_path / 'aliases.tsv', '?p\t?alias', [[f'<{E}Q42>', '"Douglas Noel Adams"@en']])
    _w(tmp_path / 'p569.tsv', '?p\t?v', [[f'<{E}Q42>', '1952-03-11T00:00:00Z'], [f'<{E}Q42>', '1952-01-01T00:00:00Z']])
    _w(tmp_path / 'p19.tsv', '?p\t?v', [[f'<{E}Q42>', f'<{E}Q350>']])
    _w(tmp_path / 'p27.tsv', '?p\t?v', [[f'<{E}Q42>', f'<{E}Q145>'], [f'<{E}Q42>', f'<{E}Q174193>']])
    _w(tmp_path / 'p106.tsv', '?p\t?v', [])
    _w(tmp_path / 'values.tsv', '?v\t?label', [[f'<{E}Q350>', '"Cambridge"@en'], [f'<{E}Q145>', '"United Kingdom"@en']])
    _w(tmp_path / 'valalias.tsv', '?v\t?alias', [[f'<{E}Q145>', '"UK"@en']])
    d = load(str(tmp_path))
    assert d['people'] == {'Q42': ('Douglas Adams', 'Douglas Adams')}
    assert d['aliases'] == {'Q42': ['Douglas Noel Adams']}
    assert d['facts']['p569'] == {'Q42': ['1952']} and d['facts']['p27'] == {'Q42': ['Q145', 'Q174193']}
    assert d['value_names']['Q145'] == ['United Kingdom', 'UK']


def test_redirects(tmp_path):
    page = tmp_path / 'page.sql.gz'
    red = tmp_path / 'redirect.sql.gz'
    with gzip.open(page, 'wt') as f:
        f.write("INSERT INTO `page` VALUES (8,0,'Douglas_Adams','',0,0,0.1,'x','x',1,2,'wikitext',NULL),"
                "(9,0,'Douglas_Noel_Adams','',1,0,0.1,'x','x',1,2,'wikitext',NULL),(10,1,'Douglas_Adams','',0,0,0.1,'x','x',1,2,'w',NULL),"
                "(11,0,'D\\'Adams','',1,0,0.1,'x','x',1,2,'wikitext',NULL);\n")
    with gzip.open(red, 'wt') as f:
        f.write("INSERT INTO `redirect` VALUES (9,0,'Douglas_Adams','',''),(11,0,'Douglas_Adams','',''),(12,0,'Other','','');\n")
    assert redirects(str(page), str(red), ['Douglas Adams']) == {'Douglas Adams': ['Douglas Noel Adams', "D'Adams"]}
    with gzip.open(red, 'wt') as f:                       # the current dumps: one row per line after INSERT ... VALUES
        f.write("INSERT INTO `redirect` VALUES\n(9,0,'Douglas_Adams','',''),\n(11,0,'Douglas_Adams','',''),\n(12,0,'Other','','');\n")
    with gzip.open(page, 'wt') as f:
        f.write("INSERT INTO `page` VALUES\n(8,0,'Douglas_Adams','',0,0,0.1,'x','x',1,2,'wikitext',NULL),\n"
                "(9,0,'Douglas_Noel_Adams','',1,0,0.1,'x','x',1,2,'wikitext',NULL),\n(11,0,'D\\'Adams','',1,0,0.1,'x','x',1,2,'wikitext',NULL);\n")
    assert redirects(str(page), str(red), ['Douglas Adams']) == {'Douglas Adams': ['Douglas Noel Adams', "D'Adams"]}
