"""
Step 4 (the INDEX notes (not in this repository) section 1.1): df over the training stream of a stand and the class table by the
generator, on the session's small bioS stand.
"""

import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from data.bios.index_build import CLASSES, class_sets, classify, count_df  # noqa: E402
from textindex import pack                                                  # noqa: E402


def test_df_counts_every_document_of_the_stream_and_names_once_per_biography(bios_data):
    codes, df, n_docs = count_df(bios_data, seed=1, epochs=3)
    assert n_docs == 3 * len(bios_data.people)            # no question pool on this stand
    V = bios_data.vocab_size
    for p in range(5):
        full = pack(bios_data.name_ids[p].tolist()[:3], V)
        k = np.searchsorted(codes, full)
        assert codes[k] == full and df[k] >= 3               # in its biography in every epoch


def test_classes_of_names_values_and_templates(bios_data):
    sets = class_sets(bios_data, n_questions=50)
    V, tok = bios_data.vocab_size, bios_data.tok
    p = bios_data.people[0]
    name = bios_data.name_ids[0].tolist()
    codes = np.array(sorted({pack(name[:1], V), pack(tok.encode_chunk(' ' + p.values['major']), V)
                             if len(tok.encode_chunk(' ' + p.values['major'])) <= 3 else pack(name[:1], V),
                             pack(tok.encode_chunk(' was born on'), V)}))
    cls, _ = classify(codes, sets)
    got = {CLASSES[c] for c in cls}
    assert 'name_first' in got and 'template' in got
    if len(name) <= 3:
        c, _ = classify(np.array([pack(name, V)]), sets)
        assert CLASSES[c[0]] == 'name_full'
    mixed = pack([name[-1]] + tok.encode_chunk(' was'), V)
    c, _ = classify(np.array([mixed]), sets)
    assert CLASSES[c[0]] == 'mixed'


def test_full_name_swap_maps_x_rows_to_y_rows_at_the_same_slots(bios_data):
    import torch
    from eval.swap_index_row import full_name_slots, partners, segmentation, swap_map
    from memory import IndexMemory
    from model import GPTConfig
    from textindex import Index, admit
    codes, df, n_docs = count_df(bios_data, seed=1, epochs=2)
    ok = admit(codes, df, n_docs, k_min=2, df_max=0.5)
    idx = Index(codes[ok], df[ok], bios_data.vocab_size, bios_data.eot, n_docs, 2, 0.5)
    m = IndexMemory(GPTConfig(n_embd=16, memory=True, mem_kind='index', mem_dim=4, mem_index_read='sum',
                              vocab_size=bios_data.vocab_size, mem_index_rows=len(idx),
                              mem_pad_id=bios_data.eot))
    m.set_index(idx.codes)
    people = list(range(len(bios_data.people)))
    pairs = partners(bios_data, people[:20], people)
    assert pairs
    V = bios_data.vocab_size
    for x, y in pairs.items():
        assert x != y and segmentation(bios_data, x) == segmentation(bios_data, y)
        src, dst, dropped = swap_map(m, bios_data, x, y)
        slots = full_name_slots(bios_data, x)
        assert dropped == 0 and len(src) == len(slots) > 0
        nx, ny = bios_data.name_ids[x].tolist(), bios_data.name_ids[y].tolist()
        for (s, n), a, b in zip(slots, src, dst):
            assert int(m.codes[a]) == pack(nx[s:s + n], V) and int(m.codes[b]) == pack(ny[s:s + n], V)
