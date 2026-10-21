"""
The FineWeb-Edu manifest of the phase-4 mixes (release, owner 21.10): which documents a mix used, without the data. The text of a mix is
read in file / row order (data/phase4/tokenizer.text_docs, no filter): train = the first n_train documents, val = the next n_val, then
(A-std-text) the extra train documents. Writes the sha256 of the parquet files, per mix the row ranges (file, first row, last row) of each
part, the first / last document id, the sha256 of the id list (one id per line, utf-8) and the sha256 of train.bin / val.bin /
docs.npz; with --ids, the id lists themselves (gzip).

    python data/phase4/fineweb_manifest.py --parquet $FW/000_00000.parquet $FW/001_00000.parquet --mix $D/phase4/mix_4a $D/phase4/mix_text \
        --out manifests/fineweb_edu.json
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os


def sha256(path, chunk=1 << 24):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(chunk), b''):
            h.update(b)
    return h.hexdigest()


def ids_in_order(paths):
    import pyarrow.parquet as pq
    for k, path in enumerate(paths):
        f = pq.ParquetFile(path)
        row = 0
        for rg in range(f.num_row_groups):
            for i in f.read_row_group(rg, columns=['id']).column('id').to_pylist():
                yield k, row, i
                row += 1


def parts_of(mix_dir):
    """ (name, number of documents) in reading order: train, val, extra (A-std-text: the extra train documents after val) """
    j = json.load(open(os.path.join(mix_dir, 'mix.json')))
    n_val = j['val']['docs']
    extra = j.get('extra_text_tokens', 0)
    n_train = j['text']['docs']
    if not extra:
        return [('train', n_train), ('val', n_val)]
    # the train part of a mix with extra = the 4a train documents + the documents after val; their split is given by --base
    return [('train', None), ('val', n_val), ('extra', None)], n_train


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--parquet', nargs='+', required=True)
    ap.add_argument('--mix', nargs='+', required=True)
    ap.add_argument('--base-train-docs', type=int, default=635868, help='train documents before val in a mix with extra text (mix_4a: 635 868)')
    ap.add_argument('--out', required=True)
    ap.add_argument('--ids', action='store_true', help='also write the id lists (gzip) next to --out')
    a = ap.parse_args(argv)
    os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)
    res = {'source': 'HuggingFaceFW/fineweb-edu, sample/10BT', 'parquet': {os.path.basename(p): sha256(p) for p in a.parquet}, 'mixes': {}}
    for mix in a.mix:
        pp = parts_of(mix)
        if isinstance(pp, tuple):
            parts, total_train = pp
            parts = [('train', a.base_train_docs), parts[1], ('extra', total_train - a.base_train_docs)]
        else:
            parts = pp
        it = ids_in_order(a.parquet)
        out = {}
        for name, n in parts:
            h = hashlib.sha256()
            first = last = None
            ids = [] if a.ids else None
            for j in range(n):
                k, row, i = next(it)
                if j == 0:
                    first = (os.path.basename(a.parquet[k]), row, i)
                last = (os.path.basename(a.parquet[k]), row, i)
                h.update((i + '\n').encode())
                if ids is not None:
                    ids.append(i)
            out[name] = {'documents': n, 'first': {'file': first[0], 'row': first[1], 'id': first[2]},
                         'last': {'file': last[0], 'row': last[1], 'id': last[2]}, 'id_list_sha256': h.hexdigest()}
            if ids is not None:
                fn = os.path.join(os.path.dirname(a.out) or '.', f'{os.path.basename(os.path.normpath(mix))}_{name}_ids.txt.gz')
                with gzip.open(fn, 'wt') as f:
                    f.write('\n'.join(ids) + '\n')
        out['files'] = {fn: sha256(os.path.join(mix, fn)) for fn in ('train.bin', 'val.bin', 'docs.npz') if os.path.exists(os.path.join(mix, fn))}
        res['mixes'][os.path.basename(os.path.normpath(mix))] = out
        print(os.path.basename(mix), json.dumps({k: v.get('documents') if isinstance(v, dict) and 'documents' in v else v for k, v in out.items()}),
              flush=True)
    json.dump(res, open(a.out, 'w'), indent=1)
    return 0


if __name__ == '__main__':
    import sys
    sys.exit(main())
