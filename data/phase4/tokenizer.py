"""
Phase 4a, the PHASE4 notes (not in this repository) section 1.1 (owner, the project log, 11.10 10:05): the 16K byte-level BPE of HF `tokenizers`, trained on a sample of
the mix in the corpus proportion, with EOT (<|endoftext|>, id 0).

The R1 key function (wordkeys.py) reads token KINDS from the vocabulary strings (a token with a leading space and a letter/digit
opens a word). A byte-level token is a byte string; `vocab` holds it decoded as UTF-8 with the incomplete multi-byte pieces of a
letter written as 'x' (a letter for the kind: a word piece, never punctuation) -- the word-boundary adapter of the owner's answer.

    python data/phase4/tokenizer.py train --out $D/phase4/tokenizer_16k.json --text <parquet> --stand $D/phase4/stand_4a
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

EOT = '<|endoftext|>'
VOCAB = 16384


def _byte_decoder():
    from tokenizers import pre_tokenizers
    alphabet = pre_tokenizers.ByteLevel.alphabet()
    # GPT-2's bytes_to_unicode: printable bytes map to themselves, the rest to 256 + k in order
    bs = list(range(ord('!'), ord('~') + 1)) + list(range(ord('¡'), ord('¬') + 1)) + list(range(ord('®'), ord('ÿ') + 1))
    cs, n = bs[:], 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    dec = {chr(c): b for b, c in zip(bs, cs)}
    assert set(dec) == set(alphabet)
    return dec


class P4Tokenizer:
    def __init__(self, path):
        from tokenizers import Tokenizer
        self.path = path
        self.tk = Tokenizer.from_file(path)
        self.eot_id = self.tk.token_to_id(EOT)
        assert self.eot_id == 0
        self.vocab_size = self.tk.get_vocab_size()
        dec = _byte_decoder()
        self.vocab = []
        for i in range(self.vocab_size):
            t = self.tk.id_to_token(i)
            if t == EOT:
                self.vocab.append(EOT)
                continue
            raw = bytes(dec[ch] for ch in t)
            self.vocab.append(raw.decode('utf-8', errors='replace').replace('�', 'x'))

    def encode(self, text):
        return self.tk.encode(text, add_special_tokens=False).ids

    encode_chunk = encode

    def encode_batch(self, texts):
        return [e.ids for e in self.tk.encode_batch(texts, add_special_tokens=False)]

    def decode(self, ids):
        return self.tk.decode([int(i) for i in ids], skip_special_tokens=False)


def train(texts, out, vocab=VOCAB):
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    tk = Tokenizer(models.BPE())
    tk.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tk.decoder = decoders.ByteLevel()
    tr = trainers.BpeTrainer(vocab_size=vocab, special_tokens=[EOT], initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
                             show_progress=False)
    tk.train_from_iterator(texts, trainer=tr)
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    tk.save(out)
    return P4Tokenizer(out)


def text_docs(parquet_paths, limit_chars=None, start_doc=0):
    """ FineWeb-Edu documents in file and row order (the 'text' column) """
    import pyarrow.parquet as pq
    n, k = 0, 0
    for path in parquet_paths:
        f = pq.ParquetFile(path)
        for rg in range(f.num_row_groups):
            for t in f.read_row_group(rg, columns=['text']).column('text').to_pylist():
                if k >= start_doc:
                    yield t
                    n += len(t)
                    if limit_chars is not None and n >= limit_chars:
                        return
                k += 1


def mix_sample(parquet_paths, stand_dir, chars=200_000_000, shares=(750, 256, 120), seed=1):
    """ the training sample of the tokenizer: text : biographies : questions in the corpus proportion by tokens (owner) """
    from data.phase4.stand import Stand
    s = Stand(stand_dir)
    tot = sum(shares)
    want = [chars * x / tot for x in shares]
    out = list(text_docs(parquet_paths, limit_chars=want[0]))
    rng = np.random.default_rng([seed, 51])
    got = 0
    ks = rng.permutation(len(s.people))
    for k in ks:
        t = s.bio_text(int(k), int(rng.integers(int(s.E[k]))))
        out.append(t)
        got += len(t)
        if got >= want[1]:
            break
    got = 0
    for e in s.classes():
        rows, _ = s.questions(e, tag=None, n=max(1, int(want[2] / 4 / 150)))
        for r in rows:
            out.append(r['q'] + r['a'])
            got += len(r['q'] + r['a'])
    rng.shuffle(out)
    return out, {'text_chars': int(want[0]), 'bio_chars_target': int(want[1]), 'question_chars': got, 'docs': len(out)}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=('train',))
    ap.add_argument('--out', required=True)
    ap.add_argument('--text', nargs='+', required=True)
    ap.add_argument('--stand', required=True)
    ap.add_argument('--chars', type=int, default=200_000_000)
    a = ap.parse_args(argv)
    texts, info = mix_sample(a.text, a.stand, a.chars)
    tok = train(texts, a.out)
    info.update({'vocab': tok.vocab_size, 'out': a.out})
    json.dump(info, open(a.out + '.info.json', 'w'), indent=1)
    print(json.dumps(info))
    return 0


if __name__ == '__main__':
    sys.exit(main())
