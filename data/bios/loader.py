"""
The bioS data loader: biographies are re-rendered on the fly rather than written to disk,
because a run of E = 1000 exposures over N = 50K people is 4B tokens of text that only
differ by which of the 50 templates and which sentence order was drawn.

Exposure bookkeeping (the DESIGN notes (not in this repository) section 1): one *epoch* is one exposure of every
biography, in an order and with templates drawn from a generator seeded by (seed, epoch).
Tokens are packed nanoGPT-style -- [EOT] + biography, concatenated, cut into rows of
block_size (+1 for the shifted targets) -- and the tail of an epoch is carried into the
next one, so every token of every exposure is trained on exactly once and `exposures` is
exact rather than approximate.

Speed comes from caching token ids: every template piece is encoded once per
(attribute, template, opening, gender), every person's name and every person's six values
once, and a biography is then the concatenation of ~15 int32 arrays.
"""

from __future__ import annotations

import multiprocessing
import os
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from data.bios.generate import (ATTRS, NAME_SLOT, N_TEMPLATES, VALUE_SLOT, load_people,
                                sample_plan, sentence_skeleton)
from data.bios.tokenizer import BPETokenizer, path_in

FIXED, NAME, VALUE = 0, 1, 2  # item kinds of a cached sentence skeleton


# ---------------------------------------------------------------- step 4: the stage-1 column
#
# Step 4 (the INDEX notes (not in this repository), owner's note to section 1.2 of 08.10): stage 1 of the retrieval -- the candidate list of every
# document with the activation position of each row -- is PRECOMPUTED once per document and stored next to the data, one
# shard per epoch of the training stream (data/bios/index_column.py); in training the model only gathers rows by row_id.
# A shard: `row` int32 and `dpos` uint16 (position inside the document, counted from its EOT) of every event, `n` uint16 --
# events per document in stream order, `L` and `crc` of the epoch's tokens (checked on load).

def epoch_column(tokens, index):
    from textindex import doc_events
    import zlib
    pos, row = doc_events(tokens, index.codes, index.eot, index.vocab)
    eots = np.flatnonzero(np.asarray(tokens) == index.eot)
    doc = np.searchsorted(eots, pos, side='right') - 1
    assert (doc >= 0).all(), 'an epoch starts with EOT'
    return {'row': row.astype(np.int32), 'dpos': (pos - eots[doc]).astype(np.uint16),
            'n': np.bincount(doc, minlength=len(eots)).astype(np.uint16),
            'L': np.int64(len(tokens)), 'crc': np.int64(zlib.crc32(np.ascontiguousarray(tokens, dtype=np.int32)))}


def column_events(tokens, col, eot):
    """ (stream positions, rows) of an epoch from its shard; the shard must belong to these tokens """
    import zlib
    assert int(col['L']) == len(tokens) and \
        int(col['crc']) == zlib.crc32(np.ascontiguousarray(tokens, dtype=np.int32)), 'column shard of other tokens'
    eots = np.flatnonzero(np.asarray(tokens) == eot)
    return np.repeat(eots, col['n'].astype(np.int64)) + col['dpos'].astype(np.int64), col['row'].astype(np.int64)

def _serve_epochs(data, jobs, results):
    """ The body of the render worker: (seed, key, epoch) in, token array out. """
    while True:
        job = jobs.get()
        if job is None:
            return
        seed, key, epoch = job
        results.put(data.epoch_tokens(np.random.default_rng([seed, key + epoch]), epoch))

class _EpochWorker:
    """ One forked process that renders exposures while the GPU trains.

    A thread is not enough: rendering an exposure is ~0.2s of pure Python holding the GIL,
    and on the smallest model that is 46% of an iteration (measured on the 4090, see
    the project log (not in this repository)).  The child is forked, so it inherits the token caches by
    copy-on-write and nothing is pickled on the way in; only the finished int32 array
    (~6 MB per exposure at N=20K) comes back through the queue.  The child never touches
    CUDA, which is what makes forking after CUDA init safe.
    """

    def __init__(self, data):
        ctx = multiprocessing.get_context('fork')
        self.jobs = ctx.Queue()
        self.results = ctx.Queue()
        self.proc = ctx.Process(target=_serve_epochs,
                                args=(data, self.jobs, self.results), daemon=True)
        self.proc.start()
        self.pending = None

    def submit(self, seed, key, epoch):
        self.jobs.put((seed, key, epoch))
        self.pending = epoch

    def result(self):
        self.pending = None
        return self.results.get()

    def close(self):
        if self.proc is None:
            return
        try:
            if self.pending is not None:
                self.results.get(timeout=60)  # drain, so the child is not blocked on put
            self.jobs.put(None)
            self.proc.join(timeout=5)
        except Exception:
            pass
        if self.proc.is_alive():
            self.proc.terminate()
        self.proc = None

class BiosData:
    """ People, tokenizer and the token-id caches; shared by the loader and the estimator. """

    def __init__(self, data_dir, block_size=512, questions='questions'):
        self.dir = data_dir
        self.questions_name = questions
        self.people, self.meta = load_people(data_dir)
        self.tok = BPETokenizer.load(path_in(data_dir))
        self.block_size = block_size
        self.eot = self.tok.eot_id
        self.vocab_size = self.tok.vocab_size
        enc = lambda s: np.array(self.tok.encode_chunk(s), dtype=np.int32)
        # per person: the name, and each value with the sentence-final period glued on
        self.name_ids = [enc(' ' + p.name) for p in self.people]
        # вопросы на композицию (Фаза 3): предтокенизированы `data/bios/compose.py`.
        # Их нет у стендов Фаз 0-1, и тогда поток обязан остаться прежним побитово --
        # ветка ниже не трогает rng, пока вопросов нет.
        self.q_ids, self.q_off = None, None
        self.q_per_epoch = None
        # `questions` -- какой набор вопросов подмешивается в поток. Фазы 0-3 знают один,
        # `questions`; рука R3 Фазы 3b берёт `questions_ctx` -- те же пары с оракульным
        # контекстом, лежащие рядом в том же стенде. Имя по умолчанию оставляет поток
        # прежним побитово.
        binpath = os.path.join(data_dir, f'{questions}_ids.bin')
        offpath = os.path.join(data_dir, f'{questions}_off.npy')
        npzpath = os.path.join(data_dir, f'{questions}_ids.npz')
        if os.path.exists(binpath) and os.path.exists(offpath):
            # большой пул: держится на диске и читается через memmap -- 60 млн вопросов это
            # около 8 ГБ токенов, и класть их в RAM каждого прогона незачем
            self.q_off = np.load(offpath)
            self.q_ids = np.memmap(binpath, dtype=np.int32, mode='r')
        elif os.path.exists(npzpath):
            z = np.load(npzpath)
            self.q_ids, self.q_off = z['ids'], z['off']
        if self.q_off is not None:
            # мета набора лежит рядом под его именем; у исторического `questions` она
            # называется `compose_meta.json`, и это имя остаётся запасным вариантом
            meta_path = os.path.join(data_dir, f'{questions}_meta.json')
            if not os.path.exists(meta_path):
                meta_path = os.path.join(data_dir, 'compose_meta.json')
            if os.path.exists(meta_path):
                import json as _json
                self.q_per_epoch = _json.load(open(meta_path)).get('n_per_epoch')
            # без меты (старые стенды) эпоха берёт пул целиком -- прежнее поведение
            if not self.q_per_epoch:
                self.q_per_epoch = len(self.q_off) - 1
        self.value_ids = [{a: enc(' ' + p.values[a] + '.') for a in ATTRS}
                          for p in self.people]
        # per (attribute, template, opening, gender): the fixed pieces around the slots
        self.skeletons = {}
        for a in ATTRS:
            for t in range(N_TEMPLATES):
                for opening in (False, True):
                    for g in (0, 1):
                        self.skeletons[(a, t, opening, g)] = self._skeleton(a, t, opening, g)

    def _skeleton(self, attr, tidx, opening, gender):
        """ [(kind, ids), ...] with adjacent fixed pieces merged; VALUE already carries
        the period, so a pronoun sentence is two items and a name sentence four. """
        parts = sentence_skeleton(attr, tidx, opening, gender)
        assert parts[-1] == '.' and parts[-2] is VALUE_SLOT
        items, pending = [], []
        for part in parts[:-1]:
            if part is NAME_SLOT or part is VALUE_SLOT:
                if pending:
                    items.append((FIXED, np.array(self.tok.encode_chunk(''.join(pending)),
                                                  dtype=np.int32)))
                    pending = []
                items.append((NAME if part is NAME_SLOT else VALUE, None))
            else:
                pending.append(part)
        assert not pending, parts
        return items

    def bio_ids(self, person_index, plan):
        """ Token ids of one rendered biography (no EOT). """
        person = self.people[person_index]
        name = self.name_ids[person_index]
        values = self.value_ids[person_index]
        pieces = []
        for i, (attr, tidx) in enumerate(plan):
            for kind, ids in self.skeletons[(attr, tidx, i == 0, person.gender)]:
                pieces.append(name if kind == NAME else
                              values[attr] if kind == VALUE else ids)
        return np.concatenate(pieces)

    @property
    def n_questions(self):
        return 0 if self.q_off is None else len(self.q_off) - 1

    def question_ids(self, k):
        return self.q_ids[self.q_off[k]:self.q_off[k + 1]]

    def epoch_tokens(self, rng, epoch=0):
        """ One exposure of every biography and a SLICE of the question pool, shuffled together.

        Questions are shuffled together with biographies rather than appended: the model
        must not be able to tell "now comes the question block" from position alone.
        With no questions on disk this is the pre-phase-3 stream, token for token --
        `permutation(n)` and the per-biography `sample_plan` calls are unchanged.

        Срез, а не весь пул. Доля вопросов в токенах задана стендом (`n_per_epoch`), а пул
        может быть в тысячи раз больше: на N=20000 эпоха берёт 16 522 вопроса, а пул держит
        60 млн, так что за прогон каждый встречается около одного раза. Без среза пул был бы
        равен эпохе, и каждый вопрос повторялся бы 3643 раза -- именно на этом эталон выучил
        16 522 пары наизусть (100 % на обучающих против 21 % на отложенных, 17.09).

        Индекс -- `(epoch * n_per_epoch + i) mod pool`, без хранимой перестановки: пул
        сгенерирован в случайном порядке пар, поэтому последовательное чтение уже случайно.
        Когда пул равен эпохе, сдвиг кратен её размеру и срез тождествен прежнему -- поток
        остаётся побитово тем же, и на это есть тест.
        """
        n_bio = len(self.people)
        pool = self.n_questions
        n_q = min(self.q_per_epoch or 0, pool) if pool else 0
        start = (epoch * n_q) % pool if pool else 0
        order = rng.permutation(n_bio + n_q)
        pieces = []
        eot = np.array([self.eot], dtype=np.int32)
        for k in order:
            pieces.append(eot)
            k = int(k)
            if k < n_bio:
                pieces.append(self.bio_ids(k, sample_plan(rng)))
            else:
                pieces.append(self.question_ids((start + k - n_bio) % pool))
        return np.concatenate(pieces)

    def bio_text(self, person_index, plan):
        """ The same biography as text; used by the tests and for eyeballing. """
        from data.bios.generate import bio_parts
        return ''.join(bio_parts(self.people[person_index], plan))

class BiosStream:
    """ A deterministic, resumable stream of (block_size + 1)-token rows.

    State is (epoch, row_in_epoch): a resume regenerates the current epoch and skips the
    rows already consumed.  The handful of tokens carried over the epoch boundary before
    the checkpoint are lost on a resume, which is a few hundred tokens out of billions. """

    def __init__(self, data, seed, exposures, key=1000, first_epoch=0, first_row=0,
                 prefetch=True, carry_in=None, index=None, column_dir=None, ev_width=None):
        """ prefetch: True (a forked process on Linux, a thread elsewhere), 'process',
        'thread' or False.  Every variant produces the same stream, bit for bit.

        Step 4: with `index` (textindex.Index) the stream also yields the stage-1 events of every row (next_rows_ev):
        from the shards in `column_dir` when given (training: the shard must exist), else computed per epoch on the fly
        (the val set). """
        self.data = data
        self.index, self.column_dir = index, column_dir
        self.ev_width = ev_width or 3 * data.block_size + 256
        # events of the carried tail: positions relative to the carry's start, -1 = activated earlier in its document
        self.carry_ev = (np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64))
        if index is not None and carry_in is not None and len(carry_in):
            # a resume: the document part before the carry is not re-rendered -- its rows count from the carry on
            from textindex import doc_events
            c = np.concatenate([[data.eot], np.asarray(carry_in, dtype=np.int32)]) \
                if carry_in[0] != data.eot else np.asarray(carry_in, dtype=np.int32)
            p, r = doc_events(c, index.codes, index.eot, index.vocab)
            off = len(c) - len(carry_in)
            self.carry_ev = (p - off, r.astype(np.int64))
        self.seed = seed
        self.exposures = exposures
        self.key = key                 # rng namespace: train and val must not coincide
        self.epoch = first_epoch
        self.row = 0
        # Хвост токенов, перешедший в текущую эпоху от предыдущей. Эпоха нарезается на
        # строки из `carry_in + tokens(epoch)`, поэтому без него возобновление в эпохе > 0
        # режет ту же эпоху по другим границам: строки сдвигаются на длину хвоста и поток
        # перестаёт быть тем же. Измерено 18.09 после сбоя питания.
        self.carry = np.asarray(carry_in, dtype=np.int32) if carry_in is not None \
            else np.zeros(0, dtype=np.int32)
        self.carry_in = self.carry
        self._rows = None
        # The next exposure is rendered while the GPU is busy with the current one.  Only
        # epoch_tokens() runs in the worker -- it does not depend on the carry -- so the
        # stream is bit-for-bit the same however this is scheduled.
        if prefetch is True:
            prefetch = 'process' if sys.platform.startswith('linux') else 'thread'
        self.prefetch = prefetch or None
        self._worker = self._pool = self._pending = None
        if self.prefetch == 'process':
            try:
                self._worker = _EpochWorker(data)
            except (ValueError, OSError):   # no fork on this platform
                self.prefetch = 'thread'
        if self.prefetch == 'thread':
            self._pool = ThreadPoolExecutor(max_workers=1)
        self._load_epoch(first_epoch)
        if first_row:
            self.row = min(first_row, len(self._rows))

    def _epoch_tokens(self, epoch):
        if self._worker is not None:
            if self._worker.pending == epoch:
                return self._worker.result()
            if self._worker.pending is not None:
                self._worker.result()   # a seek: drop the epoch that was being rendered
        if self._pending is not None:
            pending_epoch, future = self._pending
            self._pending = None
            if pending_epoch == epoch:
                return future.result()
            future.cancel()
        return self.data.epoch_tokens(
            np.random.default_rng([self.seed, self.key + epoch]), epoch)

    def _load_epoch(self, epoch):
        self.epoch = epoch
        self.row = 0
        if epoch >= self.exposures:
            self._rows = np.zeros((0, self.data.block_size + 1), dtype=np.int32)
            return
        tokens = self._epoch_tokens(epoch)
        if epoch + 1 < self.exposures:
            nxt = epoch + 1
            if self._worker is not None:
                self._worker.submit(self.seed, self.key, nxt)
            elif self._pool is not None:
                self._pending = (nxt, self._pool.submit(
                    self.data.epoch_tokens,
                    np.random.default_rng([self.seed, self.key + nxt]), nxt))
        self.carry_in = self.carry
        stream = np.concatenate([self.carry, tokens])
        b = self.data.block_size
        n = max(0, (len(stream) - 1) // b)
        idx = np.arange(n)[:, None] * b + np.arange(b + 1)[None, :]
        self._rows = stream[idx]
        if self.index is not None:
            self._set_events(epoch, tokens, stream, n * b)
        self.carry = stream[n * b:]

    def _epoch_events(self, epoch, tokens):
        if self.column_dir:
            path = os.path.join(self.column_dir, f'e{epoch:05d}.npz')
            assert os.path.exists(path), f'no stage-1 column for epoch {epoch}: {path} (data/bios/index_column.py)'
            return column_events(tokens, np.load(path), self.data.eot)
        from textindex import doc_events
        p, r = doc_events(tokens, self.index.codes, self.index.eot, self.index.vocab)
        return p, r.astype(np.int64)

    def _set_events(self, epoch, tokens, stream, cut):
        """ events of `stream` = carry + tokens, in stream positions (-1: activated before the stream in its document) """
        p, r = self._epoch_events(epoch, tokens)
        nc = len(stream) - len(tokens)
        cp, cr = self.carry_ev
        pos = np.concatenate([cp, p + nc])
        row = np.concatenate([cr, r])
        sdoc = np.cumsum(stream == self.data.eot)
        doc = np.where(pos >= 0, sdoc[np.maximum(pos, 0)], 0)
        self._ev = (pos, row, doc, sdoc)
        # the carry of the next epoch: events from `cut` on, and the rows its document activated before `cut`
        lo = np.searchsorted(pos, cut)
        d0 = np.searchsorted(doc, sdoc[cut]) if stream[cut] != self.data.eot else lo
        self.carry_ev = (np.concatenate([np.full(lo - d0, -1), pos[lo:] - cut]),
                         np.concatenate([row[d0:lo], row[lo:]]))

    def _row_events(self, rows_idx):
        """ (len, E) rows (-1 padding) and positions (-1: carried from earlier in the row's first document) """
        pos, row, doc, sdoc = self._ev
        b, E = self.data.block_size, self.ev_width
        out_r = np.full((len(rows_idx), E), -1, dtype=np.int32)
        out_p = np.full((len(rows_idx), E), -1, dtype=np.int16)
        for k, r in enumerate(rows_idx):
            s = int(r) * b
            lo, hi = np.searchsorted(pos, s), np.searchsorted(pos, s + b)
            d0 = np.searchsorted(doc, sdoc[s]) if self._rows[r, 0] != self.data.eot else lo
            m = hi - d0
            assert m <= E, f'{m} events in a row > ev_width {E}'
            out_r[k, :m] = row[d0:hi]
            out_p[k, :lo - d0] = -1
            out_p[k, lo - d0:m] = pos[lo:hi] - s
        return out_r, out_p

    @property
    def rows_per_epoch(self):
        return len(self._rows)

    @property
    def exhausted(self):
        return self.epoch >= self.exposures

    def next_rows(self, n):
        """ n rows, or None once every exposure has been consumed.  A final partial batch
        is dropped rather than returned short, so that tokens per iteration stays exact;
        that costs at most batch_size rows at the very end of a run. """
        out = []
        got = 0
        while got < n:
            if self.exhausted:
                return None
            take = min(n - got, len(self._rows) - self.row)
            if take > 0:
                out.append(self._rows[self.row:self.row + take])
                self.row += take
                got += take
            if self.row >= len(self._rows):
                self._load_epoch(self.epoch + 1)
        return np.concatenate(out) if len(out) > 1 else out[0]

    def next_rows_ev(self, n):
        """ next_rows with the stage-1 events of each row: (rows, ev_row (n, E) int32, ev_pos (n, E) int16) """
        out, ev_r, ev_p = [], [], []
        got = 0
        while got < n:
            if self.exhausted:
                return None
            take = min(n - got, len(self._rows) - self.row)
            if take > 0:
                out.append(self._rows[self.row:self.row + take])
                er, ep = self._row_events(range(self.row, self.row + take))
                ev_r.append(er)
                ev_p.append(ep)
                self.row += take
                got += take
            if self.row >= len(self._rows):
                self._load_epoch(self.epoch + 1)
        cat = lambda xs: np.concatenate(xs) if len(xs) > 1 else xs[0]
        return cat(out), cat(ev_r), cat(ev_p)

    def state(self):
        return {'epoch': self.epoch, 'row': self.row,
                'carry': np.asarray(self.carry_in, dtype=np.int32).tolist()}

    def close(self):
        if self._pool is not None:
            self._pool.shutdown(wait=False)
            self._pool = None
        if self._worker is not None:
            self._worker.close()
            self._worker = None

def fixed_rows_ev(data, seed, n_rows, index, key=999, max_exposures=1000):
    """ fixed_rows with the stage-1 events (computed on the fly; the val set has no shards) """
    stream = BiosStream(data, seed, exposures=max_exposures, key=key, prefetch=False, index=index)
    got = stream.next_rows_ev(n_rows)
    assert got is not None and len(got[0]) == n_rows
    return got


def fixed_rows(data, seed, n_rows, key=999, max_exposures=1000):
    """ A fixed set of rows for the val loss: the same people, rendered with a generator
    nothing else uses, so the val set is identical in every run and at every eval.  On a
    small N one exposure is shorter than the val set, hence several. """
    stream = BiosStream(data, seed, exposures=max_exposures, key=key, prefetch=False)
    rows = stream.next_rows(n_rows)
    assert rows is not None and len(rows) == n_rows, \
        f"cannot build a val set of {n_rows} rows from bioS(N={len(data.people)})"
    return rows
