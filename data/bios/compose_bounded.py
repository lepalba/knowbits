"""
Фаза 3.5, обвязка сборки стендов: `compose.py` без изменений, но с ограниченным кэшем строк
токенизатора.

`BPETokenizer.encode_chunk` запоминает каждую закодированную строку целиком. Вопрос пула --
строка уникальная, поэтому кэш растёт с пулом: на N80000_s1 (пул 66M) ~3.4 ГБ RSS на 1 ГБ
записанного пула, т.е. пул 160K (132M вопросов) не помещается в 62 ГБ ОЗУ. Кэш -- чистая
мемоизация: здесь он просто очищается каждые CAP строк, и ids побитово те же
(tests/test_compose_bounded.py). Ни генератор, ни токенизатор, ни compose.py не меняются.

    python data/bios/compose_bounded.py <аргументы compose.py>
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from data.bios import compose, tokenizer   # noqa: E402

CAP = 1_000_000
_encode_chunk = tokenizer.BPETokenizer.encode_chunk


def encode_chunk(self, chunk):
    if len(self._chunk_cache) >= CAP:
        self._chunk_cache.clear()
    return _encode_chunk(self, chunk)


tokenizer.BPETokenizer.encode_chunk = encode_chunk

if __name__ == '__main__':
    sys.exit(compose.main())
