""" eval/kappa_real.py (phase 4b, section 3): a model that knows every fact scores κ-real 1, a uniform one 0, an anti-model −1 """
import torch

from eval.kappa_real import continuation_logprob, kappa_real, sample_pairs

V = 32
FACT = {1: [10, 11], 2: [12], 3: [13, 14], 4: [10, 15]}       # entity -> value tokens
VALUES = {1: ['a'], 2: ['b'], 3: ['c'], 4: ['d', 'a']}


def prompt_of(e):
    return [0, 20 + e]


def oracle(sign=1.0):
    """ next-token logits: after the question token 20 + e the value tokens of e are likely (sign -1: unlikely) """
    def f(x):
        B, T = x.shape
        out = torch.zeros(B, T, V)
        for b in range(B):
            e, k = None, 0
            for t in range(T):
                v = int(x[b, t])
                if v >= 20:
                    e, k = v - 20, 0
                elif e is not None and k < len(FACT[e]) and v == FACT[e][k]:
                    k += 1
                if e is not None and k < len(FACT[e]):
                    out[b, t, FACT[e][k]] = 5.0 * sign
        return out
    return f


def test_pairs_respect_multivalued():
    pairs = sample_pairs([1, 2, 3, 4], VALUES, 200, seed=3)
    assert len(pairs) == 200
    assert all(x != y and VALUES[y][0] not in VALUES[x] for x, y in pairs)
    assert (1, 4) not in pairs or VALUES[4][0] not in VALUES[1]
    assert (4, 1) not in pairs                                  # 'a' is among the values of 4
    assert sample_pairs([1, 2, 3, 4], VALUES, 50, seed=3) == pairs[:50]


def test_kappa_oracle_uniform_anti():
    pairs = sample_pairs([1, 2, 3, 4], VALUES, 100, seed=1)
    val = lambda e: FACT[e]                                     # noqa: E731
    assert kappa_real(oracle(), pairs, prompt_of, val)['kappa'] == 1.0
    u = kappa_real(lambda x: torch.zeros(*x.shape, V), [(1, 2), (2, 3)], prompt_of, lambda e: [10])
    assert u['kappa'] == 0.0 and u['ties'] == 2
    assert kappa_real(oracle(-1.0), pairs, prompt_of, val)['kappa'] == -1.0


def test_continuation_logprob_matches_manual():
    torch.manual_seed(0)
    W = torch.randn(V, V)
    f = lambda x: W[x]                                          # noqa: E731  (bigram model)
    lp = continuation_logprob(f, [[0, 21], [0, 22, 23]], [[10, 11], [12]], batch_size=1)
    ls = torch.log_softmax(W, -1)
    assert abs(lp[0] - float(ls[21, 10] + ls[10, 11])) < 1e-5 and abs(lp[1] - float(ls[23, 12])) < 1e-5
    assert continuation_logprob(f, [[0, 21], [0, 22, 23]], [[10, 11], [12]], batch_size=8) == lp


def test_mean_per_token_record():
    # a value of 2 tokens vs 1 token: the sum prefers the short one, the mean per token may not
    f = lambda x: torch.zeros(*x.shape, V)                      # noqa: E731  (uniform: every token log(1/V))
    vals = {1: [10, 11], 2: [12]}
    r = kappa_real(f, [(1, 2)], prompt_of, lambda e: vals[e])
    assert r['kappa'] == -1.0 and r['kappa_mean'] == 0.0 and r['disagree'] == 1


# ---------------------------------------------------------------- κ-real@k (owner 16.10)

from eval.kappa_real import kappa_real_k, sample_queries, value_pool          # noqa: E402

V2 = 200
VAL_OF = {e: f'v{e % 40}' for e in range(50)}                               # 50 entities, 40 values (10 values held by two entities)
TOK_OF = {f'v{i}': [100 + i] for i in range(40)}


def oracle_k(sign=1.0):
    def f(x):
        out = torch.zeros(*x.shape, V2)
        for b in range(x.shape[0]):
            for t in range(x.shape[1]):
                v = int(x[b, t])
                if 20 <= v < 70:
                    out[b, t, TOK_OF[VAL_OF[v - 20]][0]] = 5.0 * sign
        return out
    return f


def _k(f, k=8, ents=range(50), own=None):
    pool, freq = value_pool(VAL_OF)
    qs = sample_queries(list(ents), {e: [VAL_OF[e]] for e in ents}, 30, seed=1)
    return kappa_real_k(f, qs, lambda e: [0, 20 + e], lambda v: TOK_OF[v], VAL_OF.get, own or (lambda e: [VAL_OF[e]]), pool, freq, k=k)


def test_kappa_k_oracle_uniform_anti():
    r = _k(oracle_k())
    assert r['kappa'] == 1.0 and r['n'] == 30 and r['chance'] == 1 / 8 and r['rank_median'] == 1 and r['cands_min'] == 8
    u = _k(lambda x: torch.zeros(*x.shape, V2))
    assert abs(u['acc'] - 1 / 8) < 1e-12 and abs(u['kappa']) < 1e-12 and u['ties'] == 30          # all tie: 1/8 each
    a = _k(oracle_k(-1.0))
    assert a['acc'] == 0.0 and abs(a['kappa'] - (-(1 / 8) / (1 - 1 / 8))) < 1e-12 and a['rank_median'] == 8


def test_kappa_k_distractors_exclude_own_and_are_distinct():
    seen = []

    def f(x):
        seen.extend(x.tolist())
        return torch.zeros(*x.shape, V2)
    own = lambda e: [VAL_OF[e], VAL_OF[(e + 1) % 50]]                         # noqa: E731  a second value of X -- never a distractor
    r = _k(f, k=64, own=own)                                                 # the pool (40) is shorter than k: 38 distractors + X's
    assert r['cands_min'] == 39 and abs(r['chance'] - 1 / 39) < 1e-12
    by_q = {}
    for row in seen:
        e = row[1] - 20
        by_q.setdefault(e, []).append(row[2])
    assert len(by_q) == 30
    for e, vs in by_q.items():
        assert len(vs) == len(set(vs)) == 39                                  # distinct candidates
        banned = {TOK_OF[v][0] for v in own(e)}
        assert vs.count(TOK_OF[VAL_OF[e]][0]) == 1 and not banned & set(v for v in vs if v != TOK_OF[VAL_OF[e]][0])


def test_sample_queries_deterministic_without_replacement():
    vals = {e: [VAL_OF[e]] for e in range(50)}
    q = sample_queries(range(50), vals, 20, seed=1)
    assert len(q) == len(set(q)) == 20 and q == sample_queries(range(50), vals, 20, seed=1) and q == sorted(q)
    assert sample_queries(range(5), vals, 20) == [0, 1, 2, 3, 4]


# ---------------------------------------------------------------- greedy extraction (owner 16.10)

class _Tok:
    eot_id = 0
    vocab = ['<|endoftext|>', '\n', ' ', ' Paris', ' London', '.', ' Rome']

    def decode(self, ids):
        return ''.join(self.vocab[i] for i in ids)


def test_greedy_first_token_never_blank_and_cut_at_newline():
    from eval import greedy
    tok = _Tok()
    assert greedy.blank_ids(tok) == [0, 1, 2]

    def f(x):                      # always prefers '\n', then ' Paris' (step 0 only differs by the mask), then '.'
        out = torch.zeros(*x.shape, 7)
        out[..., 1] = 9.0
        out[..., 3] = 5.0
        out[..., 5] = 1.0
        return out
    assert greedy.generate(f, [[0, 6]], tok, max_new=4) == [' Paris']       # ' Paris', then '\n' -- cut there
    r = greedy.extract(f, tok, ['q'], lambda q: [0, 6], lambda q: ['paris'], max_new=4)
    assert r['acc'] == 1.0 and r['empty'] == 0.0
    assert greedy.extract(f, tok, ['q'], lambda q: [0, 6], lambda q: ['rome'], max_new=4)['acc'] == 0.0
