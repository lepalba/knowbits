"""
Greedy extraction (owner 16.10): the second measure of 4b and the repaired decoding of PopQA. The answers of the std arms began with a new
line -- 3 to 90 % empty by seed -- so the first new token may not be blank: every token without a visible character (new lines, spaces) and
EOT is masked at the FIRST step only; then greedy up to `max_new` tokens, the answer cut at the first new line or EOT. A hit -- eval/popqa.hit
(SQuAD-normalized label or alias contained in the normalized answer, the PopQA standard).

The model enters as `f(x) -> logits` on a (B, T) long tensor on the CPU (the caller moves it and computes the memory's events).
"""

from __future__ import annotations

import numpy as np
import torch

MAX_NEW = 16


def blank_ids(tok):
    """ ids of tokens with no visible character, and EOT """
    return sorted({i for i, v in enumerate(tok.vocab) if not v.strip()} | {tok.eot_id})


@torch.no_grad()
def generate(f, prompts, tok, max_new=MAX_NEW, batch_size=64, banned_first=None):
    """ prompts -- lists of token ids (with the leading EOT the caller wants); -> answers (strings): greedy, the first token never blank,
    cut at the first new line / EOT """
    ban = torch.tensor(blank_ids(tok) if banned_first is None else banned_first, dtype=torch.long)
    out = [None] * len(prompts)
    by_len = {}
    for i, p in enumerate(prompts):
        by_len.setdefault(len(p), []).append(i)
    for _, idx in sorted(by_len.items()):
        for s in range(0, len(idx), batch_size):
            ch = idx[s:s + batch_size]
            x = torch.tensor([list(prompts[i]) for i in ch], dtype=torch.long)
            w = x.shape[1]
            for t in range(max_new):
                last = f(x)[:, -1, :len(tok.vocab)].float().cpu()      # the model's padded vocabulary -- never a token beyond the tokenizer's
                if t == 0:
                    last[:, ban] = float('-inf')
                x = torch.cat([x, last.argmax(-1, keepdim=True)], 1)
            for i, row in zip(ch, x[:, w:].tolist()):
                out[i] = tok.decode(row).split('<|endoftext|>')[0].split('\n')[0]
    return out


def extract(f, tok, queries, prompt_of, answers_of, max_new=MAX_NEW, batch_size=64):
    """ greedy extraction over queries: prompt_of(x) -> token ids; answers_of(x) -> the label and aliases of X's value(s).
    -> {'n', 'acc', 'empty', 'examples'} """
    from eval.popqa import hit
    if not queries:
        return {'n': 0, 'acc': float('nan'), 'empty': float('nan'), 'examples': []}
    gen = generate(f, [prompt_of(x) for x in queries], tok, max_new, batch_size)
    hits = [hit(g, answers_of(x)) for g, x in zip(gen, queries)]
    return {'n': len(queries), 'acc': float(np.mean(hits)), 'empty': float(np.mean([not g.strip() for g in gen])),
            'examples': [{'answer': g, 'gold': list(answers_of(x))[:3], 'hit': bool(h)} for g, x, h in list(zip(gen, queries, hits))[:5]]}
