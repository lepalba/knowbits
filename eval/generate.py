"""
Greedy decoding shared by every generative metric in the project.

It lives apart from any one phase because the trap it works around is not specific to iGSM:
**nanoGPT has no attention mask**, so anything used to pad a short prompt up to the width of
a batch is attended to as if it were part of the prompt, and it shifts every learned position
embedding as well.  Measured on the phase-2 calibration checkpoint, the same 200 problems:

    padded batches of 32, unsorted       16.2%
    padded batches of 32, length-sorted  55.0%
    equal-length batches / unbatched     87.5%

The first of those closed the gate of a whole phase for three hours.  So: batches contain
prompts of *identical* length and nothing is ever padded, which is exactly equivalent to
running one prompt at a time and still batches well (4000 iGSM problems spread over ~450
distinct lengths).

Phase 3 evaluates chain-of-thought answers to questions about two people, and that metric is
generative too -- it imports this function rather than writing its own loop, and
`tests/test_generate.py` is the equivalence test it inherits.
"""

from __future__ import annotations

import torch


@torch.no_grad()
def greedy(model, prompts, tok, max_new, device, batch_size=32, loop_iters=None):
    """ Greedy continuation of each prompt until EOT or the budget runs out.

    Batches contain prompts of *identical* length, so nothing is ever padded.  That is not
    an optimisation detail -- it is the difference between a right and a wrong number.
    nanoGPT is causal-only and has no attention mask, so any padding is attended to as if it
    were part of the problem, and it also shifts every learned position embedding.  Measured
    on the phase-2 calibration checkpoint, the same 200 in-distribution problems:

        padded batches of 32, unsorted      16.2%   (what closed the phase-2 gate at 04:20)
        padded batches of 32, length-sorted 55.0%   (a few tokens of padding still wreck it)
        equal-length batches / unbatched    87.5%

    Grouping by exact length still batches well -- 4000 problems spread over ~450 distinct
    lengths -- and is exactly equivalent to running one prompt at a time.  tests/test_igsm.py
    pins that equivalence.
    """
    groups = {}
    for i, p in enumerate(prompts):
        groups.setdefault(len(p), []).append(i)
    out, cut = [None] * len(prompts), [False] * len(prompts)
    block = model.config.block_size
    for width, idxs in sorted(groups.items()):
        # never let the continuation push the problem statement out of the context window:
        # the model reads x[:, -block:], so at prompt + budget > block the first tokens of
        # the problem silently stop being visible and the "wrong answers" that follow are
        # amputations, not mistakes. On OOD op=13 (prompts up to ~500 tokens) the old
        # set-wide budget of 1.25*max(n_tokens) did exactly that.
        budget = min(max_new, max(1, block - width))
        for i in range(0, len(idxs), batch_size):
            chunk = idxs[i:i + batch_size]
            x = torch.tensor([prompts[j] for j in chunk], dtype=torch.long, device=device)
            alive = torch.ones(len(chunk), dtype=torch.bool, device=device)
            for _ in range(budget):
                logits, _ = model(x[:, -block:], None, loop_iters=loop_iters)
                nxt = logits[:, -1].argmax(-1)
                nxt = torch.where(alive, nxt, torch.full_like(nxt, tok.eot_id))
                x = torch.cat([x, nxt[:, None]], 1)
                alive &= nxt != tok.eot_id
                if not alive.any():
                    break
            still = alive.tolist()
            for k, (j, row) in enumerate(zip(chunk, x.tolist())):
                out[j] = row[width:]
                cut[j] = still[k]          # never emitted EOT: the budget ran out
    return out, cut



