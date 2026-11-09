"""
Full definition of a GPT Language Model, all of it in this single file.
References:
1) the official GPT-2 TensorFlow implementation released by OpenAI:
https://github.com/openai/gpt-2/blob/master/src/model.py
2) huggingface/transformers PyTorch implementation:
https://github.com/huggingface/transformers/blob/main/src/transformers/models/gpt2/modeling_gpt2.py
"""

import math
import inspect
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.utils.checkpoint
from torch.nn import functional as F

import activations
from memory import make_memory, memory_layers

class LayerNorm(nn.Module):
    """ LayerNorm but with an optional bias. PyTorch doesn't support simply bias=False """

    def __init__(self, ndim, bias):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(ndim))
        self.bias = nn.Parameter(torch.zeros(ndim)) if bias else None

    def forward(self, input):
        return F.layer_norm(input, self.weight.shape, self.weight, self.bias, 1e-5)

class CausalSelfAttention(nn.Module):

    def __init__(self, config):
        super().__init__()
        assert config.n_embd % config.n_head == 0
        # key, query, value projections for all heads, but in a batch
        self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd, bias=config.bias)
        # output projection
        self.c_proj = nn.Linear(config.n_embd, config.n_embd, bias=config.bias)
        # regularization
        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)
        self.n_head = config.n_head
        self.n_embd = config.n_embd
        self.dropout = config.dropout
        # flash attention make GPU go brrrrr but support is only in PyTorch >= 2.0
        self.flash = hasattr(torch.nn.functional, 'scaled_dot_product_attention')
        if not self.flash:
            print("WARNING: using slow attention. Flash Attention requires PyTorch >= 2.0")
            # causal mask to ensure that attention is only applied to the left in the input sequence
            self.register_buffer("bias", torch.tril(torch.ones(config.block_size, config.block_size))
                                        .view(1, 1, config.block_size, config.block_size))

    def forward(self, x):
        B, T, C = x.size() # batch size, sequence length, embedding dimensionality (n_embd)

        # calculate query, key, values for all heads in batch and move head forward to be the batch dim
        q, k, v  = self.c_attn(x).split(self.n_embd, dim=2)
        k = k.view(B, T, self.n_head, C // self.n_head).transpose(1, 2) # (B, nh, T, hs)
        q = q.view(B, T, self.n_head, C // self.n_head).transpose(1, 2) # (B, nh, T, hs)
        v = v.view(B, T, self.n_head, C // self.n_head).transpose(1, 2) # (B, nh, T, hs)

        # causal self-attention; Self-attend: (B, nh, T, hs) x (B, nh, hs, T) -> (B, nh, T, T)
        if self.flash:
            # efficient attention using Flash Attention CUDA kernels
            y = torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=None, dropout_p=self.dropout if self.training else 0, is_causal=True)
        else:
            # manual implementation of attention
            att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(k.size(-1)))
            att = att.masked_fill(self.bias[:,:,:T,:T] == 0, float('-inf'))
            att = F.softmax(att, dim=-1)
            att = self.attn_dropout(att)
            y = att @ v # (B, nh, T, T) x (B, nh, T, hs) -> (B, nh, T, hs)
        y = y.transpose(1, 2).contiguous().view(B, T, C) # re-assemble all head outputs side by side

        # output projection
        y = self.resid_dropout(self.c_proj(y))
        return y

class MLP(nn.Module):
    """ nanoGPT's MLP, with the activation chosen by config.act (activations/, DESIGN §4).

    At act='gelu' this is byte-for-byte the upstream module -- same submodule order, same
    width 4d, same attribute name -- so the dense baseline stays bit-identical
    (tests/test_dense_equiv.py).  Any other activation narrows the hidden width to h' so
    that the MLP plus the activation costs what a GELU MLP at 4d costs.
    """

    def __init__(self, config):
        super().__init__()
        act = getattr(config, 'act', 'gelu')
        hidden = 4 * config.n_embd if act == 'gelu' else \
            activations.mlp_hidden(config.n_embd, act, config.bias)
        self.c_fc    = nn.Linear(config.n_embd, hidden, bias=config.bias)
        self.gelu    = activations.make(act, hidden)
        self.c_proj  = nn.Linear(hidden, config.n_embd, bias=config.bias)
        self.dropout = nn.Dropout(config.dropout)
        self.act_kind, self.hidden = act, hidden

    def forward(self, x):
        x = self.c_fc(x)
        x = self.gelu(x)
        x = self.c_proj(x)
        x = self.dropout(x)
        return x

class MoE(nn.Module):
    """ arm MoE-512 (owner 28.10, experiment MOE-38): the MLP of a block replaced by E experts (each the block's MLP), a top-1 router and the
    load-balance loss of Switch (E · Σ_i f_i · P_i: f -- the share of tokens routed to i, P -- the mean router probability of i), dropless
    (no capacity limit: every token is served by its expert). The output is p_top · expert_top(x).

    Expert 0 is built where the dense MLP is built, so it takes the same random draws; the router is a plain parameter filled afterwards
    from its own generator (GPT.__init__), so it takes none -- at E = 1 the arm is the dense model bit for bit (softmax of one logit is
    exactly 1, and the single-expert path keeps the shapes). The balance loss and the routing statistics of the last forward are kept on
    the module (`aux`, `stats`); the training loop adds aux to the loss. """

    def __init__(self, config):
        super().__init__()
        self.E = int(config.moe_experts)
        self.shared_on = bool(getattr(config, 'moe_shared', False))
        self.routed_off = bool(getattr(config, 'moe_routed_off', False))
        if self.shared_on:                               # MOE-38, arm "shared expert" (owner 30.10): a FFN every token passes, built where the
            self.shared = MLP(config)                    # dense MLP is built (the same random draws); the routed experts take no draws of the
            with torch.random.fork_rng(devices=[]):      # backbone -- filled afterwards from their own generator (GPT.__init__), so with the
                self.experts = nn.ModuleList([MLP(config) for _ in range(self.E)])     # routed experts off the arm is the dense model bit for bit
            for m in self.experts.modules():
                m._own_init = True
        else:
            self.experts = nn.ModuleList([MLP(config) for _ in range(self.E)])
        self.router = nn.Parameter(torch.empty(config.n_embd, self.E))
        if self.E == 1:                                  # one expert: nothing to route (softmax of one logit is 1); no gradient, so the
            self.router.requires_grad_(False)            # router stays out of the optimizer and the clip -- the dense arm bit for bit
        if self.routed_off:                              # test only (owner 30.10): the routed experts off -- the shared expert alone
            assert self.shared_on, 'moe_routed_off needs moe_shared'
            self.router.requires_grad_(False)
            for p_ in self.experts.parameters():
                p_.requires_grad_(False)
        self.aux, self.stats = None, None

    def forward(self, x, router_x=None, record=True):
        """ router_x (MOE-38, arm "router before the injection", owner 30.10): the input of the router instead of x; record False -- a
        forward that leaves aux and stats as they are (the memory-free shadow of that arm) """
        B, T, C = x.shape
        if not record:
            keep = (self.aux, self.stats)
            try:
                return self.forward(x, router_x)
            finally:
                self.aux, self.stats = keep
        if self.routed_off:
            self.aux = torch.zeros((), device=x.device)
            self.stats = (torch.zeros(self.E, device=x.device), torch.zeros((), device=x.device))
            return self.shared(x)
        r = x if router_x is None else router_x
        logits = r.reshape(-1, C) @ self.router.to(x.dtype)
        probs = F.softmax(logits.float(), dim=-1)
        p, idx = probs.max(-1)
        n = idx.numel()
        counts = torch.bincount(idx, minlength=self.E).float()
        self.aux = self.E * ((counts / n) * probs.mean(0)).sum()
        with torch.no_grad():
            ent = -(probs * probs.clamp_min(1e-12).log()).sum(-1).mean()
            self.stats = (counts.detach(), ent.detach())
        if self.E == 1:
            return self.experts[0](x) * p.reshape(B, T, 1)
        h = x.reshape(-1, C)
        if self.shared_on:
            return self._routed(h, idx, p, n, C).reshape(B, T, C) + self.shared(x)
        return self._routed(h, idx, p, n, C).reshape(B, T, C)

    def _routed(self, h, idx, p, n, C):
        out = None
        for e in range(self.E):
            sel = (idx == e).nonzero(as_tuple=True)[0]
            if sel.numel() == 0:
                continue
            y = self.experts[e](h[sel]) * p[sel, None]
            if out is None:
                out = torch.zeros(n, C, dtype=y.dtype, device=y.device)
            out.index_copy_(0, sel, y.to(out.dtype))
        return out


class Block(nn.Module):
    """ nanoGPT's block, plus one addition for the looped arms of phase 2 (docs/PHASE3.md).

    A looped model runs the *same* blocks several times, so attention and MLP weights are
    shared across iterations by construction.  Only the LayerNorms are not: each iteration
    gets its own pair, which is what recurrent-depth models do and costs 2*n_embd per block
    per extra iteration.  They are built only when `loop_iters > 1`, and LayerNorm holds no
    random initialisation, so a model with the loop off is constructed exactly as upstream --
    same modules, same RNG draws, same state_dict keys (tests/test_dense_equiv.py).
    """

    def __init__(self, config):
        super().__init__()
        self.ln_1 = LayerNorm(config.n_embd, bias=config.bias)
        self.attn = CausalSelfAttention(config)
        self.ln_2 = LayerNorm(config.n_embd, bias=config.bias)
        self.mlp = MoE(config) if getattr(config, 'moe_experts', 0) else MLP(config)
        extra = max(0, getattr(config, 'loop_iters', 1) - 1)
        # LoopLM shares the norms too (REVISION_2909 section 2): nothing per iteration.
        if getattr(config, 'loop_style', 'rdepth') == 'looplm':
            extra = 0
        if extra:
            self.ln_loop = nn.ModuleList(
                nn.ModuleList([LayerNorm(config.n_embd, bias=config.bias),
                               LayerNorm(config.n_embd, bias=config.bias)])
                for _ in range(extra))

    def forward(self, x, k=0, router_h=None):
        """ `k` is the loop iteration.  Past the iterations the model was built with, the
        last LayerNorm set is reused -- that is what lets a model trained at 3 iterations be
        evaluated at 4 without inventing parameters it never trained. """
        if k == 0 or not hasattr(self, 'ln_loop'):
            ln_1, ln_2 = self.ln_1, self.ln_2
        else:
            ln_1, ln_2 = self.ln_loop[min(k, len(self.ln_loop)) - 1]
        if router_h is not None and isinstance(self.mlp, MoE):
            # MOE-38, arm 1 (owner 30.10): the router's logits take the VALUE of this layer's state as it would be without the memory's
            # injection -- a shadow of the residual that skipped the injection runs through the block without gradient -- and the
            # router's GRADIENT into the backbone flows through the residual itself, as in the MoE arm (straight-through:
            # value ln_2(shadow), derivative of ln_2(x)); the experts read the residual. With alpha == 0 the shadow is the residual and the
            # arm is the MoE arm bit for bit (tests/test_train_p4.py). -> (x, the shadow after the block)
            with torch.no_grad():
                s_ = router_h + self.attn(ln_1(router_h))
                rs = ln_2(s_)
            x = x + self.attn(ln_1(x))
            xn = ln_2(x)
            x = x + self.mlp(xn, router_x=rs + (xn - xn.detach()))
            with torch.no_grad():
                s_ = s_ + self.mlp(rs, record=False)
            return x, s_
        x = x + self.attn(ln_1(x))
        x = x + self.mlp(ln_2(x))
        return x

@dataclass
class GPTConfig:
    block_size: int = 1024
    vocab_size: int = 50304 # GPT-2 vocab_size of 50257, padded up to nearest multiple of 64 for efficiency
    n_layer: int = 12
    n_head: int = 12
    n_embd: int = 768
    dropout: float = 0.0
    bias: bool = True # True: bias in Linears and LayerNorms, like GPT-2. False: a bit better and faster
    # Engram-lite (memory.py, docs/DESIGN.md section 3). memory=False is the dense baseline
    # and must stay bit-identical to upstream nanoGPT: nothing below is even constructed.
    memory: bool = False
    mem_params: int = 0            # parameter budget for the tables; sizes derived from it
    mem_dim: int = 64              # width of a table row
    mem_heads: int = 4             # hash heads per n-gram
    mem_ngrams: tuple = (2, 3)     # suffix n-gram lengths used as keys
    mem_layers: tuple = ()         # block numbers to attach to; () -> [2], or [2, L//2] deep
    mem_seed: int = 1234           # fixes the hash, saved with the checkpoint
    mem_pad_id: int = 0            # left padding for the first positions (EOT)
    mem_lr_mult: float = 5.0       # the tables learn faster than the backbone (Engram)
    mem_conv: bool = True          # False: W_V = 0 and no conv (REVISION_2909 section 4.1)
    mem_ref: bool = False          # Engram reference points (01.10): N(0,1) rows, sign·sqrt gate
    mem_key: str = 'ngram'         # 'name': oracle key of R6' -- the last name in the document
    mem_name_count: int = 0        # size of the name buffer for mem_key='name'
    mem_kind: str = 'hash'         # 'latent': step 3, key-value memory with a latent query
    mem_index_rows: int = 0        # step 4 (docs/INDEX.md): rows of the index memory = admitted keys
    mem_index_read: str = 'att'    # step 4: 'att' -- I-att, softmax over the candidates; 'sum' -- I-sum
    mem_index_max: bool = False    # step 4, I-att-max (section 1.4): only maximal active entity n-grams are candidates
    mem_index_recency: bool = False  # step 4, I-att-max-rec (section 1.5): learned bias by the age of the candidate's key
    mem_key_rule: str = 'r0'       # step 6 (docs/KEYS.md): 'r0' -- token n-gram keys (step 4); 'r1' -- word n-gram keys (wordkeys.py)
    mem_index_codes: int = 0       # step 6: admitted codes when several codes share a row (the alias table); 0 -- one code per row
    mem_wk_tuples: int = 0         # step 6, r1: token tuples in the lexicon (buffer sizes)
    mem_wk_words: int = 0          # step 6, r1: words in the lexicon (W of the code packing)
    mem_wk_hashed: bool = False    # phase 4a, r1: hashed n-gram codes (wordkeys.hash_code) -- a lexicon of millions of words
    mem_bus: bool = False          # phase 4a: the table behind the bus (memory_bus.py) -- rows come in per micro-batch
    mem_init_std: float = 1.0      # phase 4a: rows ~ N(0, std^2) (0.02 there; 1 -- bioS, steps 4-6)
    mem_window: int = 0            # phase 4a (owner 11.10): candidates within a causal window of W tokens after activation (0: none)
    lmem_slots: int = 2048         # latent memory (docs/STEP3.md section 1): N slots
    lmem_dk: int = 64              # key width
    lmem_dv: int = 128             # value width
    lmem_topk: int = 4             # slots read per position
    lmem_tau: float = 0.05         # M4 (mem_kind='fixedkey'): initial softmax temperature
    lmem_frozen_addr: bool = False # M5: W_q (the pre-check matrix) and τ without gradient
    # trainable pointwise activation (activations/, docs/DESIGN.md section 4).
    # 'gelu' is the baseline and keeps model.py bit-identical to upstream nanoGPT.
    act: str = 'gelu'
    # MoE (owner 28.10, MOE-38): E experts with a top-1 router in place of every MLP; 0 -- the dense MLP (upstream)
    moe_experts: int = 0
    moe_router_std: float = 0.02
    moe_seed: int = 4242
    # MOE-38, the two arms of 30.10 (owner): the blocks (0-based) whose router reads the residual before the memory's injection; a shared
    # expert beside the routed ones; the routed experts off (test only)
    moe_router_pre: tuple = ()
    moe_shared: bool = False
    # phase 5a (owner 07.11): activation checkpointing by block -- each block's activations recomputed in the backward (training only)
    act_ckpt: bool = False
    moe_routed_off: bool = False
    # looped depth (docs/PHASE3.md): the same blocks run `loop_iters` times with
    # the input injected before every pass. 1 is the ordinary model, bit-identical
    # to upstream nanoGPT.
    loop_iters: int = 1
    # Which loop iterations read the memory (docs/PHASE3.md, arms C and D). False is arm C:
    # the table is read once, on the first pass, because its address is the token n-gram and
    # re-reading it returns the very same vector. True is arm D: the same lookup on every
    # pass, with its own gate and conv per iteration, so the model can decide *when* to trust
    # the memory. At loop_iters=1 the two are the same model, bit for bit.
    mem_reread: bool = False
    # Phase 3.5 (docs/PHASE35.md section 2.1): the pass (0-based) on which a once-read memory is
    # read. 0 is every arm before it. Arm C′ reads at mem_pass=2 with mem_layers=(0,), where
    # block number 0 means "before the first block of that pass" -- the injection BEFORE the
    # third pass, after the per-pass loss of the second one has been taken.
    mem_pass: int = 0
    # Where a looped model is supervised (docs/REVISION_2909.md, section 2). 'last' is the
    # phase-3 arm: one lm_head after the final pass. 'mean' is LoopLM (Ouro, Stage I at
    # p(t) = 1/T): the shared ln_f + lm_head read the state after EVERY pass, the loss is
    # the mean of the per-pass losses, and the gradient runs through all passes. At one
    # iteration the two are the same model, bit for bit.
    loop_loss: str = 'last'
    # What a pass looks like (REVISION_2909, audit of 29.09). 'rdepth' is the phase-3 loop,
    # recurrent-depth in the style of Geiping: h_0 = 0, the input embedding injected before
    # every pass, a LayerNorm pair per iteration. 'looplm' is Ouro's LoopLM: h_0 = emb, the
    # stack applied T times with nothing added and nothing per iteration -- the only unshared
    # parameters are emb, lm_head and ln_f. At one iteration both are the ordinary model.
    loop_style: str = 'rdepth'

class GPT(nn.Module):

    def __init__(self, config):
        super().__init__()
        assert config.vocab_size is not None
        assert config.block_size is not None
        assert config.loop_style in ('rdepth', 'looplm'), config.loop_style
        assert config.loop_loss in ('last', 'mean'), config.loop_loss
        self.config = config

        self.transformer = nn.ModuleDict(dict(
            wte = nn.Embedding(config.vocab_size, config.n_embd),
            wpe = nn.Embedding(config.block_size, config.n_embd),
            drop = nn.Dropout(config.dropout),
            h = nn.ModuleList([Block(config) for _ in range(config.n_layer)]),
            ln_f = LayerNorm(config.n_embd, bias=config.bias),
        ))
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        # with weight tying when using torch.compile() some warnings get generated:
        # "UserWarning: functional_call was passed multiple values for tied weights.
        # This behavior is deprecated and will be an error in future versions"
        # not 100% sure what this is, so far seems to be harmless. TODO investigate
        self.transformer.wte.weight = self.lm_head.weight # https://paperswithcode.com/method/weight-tying

        # init all weights
        self.apply(self._init_weights)
        # apply special scaled init to the residual projections, per GPT-2 paper
        own = {id(p_) for m in self.modules() if getattr(m, '_own_init', False) for p_ in m.parameters(recurse=False)}
        for pn, p in self.named_parameters():
            if pn.endswith('c_proj.weight') and id(p) not in own:      # the routed experts of the shared-expert arm: their own generator below
                torch.nn.init.normal_(p, mean=0.0, std=0.02/math.sqrt(2 * config.n_layer))

        # The memory is built last, after the backbone is fully initialised, and seeds its
        # own weights: otherwise its constructor would consume RNG that the backbone's
        # apply(_init_weights) is about to use, and a run with memory would start from
        # different backbone weights than the dense baseline (tests/test_memory.py).
        self.memory = make_memory(config) if config.memory else None
        if getattr(config, 'moe_experts', 0):             # the routers last, from their own generator (MoE: E = 1 is the dense model)
            g = torch.Generator().manual_seed(int(config.moe_seed))
            for b in self.transformer.h:
                with torch.no_grad():
                    b.mlp.router.copy_(torch.randn(b.mlp.router.shape, generator=g) * config.moe_router_std)
            if getattr(config, 'moe_shared', False):      # the routed experts of the shared-expert arm, as _init_weights + the c_proj rule
                g2 = torch.Generator().manual_seed(int(config.moe_seed) + 1)
                with torch.no_grad():
                    for b in self.transformer.h:
                        for pn, p in b.mlp.experts.named_parameters():
                            if p.dim() == 2:
                                std = 0.02 / math.sqrt(2 * config.n_layer) if pn.endswith('c_proj.weight') else 0.02
                                p.copy_(torch.randn(p.shape, generator=g2) * std)
                            else:
                                p.zero_()
        self.mem_layers = memory_layers(config) if config.memory else ()

        # report number of parameters
        print("number of parameters: %.2fM" % (self.get_num_params()/1e6,))

    def get_num_params(self, non_embedding=True):
        """
        Return the number of parameters in the model.
        For non-embedding count (default), the position embeddings get subtracted.
        The token embeddings would too, except due to the parameter sharing these
        params are actually used as weights in the final layer, so we include them.
        """
        n_params = sum(p.numel() for p in self.parameters())
        if non_embedding:
            n_params -= self.transformer.wpe.weight.numel()
        return n_params

    def _init_weights(self, module):
        if getattr(module, '_own_init', False):          # the routed experts of the shared-expert arm (GPT.__init__)
            return
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None, loop_iters=None, return_iter_losses=False, mem_events=None):
        """ With `return_iter_losses` (and targets) a third value comes back: the detached
        per-pass losses L_1..L_T, a tensor of shape (T,), for the log. It is only filled in
        where the per-pass losses are computed anyway, i.e. with loop_loss='mean'; with
        'last' only the final pass is supervised and the tensor holds just L_T. `mem_events` -- step 4: the
        precomputed stage-1 events of the batch (ev_row, ev_pos) for the index memory; None computes them from idx. """
        device = idx.device
        b, t = idx.size()
        assert t <= self.config.block_size, f"Cannot forward sequence of length {t}, block size is only {self.config.block_size}"
        pos = torch.arange(0, t, dtype=torch.long, device=device) # shape (t)

        # forward the GPT model itself
        tok_emb = self.transformer.wte(idx) # token embeddings of shape (b, t, n_embd)
        pos_emb = self.transformer.wpe(pos) # position embeddings of shape (t, n_embd)
        e = self.transformer.drop(tok_emb + pos_emb)
        # h_{k+1} = core(h_k + e), starting from h_0 = 0: at one iteration this is exactly
        # core(e), i.e. the ordinary model, and the input injection keeps the state from
        # drifting away from the tokens over the later passes (recurrent-depth / looped
        # transformers do the same). Without it a looped model forgets what it is reading.
        n_iter = loop_iters or self.config.loop_iters
        every_pass = targets is not None and self.config.loop_loss == 'mean' and n_iter > 1
        iter_losses = []
        inject = self.config.loop_style == 'rdepth'
        x = torch.zeros_like(e) if inject else e
        mem_pass = self.config.mem_pass
        for k in range(n_iter):
            if inject:
                x = x + e
            pre = getattr(self.config, 'moe_router_pre', ())   # MOE-38: blocks whose router reads the memory-free shadow of the residual
            shadow = None
            if self.memory is not None and k == mem_pass and 0 in self.mem_layers:
                shadow = x if pre else None
                x = self.memory(x, idx, k) if mem_events is None else self.memory(x, idx, k, mem_events)
            for i, block in enumerate(self.transformer.h):
                if shadow is not None and i in pre:
                    x, shadow = block(x, k, router_h=shadow)
                elif getattr(self.config, 'act_ckpt', False) and self.training and torch.is_grad_enabled():
                    x = torch.utils.checkpoint.checkpoint(block, x, k, use_reentrant=False)      # phase 5a: recomputed in the backward
                    shadow = None
                else:
                    x = block(x, k)
                    shadow = None
                reads = k == mem_pass or self.config.mem_reread
                if self.memory is not None and reads and (i + 1) in self.mem_layers:
                    shadow = x if pre else None
                    x = self.memory(x, idx, k) if mem_events is None else self.memory(x, idx, k, mem_events)
            if every_pass and k < n_iter - 1:
                logits_k = self.lm_head(self.transformer.ln_f(x))
                iter_losses.append(F.cross_entropy(logits_k.view(-1, logits_k.size(-1)),
                                                   targets.view(-1), ignore_index=-1))
        x = self.transformer.ln_f(x)

        if targets is not None:
            # if we are given some desired targets also calculate the loss
            logits = self.lm_head(x)
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=-1)
            if every_pass:
                iter_losses.append(loss)
                loss = torch.stack(iter_losses).mean()
            if return_iter_losses:
                per_pass = torch.stack(iter_losses) if every_pass else loss.reshape(1)
                return logits, loss, per_pass.detach()
        else:
            # inference-time mini-optimization: only forward the lm_head on the very last position
            logits = self.lm_head(x[:, [-1], :]) # note: using list [-1] to preserve the time dim
            loss = None

        return logits, loss

    def crop_block_size(self, block_size):
        # model surgery to decrease the block size if necessary
        # e.g. we may load the GPT2 pretrained model checkpoint (block size 1024)
        # but want to use a smaller block size for some smaller, simpler model
        assert block_size <= self.config.block_size
        self.config.block_size = block_size
        self.transformer.wpe.weight = nn.Parameter(self.transformer.wpe.weight[:block_size])
        for block in self.transformer.h:
            if hasattr(block.attn, 'bias'):
                block.attn.bias = block.attn.bias[:,:,:block_size,:block_size]

    @classmethod
    def from_pretrained(cls, model_type, override_args=None):
        assert model_type in {'gpt2', 'gpt2-medium', 'gpt2-large', 'gpt2-xl'}
        override_args = override_args or {} # default to empty dict
        # only dropout can be overridden see more notes below
        assert all(k == 'dropout' for k in override_args)
        from transformers import GPT2LMHeadModel
        print("loading weights from pretrained gpt: %s" % model_type)

        # n_layer, n_head and n_embd are determined from model_type
        config_args = {
            'gpt2':         dict(n_layer=12, n_head=12, n_embd=768),  # 124M params
            'gpt2-medium':  dict(n_layer=24, n_head=16, n_embd=1024), # 350M params
            'gpt2-large':   dict(n_layer=36, n_head=20, n_embd=1280), # 774M params
            'gpt2-xl':      dict(n_layer=48, n_head=25, n_embd=1600), # 1558M params
        }[model_type]
        print("forcing vocab_size=50257, block_size=1024, bias=True")
        config_args['vocab_size'] = 50257 # always 50257 for GPT model checkpoints
        config_args['block_size'] = 1024 # always 1024 for GPT model checkpoints
        config_args['bias'] = True # always True for GPT model checkpoints
        # we can override the dropout rate, if desired
        if 'dropout' in override_args:
            print(f"overriding dropout rate to {override_args['dropout']}")
            config_args['dropout'] = override_args['dropout']
        # create a from-scratch initialized minGPT model
        config = GPTConfig(**config_args)
        model = GPT(config)
        sd = model.state_dict()
        sd_keys = sd.keys()
        sd_keys = [k for k in sd_keys if not k.endswith('.attn.bias')] # discard this mask / buffer, not a param

        # init a huggingface/transformers model
        model_hf = GPT2LMHeadModel.from_pretrained(model_type)
        sd_hf = model_hf.state_dict()

        # copy while ensuring all of the parameters are aligned and match in names and shapes
        sd_keys_hf = sd_hf.keys()
        sd_keys_hf = [k for k in sd_keys_hf if not k.endswith('.attn.masked_bias')] # ignore these, just a buffer
        sd_keys_hf = [k for k in sd_keys_hf if not k.endswith('.attn.bias')] # same, just the mask (buffer)
        transposed = ['attn.c_attn.weight', 'attn.c_proj.weight', 'mlp.c_fc.weight', 'mlp.c_proj.weight']
        # basically the openai checkpoints use a "Conv1D" module, but we only want to use a vanilla Linear
        # this means that we have to transpose these weights when we import them
        assert len(sd_keys_hf) == len(sd_keys), f"mismatched keys: {len(sd_keys_hf)} != {len(sd_keys)}"
        for k in sd_keys_hf:
            if any(k.endswith(w) for w in transposed):
                # special treatment for the Conv1D weights we need to transpose
                assert sd_hf[k].shape[::-1] == sd[k].shape
                with torch.no_grad():
                    sd[k].copy_(sd_hf[k].t())
            else:
                # vanilla copy over the other parameters
                assert sd_hf[k].shape == sd[k].shape
                with torch.no_grad():
                    sd[k].copy_(sd_hf[k])

        return model

    def configure_optimizers(self, weight_decay, learning_rate, betas, device_type):
        # start with all of the candidate parameters
        param_dict = {pn: p for pn, p in self.named_parameters()}
        # filter out those that do not require grad
        param_dict = {pn: p for pn, p in param_dict.items() if p.requires_grad}
        # create optim groups. Any parameters that is 2D will be weight decayed, otherwise no.
        # i.e. all weight tensors in matmuls + embeddings decay, all biases and layernorms don't.
        # the memory tables are their own group: Adam with lr x mem_lr_mult and no weight
        # decay, as in Engram. Their gradients are sparse, so decaying them would shrink
        # every row that was not addressed this step.
        #
        # ИСТОРИЯ, важная для чтения старых чисел: с Фазы 1 и до 19.09 множитель не
        # действовал. Он записывался в `lr`, а цикл train.py присваивает lr всем группам
        # подряд на каждой итерации и затирал его -- то есть таблицы во всех прогонах с
        # памятью (вся Фаза 1, калибровки и сетка Фазы 3) учились с lr backbone. Найдено
        # 18.09, починено 19.09 после закрытия Фазы 3: множитель живёт теперь в `lr_mult`,
        # который цикл не трогает, а умножает. Числа прогонов до 19.09 и после в одну
        # таблицу не складываются.
        # the activation's own parameters never decay either, whatever their shape: they are
        # the *shape* of a nonlinearity, not a weight matrix, and pulling them toward zero
        # pulls every variant back toward a degenerate activation -- which would make the
        # phase-2 comparison a comparison of how fast each form is flattened
        # (docs/DESIGN.md section 4 leaves this open; decided 14.09).
        table_ids = set()
        if self.memory is not None:
            table_ids = {id(p) for p in self.memory.table_parameters()}
        act_ids = {id(p) for b in self.transformer.h for m in (b.mlp.experts if hasattr(b.mlp, 'experts') else [b.mlp])
                   for p in m.gelu.parameters()}
        skip = table_ids | act_ids
        decay_params = [p for n, p in param_dict.items() if p.dim() >= 2 and id(p) not in skip]
        nodecay_params = [p for n, p in param_dict.items()
                          if (p.dim() < 2 or id(p) in act_ids) and id(p) not in table_ids]
        # `lr_mult` is what survives the schedule. The training loop rewrites `lr` on every
        # iteration, so a multiplier baked into `lr` here lives exactly until the first step
        # -- which is what happened to mem_lr_mult from phase 1 until 19.09. The loop now
        # reads this factor instead: lr * group['lr_mult'] (train.py).
        optim_groups = [
            {'params': decay_params, 'weight_decay': weight_decay, 'lr_mult': 1.0},
            {'params': nodecay_params, 'weight_decay': 0.0, 'lr_mult': 1.0}
        ]
        if table_ids:
            tables = [p for p in param_dict.values() if id(p) in table_ids]
            optim_groups.append({'params': tables, 'weight_decay': 0.0,
                                 'lr': learning_rate * self.config.mem_lr_mult,
                                 'lr_mult': float(self.config.mem_lr_mult)})
            print(f"memory tables: {sum(p.numel() for p in tables):,} parameters, "
                  f"lr x{self.config.mem_lr_mult}, no weight decay")
        num_decay_params = sum(p.numel() for p in decay_params)
        num_nodecay_params = sum(p.numel() for p in nodecay_params)
        print(f"num decayed parameter tensors: {len(decay_params)}, with {num_decay_params:,} parameters")
        print(f"num non-decayed parameter tensors: {len(nodecay_params)}, with {num_nodecay_params:,} parameters")
        # Create AdamW optimizer and use the fused version if it is available
        fused_available = 'fused' in inspect.signature(torch.optim.AdamW).parameters
        use_fused = fused_available and device_type == 'cuda'
        extra_args = dict(fused=True) if use_fused else dict()
        optimizer = torch.optim.AdamW(optim_groups, lr=learning_rate, betas=betas, **extra_args)
        print(f"using fused AdamW: {use_fused}")

        return optimizer

    def estimate_mfu(self, fwdbwd_per_iter, dt):
        """ estimate model flops utilization (MFU) in units of A100 bfloat16 peak FLOPS """
        # first estimate the number of flops we do per iteration.
        # see PaLM paper Appendix B as ref: https://arxiv.org/abs/2204.02311
        N = self.get_num_params()
        cfg = self.config
        L, H, Q, T = cfg.n_layer, cfg.n_head, cfg.n_embd//cfg.n_head, cfg.block_size
        flops_per_token = 6*N + 12*L*H*Q*T
        flops_per_fwdbwd = flops_per_token * T
        flops_per_iter = flops_per_fwdbwd * fwdbwd_per_iter
        # express our flops throughput as ratio of A100 bfloat16 peak flops
        flops_achieved = flops_per_iter * (1.0/dt) # per second
        flops_promised = 312e12 # A100 GPU bfloat16 peak flops is 312 TFLOPS
        mfu = flops_achieved / flops_promised
        return mfu

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None):
        """
        Take a conditioning sequence of indices idx (LongTensor of shape (b,t)) and complete
        the sequence max_new_tokens times, feeding the predictions back into the model each time.
        Most likely you'll want to make sure to be in model.eval() mode of operation for this.
        """
        for _ in range(max_new_tokens):
            # if the sequence context is growing too long we must crop it at block_size
            idx_cond = idx if idx.size(1) <= self.config.block_size else idx[:, -self.config.block_size:]
            # forward the model to get the logits for the index in the sequence
            logits, _ = self(idx_cond)
            # pluck the logits at the final step and scale by desired temperature
            logits = logits[:, -1, :] / temperature
            # optionally crop the logits to only the top k options
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = -float('Inf')
            # apply softmax to convert logits to (normalized) probabilities
            probs = F.softmax(logits, dim=-1)
            # sample from the distribution
            idx_next = torch.multinomial(probs, num_samples=1)
            # append sampled index to the running sequence and continue
            idx = torch.cat((idx, idx_next), dim=1)

        return idx
