"""
A miniature version of train.py: a few dozen iterations on bioS(200) with a toy model,
the bit estimator, and a checkpoint round trip.  Covers the pieces train.py glues
together, on CPU, in a few seconds.
"""

import torch

from data.bios.loader import BiosStream, fixed_rows
from eval.knowbits import BitsEvaluator, add_ratios, format_report
from flops import flops_per_token, param_counts
from model import GPT, GPTConfig

def test_a_short_run_learns_and_survives_a_checkpoint(bios_data, tmp_path):
    torch.manual_seed(0)
    args = dict(n_layer=2, n_head=2, n_embd=64, block_size=bios_data.block_size,
                vocab_size=bios_data.vocab_size, bias=False, dropout=0.0)
    model = GPT(GPTConfig(**args))
    opt = model.configure_optimizers(0.1, 1e-3, (0.9, 0.99), 'cpu')
    stream = BiosStream(bios_data, seed=1, exposures=50, prefetch=False)

    losses = []
    for _ in range(40):
        rows = torch.from_numpy(stream.next_rows(8).astype('int64'))
        x, y = rows[:, :-1].contiguous(), rows[:, 1:].contiguous()
        _, loss = model(x, y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        losses.append(loss.item())
    assert all(l == l and abs(l) < 1e4 for l in losses)       # finite throughout
    assert sum(losses[-5:]) < sum(losses[:5])                  # and going down

    val = torch.from_numpy(fixed_rows(bios_data, seed=1, n_rows=4).astype('int64'))
    model.eval()
    with torch.no_grad():
        _, val_loss = model(val[:, :-1].contiguous(), val[:, 1:].contiguous())
    assert torch.isfinite(val_loss)

    ev = BitsEvaluator(bios_data, subsample=16)
    rep = add_ratios(ev.evaluate(model), param_counts(model))
    assert rep['bits_total'] >= 0.0
    assert 0.0 <= rep['fraction_of_target'] <= 1.0
    assert 0.0 <= rep['acc_all'] <= 1.0
    assert rep['R_total'] == rep['bits_dataset'] / rep['params']['total']
    assert isinstance(format_report(rep), str)
    assert flops_per_token(model) > 0

    path = tmp_path / 'ckpt.pt'
    torch.save({'model': model.state_dict(), 'model_args': args}, path)
    loaded = torch.load(path, weights_only=False)
    restored = GPT(GPTConfig(**loaded['model_args']))
    restored.load_state_dict(loaded['model'])
    restored.eval()
    with torch.no_grad():
        assert torch.equal(model(val[:, :-1])[0], restored(val[:, :-1])[0])
