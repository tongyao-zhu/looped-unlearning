"""Numerical checks for the intervention kernels with synthetic CPU tensors."""

import math

import pytest

torch = pytest.importorskip("torch")
from torch import nn
from torch.nn import functional as F

from loop_unlearning.interventions import gaussian_kick, p2_gain, p2_input, scaled_state_dict


class Gate(nn.Module):
    def __init__(self):
        super().__init__()
        self.dt_bias = nn.Parameter(torch.tensor([-0.7, 0.5]))
        self.A_log = nn.Parameter(torch.tensor([0.3, -1.0]))
        self.input_adapter = nn.Linear(2, 2, bias=False)
        with torch.no_grad():
            self.input_adapter.weight.copy_(torch.eye(2))


def test_p2_joint_decoupled_and_gradients():
    gate = Gate()
    z = torch.tensor([[[2.0, 3.0]]], requires_grad=True)
    e = torch.tensor([[[1.0, -1.0]]], requires_grad=True)
    dt = F.softplus(gate.dt_bias)
    decay = dt * gate.A_log.exp()
    assert p2_input(z, e, gate, kappa=0) is z
    for incoming, history in [(1, 1), (2, 2), (1, 2), (2, 1), (1, 0), (0, 1)]:
        actual = p2_input(z, e, gate, kappa_in=incoming, kappa_decay=history)
        expected = z * (-history * decay).exp() + incoming * dt * e
        torch.testing.assert_close(actual, expected)
    y = p2_input(z, e, gate, kappa=2)
    torch.testing.assert_close(y, p2_input(z, e, gate, kappa_in=2, kappa_decay=2))
    y.sum().backward()
    for value in [z, e, *gate.parameters()]:
        assert value.grad is not None and value.grad.abs().sum() > 0
    with pytest.raises(ValueError):
        p2_input(z, e, gate, kappa=-1)


def test_perturbation_scale_and_stream():
    state = torch.tensor([[[1.0, 0.0], [2.0, 2.0], [0.0, 0.0]]], dtype=torch.bfloat16)
    gen = torch.Generator().manual_seed(0)
    ref = torch.Generator().manual_seed(0)
    draws = torch.randn(state.shape, generator=ref)
    std = torch.tensor([1.0, math.sqrt(8), 1e-6]) * 0.05 / math.sqrt(2)
    noise = gaussian_kick(state, gen)
    assert noise.dtype == state.dtype
    assert torch.equal(noise, (draws * std[:, None]).bfloat16())
    p2_gain(state, lambda x: x, 1, generator=gen)
    for _ in range(2):
        torch.randn(state.shape, generator=ref)
    assert torch.equal(gen.get_state(), ref.get_state())


def test_gain_kicks_prompt_but_scores_only_answer_predictions():
    state = torch.ones(1, 6, 3, requires_grad=True)
    multipliers = torch.tensor([90, 80, 1, 2, 6, 100.0]).reshape(1, 6, 1)
    calls = []

    def advance(x):
        calls.append(x)
        return x * multipliers

    gain = p2_gain(state, advance, answer_start=3, generator=torch.Generator().manual_seed(7))
    # Tokens at indices 3, 4 and 5 are predicted at 2, 3 and 4.
    assert gain.item() == pytest.approx(3, abs=1e-5)
    assert (calls[0] - calls[1]).abs().sum(-1).gt(0).all()
    gain.backward()
    assert state.grad.isfinite().all()


class Tied(nn.Module):
    def __init__(self, value, tie=True):
        super().__init__()
        self.embedding = nn.Embedding(3, 2)
        self.head = nn.Linear(2, 3, bias=False)
        if tie:
            self.head.weight = self.embedding.weight
        self.register_buffer("index", torch.tensor(value, dtype=torch.long))
        with torch.no_grad():
            self.embedding.weight.fill_(value)


@pytest.mark.parametrize("alpha", [0, 0.5, 1, 2.5])
def test_scaling_preserves_ties_and_endpoints(alpha):
    before, after = Tied(1).bfloat16(), Tied(3).bfloat16()
    out = scaled_state_dict(before, after, alpha)
    assert out["embedding.weight"] is out["head.weight"]
    assert torch.all(out["embedding.weight"] == 1 + 2 * alpha)
    assert out["embedding.weight"].dtype == torch.bfloat16
    assert out["index"].item() == 1
    out["embedding.weight"].zero_()
    out["index"].zero_()
    assert before.index.item() == 1 and after.index.item() == 3
    assert (before.embedding.weight == 1).all() and (after.embedding.weight == 3).all()


def test_reject_mismatched_ties():
    with pytest.raises(ValueError, match="tying"):
        scaled_state_dict(Tied(1), Tied(3, tie=False), 2)
