"""Tensor-level controls for input re-injection, local gain and scaled updates."""

import math
from collections.abc import Callable

import torch
from torch import Tensor, nn
from torch.nn import functional as F


def p2_input(
    state: Tensor,
    encoded: Tensor,
    injection: nn.Module,
    *,
    kappa: float = 1.0,
    kappa_in: float | None = None,
    kappa_decay: float | None = None,
) -> Tensor:
    """Apply the LoopedLM-P2 gate before the recurrent layers.

    The two multipliers default to the common kappa. The supplied module owns
    input_adapter, dt_bias and A_log, so fine-tuning can update all three.
    """
    incoming = kappa if kappa_in is None else kappa_in
    decay = kappa if kappa_decay is None else kappa_decay
    if any(not math.isfinite(value) or value < 0 for value in (incoming, decay)):
        raise ValueError("Re-injection multipliers must be nonnegative and finite")
    if incoming == decay == 0:
        return state
    dt = F.softplus(injection.dt_bias.float())
    result = state
    if decay:
        # Preserve both low-precision rounding points of the original gate.
        step = (dt * decay).to(state.dtype)
        rate = injection.A_log.float().exp().to(state.dtype)
        factor = (-(step.float() * rate.float())).exp().to(state.dtype)
        result = result * factor
    if incoming:
        update = injection.input_adapter(encoded)
        result = result + (dt * incoming).to(state.dtype) * update
    return result


def gaussian_kick(state: Tensor, generator: torch.Generator) -> Tensor:
    """Draw independent Gaussian noise at every position with 5% relative RMS norm."""
    if state.ndim != 3 or not state.is_floating_point() or state.size(-1) == 0:
        raise ValueError("Expected floating-point [batch, time, hidden] states")
    noise = torch.randn(state.shape, generator=generator, device=state.device, dtype=torch.float32)
    norm = state.float().norm(dim=-1, keepdim=True).clamp_min(1e-6)
    return (noise * (0.05 * norm / math.sqrt(state.size(-1)))).to(state.dtype)


def p2_gain(
    loop_one: Tensor,
    next_step: Callable[[Tensor], Tensor],
    answer_start: int,
    *,
    generator: torch.Generator,
) -> Tensor:
    """Loop 1→2 gain for one unpadded question with fixed input and answer prefix.

    answer_start indexes the first answer token. next_step includes re-injection
    and the recurrent block. Reuse the generator across questions in dataset order.
    """
    if loop_one.ndim != 3 or loop_one.size(0) != 1 or not 0 < answer_start < loop_one.size(1):
        raise ValueError("Supply one unpadded sequence with a nonempty prompt and answer")
    baseline = next_step(loop_one)
    if baseline.shape != loop_one.shape:
        raise ValueError("A recurrent step must preserve the state shape")
    kick = gaussian_kick(loop_one, generator)
    perturbed = next_step(loop_one + kick)
    # The original diagnostic also perturbed loop 2 for a separate 2→5 probe.
    # Consume its draw to keep the next question's 1→2 noise identical.
    gaussian_kick(baseline.detach(), generator)
    prediction = slice(answer_start - 1, -1)
    diff = perturbed[0, prediction].float() - baseline[0, prediction].float()
    scale = kick[0, prediction].float().norm(dim=-1).clamp_min(1e-8)
    return (diff.norm(dim=-1) / scale).mean()


@torch.no_grad()
def scaled_state_dict(original: nn.Module, unlearned: nn.Module, alpha: float) -> dict[str, Tensor]:
    """Build a fresh state dict using FP32 arithmetic on corresponding floating tensors.

    Cast back to the original dtype. Preserve original nonfloating buffers and
    exact parameter ties. Neither endpoint is modified or shares output storage.
    """
    if not math.isfinite(alpha):
        raise ValueError("alpha must be finite")
    start = original.state_dict(keep_vars=True)
    end = unlearned.state_dict(keep_vars=True)
    if start.keys() != end.keys():
        raise ValueError("The two models must have identical state keys")
    seen_start, seen_end, result = {}, {}, {}
    for name, a in start.items():
        b = end[name]
        if a.shape != b.shape or a.device != b.device or a.dtype != b.dtype:
            raise ValueError(f"Shape, dtype or device mismatch at {name}")
        first = seen_start.setdefault(id(a), name)
        if seen_end.setdefault(id(b), name) != first:
            raise ValueError(f"Inconsistent parameter or buffer tying at {name}")
        if first != name:
            result[name] = result[first]
        elif a.is_floating_point():
            result[name] = (a.float() + alpha * (b.float() - a.float())).to(a.dtype)
        else:
            result[name] = a.detach().clone()
    return result
