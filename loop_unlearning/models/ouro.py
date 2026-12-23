"""Ouro's fixed readouts, exit distribution and decoder-only interventions."""

from __future__ import annotations

from contextlib import contextmanager
from copy import deepcopy

import torch
from torch import Tensor, nn

DEPTH = 4


def _exit_probabilities(gates: list[Tensor], *, fp32: bool) -> Tensor:
    """Use the training or native evaluation dtype. The final exit takes all remaining mass."""
    dtype = torch.float32 if fp32 else gates[0].dtype
    survivor = torch.ones_like(gates[0], dtype=dtype)
    mass = []
    for gate in gates[:-1]:
        p = gate.to(dtype).sigmoid()
        mass.append(p * survivor)
        survivor = survivor * (1 - p)
    return torch.cat([*mass, survivor], dim=-1)


def untie_ouro(model: nn.Module, copies=(0, 1, 2, 3)) -> nn.Module:
    """Allocate independent decoder stacks in-place, before building the optimizer.

    Use (0, 0, 1, 1) to share within each pair. The embedding, final norm,
    gate and output head stay shared. Call readouts() for the copy-aware pass.
    """
    copies = list(copies)
    if len(copies) != DEPTH or any(type(i) is not int or not 0 <= i < DEPTH for i in copies):
        raise ValueError("Supply four decoder copy indices starting at zero.")
    count = max(copies) + 1
    if count < 2 or sorted(set(copies)) != list(range(count)):
        raise ValueError("Use two or more consecutive decoder copy indices starting at zero.")
    cfg = model.config
    if getattr(cfg, "lu_untied_copies", None):
        raise ValueError("This model already has multiple decoder stacks.")
    decoder = model.model
    n = len(decoder.layers)
    if n != cfg.num_hidden_layers or decoder.total_ut_steps != DEPTH:
        raise ValueError("Expected a standard four-pass Ouro checkpoint.")
    stacks = list(decoder.layers)
    for _ in range(1, count):
        stacks.extend(deepcopy(decoder.layers))
    decoder.layers = nn.ModuleList(stacks)
    # These fields also preserve the layout when using HF save_pretrained().
    cfg.lu_untied_copies = copies
    cfg.lu_untied_n_layers = n
    cfg.num_hidden_layers = count * n
    if getattr(cfg, "layer_types", None) is not None:
        cfg.layer_types = list(cfg.layer_types) * count
    _stacks(model)
    return model


def _stacks(model):
    layers = model.model.layers
    cfg = model.config
    copies = getattr(cfg, "lu_untied_copies", None)
    n = getattr(cfg, "lu_untied_n_layers", None)
    if copies is None and n is None:
        return [layers] * DEPTH
    if (
        not copies
        or len(copies) != DEPTH
        or any(type(i) is not int or not 0 <= i < DEPTH for i in copies)
        or sorted(set(copies)) != list(range(max(copies) + 1))
        or type(n) is not int
        or n <= 0
        or len(layers) != n * (max(copies) + 1)
        or cfg.num_hidden_layers != len(layers)
    ):
        raise ValueError("Inconsistent decoder copy metadata.")
    kinds = getattr(cfg, "layer_types", None)
    if kinds is not None and (
        len(kinds) != len(layers) or list(kinds) != list(kinds[:n]) * (max(copies) + 1)
    ):
        raise ValueError("All decoder copies must have matching layer_types.")
    return [layers[i * n : (i + 1) * n] for i in copies]


class _SelectLayer(nn.Module):
    """Route the native decoder call without reimplementing masking or RoPE."""

    def __init__(self, stacks, index, patches):
        super().__init__()
        self.blocks = tuple(stack[index] for stack in stacks)
        self.attention_type = self.blocks[0].attention_type
        self.patches = patches if index == 0 else {}

    def forward(self, hidden, *args, **kwargs):
        step = kwargs["current_ut"]  # zero-based, equal to the preceding physical depth
        if step in self.patches:
            patch = self.patches[step]
            if (patch.shape, patch.device, patch.dtype) != (
                hidden.shape,
                hidden.device,
                hidden.dtype,
            ):
                raise ValueError(
                    "Patched state must match the incoming hidden state's shape, dtype and device."
                )
            hidden = patch
        return self.blocks[step](hidden, *args, **kwargs)


@contextmanager
def _execution(model, depth, stacks=None, patches=None):
    decoder = model.model
    previous = decoder.total_ut_steps
    if previous != DEPTH:
        raise ValueError("This adapter expects Ouro with four passes.")
    layers = decoder.layers
    try:
        decoder.total_ut_steps = depth
        if stacks is None and getattr(model.config, "lu_untied_copies", None):
            stacks = _stacks(model)
        if stacks is not None:
            n = len(stacks[0])
            if any(len(stack) != n for stack in stacks):
                raise ValueError("All decoder stacks must have the same number of layers.")
            decoder.layers = nn.ModuleList(_SelectLayer(stacks, i, patches or {}) for i in range(n))
        yield decoder
    finally:
        decoder.total_ut_steps = previous
        if decoder.layers is not layers:
            decoder.layers = layers


def _run(model, ids, mask, depth, **kwargs):
    with _execution(model, depth, **kwargs) as decoder:
        _, states, gates = decoder(input_ids=ids, attention_mask=mask, use_cache=False)
    if len(states) != depth or len(gates) != depth:
        raise ValueError("Unexpected Ouro return value. Check the model revision.")
    return states, gates


def _states(model, ids, mask, depths):
    states, _ = _run(model, ids, mask, max(depths))
    return {k: states[k - 1] for k in depths}


def _logits_and_gates(model, ids, mask, depths):
    states, gates = _run(model, ids, mask, DEPTH)
    return {k: model.lm_head(states[k - 1]) for k in depths}, _exit_probabilities(gates, fp32=True)


def _with_mix(model, ids, mask, depths, *, legacy=False, train_gate=False):
    states, gates = _run(model, ids, mask, DEPTH)
    weights = _exit_probabilities(gates, fp32=legacy)
    if not train_gate:
        weights = weights.detach()
    outputs = {}
    mix = None
    for i, state in enumerate(states):
        logits = model.lm_head(state)
        if i + 1 in depths:
            outputs[i + 1] = logits
        term = logits * weights[..., i : i + 1].to(state.dtype if legacy else logits.dtype)
        mix = term if mix is None else mix + term
    outputs["mix"] = mix
    return {k: outputs[k] for k in depths}


def ouro_training_mix(model, input_ids, attention_mask, *, train_gate=False, fp32_pdf=True):
    """Choose mixture arithmetic and gate-gradient policy independently during unlearning."""
    result = _with_mix(
        model, input_ids, attention_mask, ("mix",), legacy=fp32_pdf, train_gate=train_gate
    )
    return result["mix"]


@torch.no_grad()
def ouro_substitute(original, updated, input_ids, attention_mask, pattern, *, patches=None):
    """Read all prefixes of a decoder substitution, e.g. 'OOOU'.

    The original model supplies every non-decoder parameter. A patch keyed by
    k replaces the state entering loop k+1 and leaves the loop-k logits intact.
    Both models must be in evaluation mode. Use one forward at a time.
    """
    if original.training or updated.training:
        raise ValueError("Call eval() on both models for decoder substitutions.")
    if not isinstance(pattern, str) or not 1 <= len(pattern) <= DEPTH or set(pattern) - {"O", "U"}:
        raise ValueError("Use a string of one to four O/U choices.")
    if patches and any(type(k) is not int or not 1 <= k < len(pattern) for k in patches):
        raise ValueError("Patch keys must identify a loop followed by another loop.")
    sources = {"O": _stacks(original), "U": _stacks(updated)}
    stacks = [sources[choice][i] for i, choice in enumerate(pattern)]
    states, _ = _run(
        original, input_ids, attention_mask, len(pattern), stacks=stacks, patches=patches
    )
    return {k: original.lm_head(h) for k, h in enumerate(states, 1)}
