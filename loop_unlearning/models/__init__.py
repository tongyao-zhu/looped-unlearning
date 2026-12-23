"""Differentiable, one-based physical readouts on a shared token prefix."""

from __future__ import annotations

from pathlib import Path

import torch
from torch import Tensor, nn

from . import ouro
from .dory import dory_author_swap, dory_substitute
from .ouro import ouro_substitute, ouro_training_mix, untie_ouro
from .recurrent import huginn_states, load_parcae

MAX_DEPTH = {"ouro": ouro.DEPTH, "huginn": 64, "parcae": 8, "dory": 4}

__all__ = [
    "MAX_DEPTH",
    "dory_author_swap",
    "dory_substitute",
    "freeze_gate",
    "freeze_noncore",
    "layer_activations",
    "load_model",
    "load_tokenizer",
    "ouro_forward",
    "ouro_substitute",
    "ouro_training_mix",
    "readout_states",
    "readouts",
    "untie_ouro",
]


def _check_family(family):
    if family not in MAX_DEPTH:
        raise ValueError(f"Unknown family {family!r}. Choose from {tuple(MAX_DEPTH)}.")


def _check_depths(family, depths, *, mix=False):
    _check_family(family)
    depths = tuple(depths)
    if not depths or len(set(depths)) != len(depths):
        raise ValueError("Provide at least one depth, with no duplicates.")
    for k in depths:
        if mix and family == "ouro" and k == "mix":
            continue
        if type(k) is not int or not 1 <= k <= MAX_DEPTH[family]:
            raise ValueError(
                f"{family} expects integer depths in 1..{MAX_DEPTH[family]}, got {k!r}."
            )
    return depths


def _check_inputs(family, ids, mask):
    if ids.ndim != 2 or ids.numel() == 0 or (mask is not None and ids.shape != mask.shape):
        raise ValueError(
            "Expected nonempty input_ids and optional matching attention_mask of shape [B, T]."
        )
    if family in {"huginn", "parcae"} and mask is not None:
        valid = mask.bool()
        if (valid[:, 1:] & ~valid[:, :-1]).any():
            raise ValueError(f"{family} requires right padding for causal readouts.")


def load_model(
    path, family, *, dtype=torch.bfloat16, trust_remote_code=False, **kwargs
) -> nn.Module:
    """Load an HF model or a local native checkpoint. Returns a model in eval mode."""
    _check_family(family)
    if family in {"parcae", "dory"}:
        root = Path(path).expanduser()
        if not root.is_dir():
            raise ValueError(f"Provide {family} as a local model directory.")
        if (
            kwargs.pop("revision", None)
            or kwargs.pop("attn_implementation", "sdpa") != "sdpa"
            or kwargs
        ):
            raise ValueError(f"{family} uses a local snapshot and SDPA, without HF loader options.")
        if family == "parcae":
            return load_parcae(root, dtype).eval()
        from .dory import load_dory

        return load_dory(root, dtype).eval()

    from transformers import AutoModelForCausalLM

    kwargs.setdefault("attn_implementation", "sdpa")
    model = AutoModelForCausalLM.from_pretrained(
        str(path), dtype=dtype, trust_remote_code=trust_remote_code, **kwargs
    )
    expected = {"huginn": "huginn_raven", "ouro": "ouro"}[family]
    if model.config.model_type != expected:
        raise ValueError(f"Expected model_type={expected!r}, found {model.config.model_type!r}.")
    model.config.use_cache = False
    if family == "ouro":
        ouro._stacks(model)
    return model.eval()


def load_tokenizer(path, family, *, trust_remote_code=False, **kwargs):
    """For raw Parcae supply the separate tokenizer directory, including tokenizer.json."""
    from transformers import AutoTokenizer, PreTrainedTokenizerFast

    _check_family(family)
    if family == "parcae":
        root = Path(path).expanduser()
        if not (root / "tokenizer.json").is_file():
            raise ValueError("For Parcae supply a local tokenizer directory with tokenizer.json.")
        if kwargs.pop("revision", None):
            raise ValueError("A Parcae tokenizer snapshot already fixes its revision.")
        tok = PreTrainedTokenizerFast(
            tokenizer_file=str(root / "tokenizer.json"),
            bos_token="<|bos|>",
            eos_token="<|eos|>",
            pad_token="<|pad|>",
            **kwargs,
        )
        if (tok.bos_token_id, tok.eos_token_id, tok.pad_token_id) != (0, 1, 2):
            raise ValueError("Unexpected special tokens for Parcae. Check the tokenizer revision.")
        return tok
    return AutoTokenizer.from_pretrained(str(path), trust_remote_code=trust_remote_code, **kwargs)


def freeze_gate(model, family):
    """Keep Ouro's exit gate fixed during unlearning."""
    _check_family(family)
    if family == "ouro":
        model.model.early_exit_gate.requires_grad_(False)
    return model


def freeze_noncore(model, family):
    """Train the decoder layers or recurrent blocks alone, with all other weights frozen."""
    _check_family(family)
    if family == "ouro":
        layers = model.model.layers
    elif family == "dory":
        layers = model.core
    else:
        base = model.inner if family == "parcae" else model
        layers = base.transformer.core_block
    if not len(layers):
        raise ValueError("No decoder or recurrent layers found.")
    model.requires_grad_(False)
    for layer in layers:
        layer.requires_grad_(True)
    return model


def ouro_forward(model, input_ids, attention_mask, depths):
    """Return fixed logits and the differentiable four-way exit PDF for TOFU fine-tuning."""
    depths = _check_depths("ouro", depths)
    _check_inputs("ouro", input_ids, attention_mask)
    return ouro._logits_and_gates(model, input_ids, attention_mask, depths)


def readout_states(model, family, input_ids, attention_mask, depths) -> dict[int, Tensor]:
    """Return [batch, sequence, hidden] states ready for the output head."""
    depths = _check_depths(family, depths)
    _check_inputs(family, input_ids, attention_mask)
    if family == "ouro":
        states = ouro._states(model, input_ids, attention_mask, depths)
    elif family == "huginn":
        states = huginn_states(model, input_ids, depths)
    elif family == "parcae":
        states = model.states(input_ids, depths)
    else:
        states = model.states(input_ids, attention_mask, depths)
    return {k: states[k] for k in depths}


def readouts(model, family, input_ids, attention_mask, depths) -> dict[int | str, Tensor]:
    """Return [batch, sequence, vocabulary] logits keyed by depth, or Ouro's 'mix'."""
    depths = _check_depths(family, depths, mix=True)
    if "mix" in depths:
        _check_inputs(family, input_ids, attention_mask)
        return ouro._with_mix(model, input_ids, attention_mask, depths)
    states = readout_states(model, family, input_ids, attention_mask, depths)
    return {k: model.lm_head(state) for k, state in states.items()}


def layer_activations(model, family, input_ids, attention_mask, depths, layer=7):
    """Capture post-block activations for RMU on tied Ouro. Layer numbering starts at 0."""
    if family != "ouro" or getattr(model.config, "lu_untied_copies", None):
        raise ValueError("RMU activation capture requires a tied Ouro model.")
    depths = _check_depths(family, depths)
    if type(layer) is not int or not 0 <= layer < len(model.model.layers):
        raise ValueError("Layer index lies outside the recurrent stack.")
    captured = []

    def record(module, args, output):
        captured.append(output[0] if isinstance(output, tuple) else output)

    handle = model.model.layers[layer].register_forward_hook(record)
    try:
        readout_states(model, family, input_ids, attention_mask, [max(depths)])
    finally:
        handle.remove()
    if len(captured) != max(depths):
        raise RuntimeError("Expected exactly one layer output per physical loop.")
    if (
        torch.is_grad_enabled()
        and model.training
        and any(not captured[k - 1].requires_grad for k in depths)
    ):
        raise RuntimeError(
            "RMU captured detached activations. Use non-reentrant checkpointing or disable it."
        )
    return {k: captured[k - 1] for k in depths}
