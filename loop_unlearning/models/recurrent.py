"""Physical-depth readouts for models with a prelude, shared core and coda."""

from __future__ import annotations

import json
from pathlib import Path

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint


def huginn_states(model, ids, depths):
    """Run the recurrent block with zero initialization and full backpropagation."""
    trunk = model.transformer
    angles = model.freqs_cis[:, : ids.size(1)]
    encoded = trunk.wte(ids) * model.emb_scale
    block_index = torch.tensor(-1)
    for block in trunk.prelude:
        block_index = block_index + 1
        encoded = block(encoded, angles, block_index, None, None)

    state = torch.zeros_like(encoded)
    result = {}
    for k in range(1, max(depths) + 1):
        state, block_index = model._maybe_checkpoint_core_block(
            state, encoded, angles, None, None, block_index, k - 1
        )
        if k in depths:
            # The normalized coda branch never feeds back into the recurrent state.
            hidden = trunk.ln_f(state)
            for i, block in enumerate(trunk.coda, 1):
                hidden = block(hidden, angles, torch.tensor(-i), None, None)
            result[k] = trunk.ln_f(hidden)
    return result


class Parcae(nn.Module):
    """Adapt a native parcae_lm model to the common training and readout API."""

    def __init__(self, inner, config):
        super().__init__()
        self.inner = inner
        self.config = inner.config
        self._saved_config = config
        self.gradient_checkpointing = False

    def _apply(self, fn, *args, **kwargs):
        super()._apply(fn, *args, **kwargs)
        # Dtype conversion also casts buffers. Rebuild the rotary tables in fp32.
        self.inner.freqs_cis = self.inner._precompute_freqs_cis().to(
            self.inner.transformer.wte.weight.device
        )
        return self

    def gradient_checkpointing_enable(self, gradient_checkpointing_kwargs=None):
        if (gradient_checkpointing_kwargs or {}).get("use_reentrant", False):
            raise ValueError("Parcae requires non-reentrant checkpointing.")
        self.gradient_checkpointing = True

    def lm_head(self, state):
        return self.inner.lm_head(state) * self.inner.config.init.logit_scale

    def states(self, ids, depths):
        base = self.inner
        angles = base.freqs_cis[:, : ids.size(1)]
        trunk = base.transformer

        def run_layers(value, layers, offset):
            for i, block in enumerate(layers, offset):
                key = str(i)
                injection = base.value_embeds[key](ids) if key in base.value_embeds else None
                value = block(value, angles, None, ve=injection)
            return value

        # The native core uses the current token IDs for its value embeddings.
        base._current_input_ids = ids
        prelude = run_layers(trunk.wte(ids) * base.emb_scale, trunk.prelude, 0)
        if self.config.prelude_norm:
            prelude = trunk.ln_prelude(prelude)
        state = prelude.new_zeros(*ids.shape, self.config.recurrent_embedding_dimension)
        horizon = torch.tensor(max(depths), device=ids.device)
        start = self.config.n_layers_in_prelude + self.config.n_layers_in_recurrent_block
        output = {}

        def step(previous, encoded, index):
            # Recompute with this batch even if another forward ran before backward.
            base._current_input_ids = ids
            return base.core_block_forward(previous, encoded, angles, None, index, horizon)

        for k in range(1, max(depths) + 1):
            index = torch.tensor(k - 1, device=ids.device)
            if self.gradient_checkpointing and self.training and torch.is_grad_enabled():
                state = checkpoint(step, state, prelude, index, use_reentrant=False)
            else:
                state = step(state, prelude, index)
            if k in depths:
                output[k] = trunk.ln_f(run_layers(trunk.C(state), trunk.coda, start))
        return output

    def save_pretrained(self, path, **kwargs):
        """Write a safetensors checkpoint while preserving tied embedding metadata."""
        from safetensors.torch import save_model

        root = Path(path)
        root.mkdir(parents=True, exist_ok=True)
        (root / "config.json").write_text(json.dumps(self._saved_config, indent=2) + "\n")
        save_model(self.inner, str(root / "model.safetensors"))


def load_parcae(path, dtype):
    try:
        from parcae_lm.models.parcae.config import ParcaeConfig
    except ImportError as exc:
        raise ImportError(
            "Install the Parcae source package as described in docs/models.md."
        ) from exc

    root = Path(path)
    config = json.loads((root / "config.json").read_text())
    settings = {k: v for k, v in config.items() if k not in {"_class_name", "rope_settings"}}
    native = ParcaeConfig(**settings).construct_model()
    candidates = ("model.safetensors", "model.pt", "pytorch_model.bin")
    weights = [root / file for file in candidates if (root / file).is_file()]
    if len(weights) != 1:
        raise ValueError(f"Expected exactly one of {candidates} in the Parcae directory.")
    if weights[0].suffix == ".safetensors":
        from safetensors.torch import load_model

        load_model(native, str(weights[0]), strict=True, device="cpu")
    else:
        # Released Parcae and historical fine-tunes use plain PyTorch state dicts.
        native.load_state_dict(
            torch.load(weights[0], map_location="cpu", weights_only=True), strict=True
        )
    return Parcae(native, config).to(dtype=dtype)
