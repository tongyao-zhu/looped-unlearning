"""Cache-free causal Dory1.0-4B readouts on dense teacher-forced prefixes.

This small PyTorch adapter follows the checkpoint layout. It handles the
post-trained BF16 release and the matching full-model TOFU snapshots.
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F


def _unit(x):
    values = x.float()
    return (values * (values.square().sum(-1, keepdim=True) + 1e-6).rsqrt()).to(x.dtype)


class _Positions:
    """Precompute attention masks and rotary factors once for the whole trajectory."""

    def __init__(self, config, mask):
        pos = (mask.long().cumsum(-1) - 1).clamp_min(0)
        distance = pos.unsqueeze(-1) - pos.unsqueeze(-2)
        causal = (distance >= 0) & mask.unsqueeze(1)
        diagonal = torch.eye(mask.size(1), dtype=torch.bool, device=mask.device)
        self.mask = {
            "full_attention": (causal | diagonal).unsqueeze(1),
            "sliding_attention": (
                (causal & (distance < config.sliding_window)) | diagonal
            ).unsqueeze(1),
        }
        self.rotary = {}
        exponents = (
            torch.arange(0, config.head_dim, 2, device=mask.device).float() / config.head_dim
        )
        for kind, settings in config.rope_parameters.items():
            if (
                settings.get("rope_type") != "default"
                or settings.get("partial_rotary_factor", 1) != 1
            ):
                raise ValueError("Dory requires full, unscaled rotary embeddings.")
            inverse = (settings["rope_theta"] ** exponents).reciprocal()
            phase = (pos[..., None] * inverse).repeat(1, 1, 2).unsqueeze(1)
            self.rotary[kind] = phase.cos(), phase.sin()

    def rotate(self, x, kind):
        left, right = x.chunk(2, dim=-1)
        cos, sin = self.rotary[kind]
        return x * cos.to(x.dtype) + torch.cat((-right, left), dim=-1) * sin.to(x.dtype)


def _vector(dim):
    return nn.Parameter(torch.empty(dim))


class _Layer(nn.Module):
    """A single residual update. Dory stores attention and MLP as separate layers."""

    def __init__(self, config, kind):
        super().__init__()
        self.cfg, self.kind = config, kind
        hidden = config.hidden_size
        m = self.mixer = nn.Module()
        if kind == "mlp":
            width = config.intermediate_size
            self.mlp_alpha = _vector(hidden)
            for name in ("up", "gate"):
                setattr(m, name + "_proj", nn.Linear(hidden, width, bias=False))
                setattr(m, "suv_" + name, _vector(width))
            m.down_proj = nn.Linear(width, hidden, bias=False)
        elif kind in {"sliding_attention", "full_attention"}:
            self.attn_alpha = _vector(hidden)
            width = config.num_attention_heads * config.head_dim
            kv = config.num_key_value_heads * config.head_dim
            for name, size in (("q", width), ("g", width), ("k", kv), ("v", kv)):
                setattr(m, name + "_proj", nn.Linear(hidden, size, bias=False))
            m.sqk, m.s_gate = _vector(width), _vector(width)
            m.o_proj = nn.Linear(width, hidden, bias=False)
        else:
            raise ValueError(f"Unknown Dory layer {kind!r}.")

    def _mlp(self, x):
        m = self.mixer

        def branch(proj, scale):
            h = proj(x)
            return (h.float() * (scale.float() * self.cfg.hidden_size**0.5)).to(h.dtype)

        gate = branch(m.gate_proj, m.suv_gate)
        up = branch(m.up_proj, m.suv_up)
        product = (F.silu(gate.float()) * up.float()).to(up.dtype)
        return m.down_proj(_unit(product))

    def _attention(self, x, positions):
        m, cfg = self.mixer, self.cfg

        def heads(projection):
            return projection(x).unflatten(-1, (-1, cfg.head_dim)).transpose(1, 2)

        query = _unit(positions.rotate(heads(m.q_proj), self.kind))
        key = _unit(positions.rotate(heads(m.k_proj), self.kind))
        factor = cfg.head_dim**0.5 / cfg.initializer_range
        scale = (m.sqk.float() * factor).square().view(-1, 1, cfg.head_dim)
        # Match the dense reference's explicit KV expansion before SDPA.
        groups = cfg.num_attention_heads // cfg.num_key_value_heads
        attended = (
            F.scaled_dot_product_attention(
                (query.float() * scale).to(query.dtype),
                key.repeat_interleave(groups, dim=1),
                heads(m.v_proj).repeat_interleave(groups, dim=1),
                attn_mask=positions.mask[self.kind],
            )
            .transpose(1, 2)
            .flatten(-2)
        )
        gain = (m.s_gate.float() * (cfg.hidden_size**0.25 / cfg.initializer_range)).square()
        gated = attended.float() * torch.sigmoid(m.g_proj(x).float() * gain)
        return m.o_proj(_unit(gated.to(attended.dtype)))

    def forward(self, x, positions):
        if self.kind == "mlp":
            new, alpha = self._mlp(x), self.mlp_alpha
        else:
            new, alpha = self._attention(x, positions), self.attn_alpha
        rate = alpha.float().abs() * (self.cfg.ngpt_alpha_init / self.cfg.initializer_range)
        start, end = _unit(x).float(), _unit(new).float()
        return _unit(start + rate * (end - start)).to(x.dtype)


class _Head(nn.Linear):
    def __init__(self, cfg):
        super().__init__(cfg.hidden_size, cfg.vocab_size, bias=False)
        self.logit_scale = _vector(cfg.vocab_size)
        self.std = cfg.initializer_range

    def forward(self, x):
        return super().forward(x).float() * (self.logit_scale.float() / self.std)


class Dory(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.config = cfg
        self.backbone = nn.Module()
        self.backbone.embeddings = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.backbone.layers = nn.ModuleList(_Layer(cfg, name) for name in cfg.layer_types)
        self.lm_head = _Head(cfg)
        self.start = cfg.n_input_layers
        self.stop = self.start + cfg.n_recurrent_layers

    @property
    def core(self):
        return self.backbone.layers[self.start : self.stop]

    def _trajectory(self, ids, mask, cores):
        if ids.size(1) > 2048:
            raise ValueError("Dory's experiment adapter supports prefixes of at most 2048 tokens.")
        pos = _Positions(
            self.config, torch.ones_like(ids, dtype=torch.bool) if mask is None else mask.bool()
        )

        def run(layers, value):
            for module in layers:
                value = module(value, pos)
            return value

        layers = self.backbone.layers
        embedded = self.backbone.embeddings(ids)
        if torch.is_autocast_enabled(ids.device.type):
            embedded = embedded.to(torch.get_autocast_dtype(ids.device.type))
        encoded = run(layers[: self.start], embedded)
        state = encoded
        for block in cores:
            state = _unit(run(block, _unit(state + encoded)))
            yield encoded, state, run

    def states(self, ids, mask, depths, *, cores=None):
        if cores is None:
            cores = [self.core] * max(depths)
        coda = self.backbone.layers[self.stop :]
        return {
            k: run(coda, state)
            for k, (_, state, run) in enumerate(self._trajectory(ids, mask, cores), 1)
            if k in depths
        }


def load_dory(path, dtype):
    from safetensors.torch import load_file

    cfg = SimpleNamespace(**json.loads((path / "config.json").read_text()))
    if (
        cfg.model_type != "dory"
        or cfg.hidden_act != "silu"
        or cfg.mlp_bias
        or cfg.attention_bias
        or getattr(cfg, "attention_output_gate_logit_scale_init", None) is not None
        or (cfg.n_input_layers, cfg.n_recurrent_layers, cfg.n_output_layers) != (16, 40, 16)
        or cfg.num_hidden_layers != len(cfg.layer_types)
        or cfg.num_hidden_layers != 72
        or cfg.num_attention_heads % cfg.num_key_value_heads
    ):
        raise ValueError("Expected a Dory1.0-4B checkpoint with a 16/40/16 partition.")
    with torch.device("meta"):
        model = Dory(cfg)
    weights = load_file(str(path / "model.safetensors"), device="cpu")
    model.load_state_dict(weights, strict=True, assign=True)
    return model.to(dtype=dtype)


@torch.no_grad()
def dory_substitute(original, updated, input_ids, attention_mask, pattern):
    """Keep the original prelude, coda and head. Route each core through O or U."""
    if original.training or updated.training:
        raise ValueError("Call eval() on both models for decoder substitutions.")
    if not isinstance(pattern, str) or not 1 <= len(pattern) <= 4 or set(pattern) - {"O", "U"}:
        raise ValueError("Use a string of one to four O/U choices.")
    choices = {"O": original.core, "U": updated.core}
    states = original.states(
        input_ids, attention_mask, range(1, len(pattern) + 1), cores=[choices[x] for x in pattern]
    )
    return {k: original.lm_head(h) for k, h in states.items()}


@torch.no_grad()
def dory_author_swap(model, input_ids, attention_mask, donor_ids, question_mask):
    """Compare loop-4 logits after swapping the encoded question or incoming state.

    The matched donor must have the same token alignment and answer prefix.
    Mark the entire question span with a boolean mask, including unchanged tokens.
    """
    if model.training:
        raise ValueError("Call eval() on the TOFU original before swapping representations.")
    if any(x.shape != input_ids.shape for x in (attention_mask, donor_ids, question_mask)):
        raise ValueError("The paired questions must have matching shapes.")
    locations = question_mask.bool()
    if (locations & ~attention_mask.bool()).any() or not locations.any(dim=1).all():
        raise ValueError("Select a nonempty span of valid question tokens in each row.")
    if ((input_ids != donor_ids) & ~locations).any():
        raise ValueError("The donor must agree outside the selected question positions.")
    core = model.core

    def before_final(ids):
        _, _, incoming = model._trajectory(ids, attention_mask, [core] * 3)
        return incoming

    encoded, state, run = before_final(input_ids)
    other_input, other_state, _ = before_final(donor_ids)

    def finish(value):
        last = _unit(run(core, _unit(value)))
        return model.lm_head(run(model.backbone.layers[model.stop :], last))

    return {
        "baseline": finish(state + encoded),
        "input": finish(state + torch.where(locations[..., None], other_input, encoded)),
        "state": finish(torch.where(locations[..., None], other_state, state) + encoded),
    }
