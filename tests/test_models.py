"""Small deterministic CPU tests. No external code, tokenizer or model downloads."""

from copy import deepcopy
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
from torch import nn

from loop_unlearning.models import (
    dory_author_swap,
    dory_substitute,
    freeze_gate,
    freeze_noncore,
    layer_activations,
    load_model,
    ouro_forward,
    ouro_substitute,
    ouro_training_mix,
    readout_states,
    readouts,
    untie_ouro,
)
from loop_unlearning.models.dory import Dory
from loop_unlearning.models.recurrent import Parcae

IDS = torch.tensor([[1, 2, 3], [3, 2, 0]])
MASK = IDS.ne(0)


class Add(nn.Module):
    attention_type = "full_attention"

    def __init__(self):
        super().__init__()
        self.offset = nn.Parameter(torch.tensor(1.0))

    def forward(self, x, *args, **kwargs):
        return x + self.offset


class Decoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList([Add()])
        self.total_ut_steps = 4
        self.early_exit_gate = nn.Linear(1, 1, bias=False)
        nn.init.zeros_(self.early_exit_gate.weight)

    def forward(self, input_ids, attention_mask, use_cache):
        assert not use_cache
        values = input_ids.float().unsqueeze(-1)
        states = []
        for i in range(self.total_ut_steps):
            for layer in self.layers:
                values = layer(values, current_ut=i)
            values = 2 * values  # stand-in for the final norm before reinjection
            states.append(values)
        return None, states, [self.early_exit_gate(h) for h in states]


def make_ouro():
    model = nn.Module()
    model.config = SimpleNamespace(
        model_type="ouro", num_hidden_layers=1, layer_types=["full_attention"]
    )
    model.model = Decoder()
    model.lm_head = nn.Linear(1, 2, bias=False)
    with torch.no_grad():
        model.lm_head.weight.copy_(torch.tensor([[1.0], [-1.0]]))
    return model


def test_ouro_fixed_and_weighted_readouts():
    model = make_ouro()
    result = readouts(model, "ouro", IDS, MASK, ["mix", 4, 1])
    assert list(result) == ["mix", 4, 1]
    assert result[4].shape == (2, 3, 2)
    expected = [2**k * IDS.float() + 2 * (2**k - 1) for k in range(1, 5)]
    torch.testing.assert_close(result[4][..., 0], expected[-1])
    pdf = [0.5, 0.25, 0.125, 0.125]
    torch.testing.assert_close(result["mix"][..., 0], sum(w * v for w, v in zip(pdf, expected)))
    result["mix"][..., 0].sum().backward()
    assert model.model.early_exit_gate.weight.grad is None
    assert model.model.layers[0].offset.grad > 0

    logits, weights = ouro_forward(model, IDS, MASK, [1])
    assert weights.shape == (2, 3, 4)
    torch.testing.assert_close(weights, torch.tensor(pdf).expand_as(weights))
    assert list(logits) == [1]
    weights[..., 0].sum().backward()
    assert model.model.early_exit_gate.weight.grad.abs().sum() > 0
    freeze_gate(model, "ouro")
    assert not model.model.early_exit_gate.weight.requires_grad


def test_ouro_activation_capture_is_before_normalization_and_removes_hook():
    model = make_ouro()
    result = layer_activations(model, "ouro", IDS, MASK, [2, 1], layer=0)
    torch.testing.assert_close(result[2][..., 0], 2 * IDS.float() + 3)
    assert not model.model.layers[0]._forward_hooks
    assert model.model.total_ut_steps == 4
    result[2].sum().backward()
    assert model.model.layers[0].offset.grad == 3 * IDS.numel()


def test_ouro_trainable_mix_matches_native_arithmetic_and_backpropagates():
    model = make_ouro()
    with torch.no_grad():
        model.model.early_exit_gate.weight.fill_(0.37)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        trainable = ouro_training_mix(model, IDS, MASK, train_gate=True, fp32_pdf=False)
        legacy = ouro_training_mix(model, IDS, MASK, train_gate=True, fp32_pdf=True)
        frozen = ouro_training_mix(model, IDS, MASK, train_gate=False)
        native = readouts(model, "ouro", IDS, MASK, ["mix"])["mix"]
        _, states, gates = model.model(IDS, MASK, False)
        remaining = torch.ones_like(gates[0])
        expected = 0
        for i, (state, gate) in enumerate(zip(states, gates, strict=True)):
            p = gate.sigmoid()
            mass = remaining if i == 3 else remaining * p
            expected = expected + model.lm_head(state) * mass
            remaining = remaining * (1 - p)
    assert torch.equal(expected, native)
    assert torch.equal(trainable, native)
    assert torch.equal(legacy, frozen)
    frozen[..., 0].sum().backward()
    assert model.model.early_exit_gate.weight.grad is None
    trainable[..., 0].sum().backward()
    assert model.model.early_exit_gate.weight.grad.abs().sum() > 0


def test_ouro_untied_gradient_uses_only_applied_copies():
    model = make_ouro()
    tied = readouts(model, "ouro", IDS, MASK, [4])[4]
    untie_ouro(model)
    freeze_noncore(model, "ouro")
    assert not model.lm_head.weight.requires_grad
    torch.testing.assert_close(readouts(model, "ouro", IDS, MASK, [4])[4], tied)
    readouts(model, "ouro", IDS, MASK, [2])[2][..., 0].sum().backward()
    grads = [layer.offset.grad for layer in model.model.layers]
    assert grads[:2] == [4 * IDS.numel(), 2 * IDS.numel()]
    assert grads[2:] == [None, None]


def test_substitution_routes_only_core_and_restores_execution_after_error():
    original = make_ouro().eval()
    updated = make_ouro().eval()
    with torch.no_grad():
        updated.model.layers[0].offset.fill_(4)
        updated.lm_head.weight.zero_()
    outputs = ouro_substitute(original, updated, IDS, MASK, "OU")
    torch.testing.assert_close(outputs[2][..., 0], 4 * IDS.float() + 12)
    patch = torch.zeros_like(outputs[1][..., :1])
    changed = ouro_substitute(original, updated, IDS, MASK, "OU", patches={1: patch})
    torch.testing.assert_close(changed[1], outputs[1])
    assert (changed[2][..., 0] == 8).all()
    original_layers = original.model.layers
    with pytest.raises(ValueError, match="shape"):
        ouro_substitute(original, updated, IDS, MASK, "OU", patches={1: patch[:, :-1]})
    assert original.model.layers is original_layers
    assert original.model.total_ut_steps == 4


@pytest.mark.parametrize("depths", [[], [0], [True], [5], [1, 1], ["mix", "last"]])
def test_bad_depths(depths):
    with pytest.raises(ValueError):
        readouts(make_ouro(), "ouro", IDS, MASK, depths)


def test_hf_loader_passes_the_requested_revision_and_defaults_to_no_remote_code(monkeypatch):
    transformers = pytest.importorskip("transformers")
    received = {}

    def from_pretrained(path, **kwargs):
        received.update(kwargs)
        return make_ouro()

    monkeypatch.setattr(transformers.AutoModelForCausalLM, "from_pretrained", from_pretrained)
    loaded = load_model("local-test", "ouro", dtype=torch.float32, revision="fixture")
    assert received["trust_remote_code"] is False
    assert received["revision"] == "fixture"
    assert received["attn_implementation"] == "sdpa"
    assert loaded.config.use_cache is False


class Recurrent(nn.Module):
    def __init__(self):
        super().__init__()
        self.transformer = nn.Module()
        trunk = self.transformer
        trunk.wte = nn.Embedding(4, 2)
        nn.init.ones_(trunk.wte.weight)
        trunk.prelude = nn.ModuleList([Add()])
        trunk.coda = nn.ModuleList([Add()])
        trunk.ln_f = Add()
        trunk.C = nn.Identity()
        self.value_embeds = nn.ModuleDict()
        self.lm_head = nn.Identity()
        self.freqs_cis = torch.zeros(1, 3)
        self.emb_scale = 1.0
        self.config = SimpleNamespace(
            prelude_norm=False,
            n_layers_in_prelude=1,
            n_layers_in_recurrent_block=1,
            recurrent_embedding_dimension=2,
            init=SimpleNamespace(logit_scale=3.0),
        )

    def _maybe_checkpoint_core_block(self, x, encoded, angles, mask, cache, index, step):
        return x + encoded, index + 1

    def core_block_forward(self, x, encoded, angles, mask, step, horizon):
        return x + encoded


def test_huginn_depths_are_physical_and_coda_is_read_only():
    model = Recurrent()
    states = readout_states(model, "huginn", IDS, MASK, [64, 4, 1, 7])
    assert list(states) == [64, 4, 1, 7]
    for depth, state in states.items():
        torch.testing.assert_close(state, torch.full_like(state, 2 * depth + 3))
    states[64].sum().backward()
    assert model.transformer.prelude[0].offset.grad == states[64].numel() * 64
    with pytest.raises(ValueError, match="right padding"):
        readouts(model, "huginn", IDS, MASK.flip(1), [4])


def test_parcae_scale_and_checkpointed_gradients():
    model = Parcae(Recurrent(), {})
    model.gradient_checkpointing_enable()
    outputs = readouts(model, "parcae", IDS, MASK, [1, 3, 8])
    for depth, logits in outputs.items():
        assert (logits == 3 * (2 * depth + 2)).all()
    outputs[8].sum().backward()
    assert model.inner.transformer.prelude[0].offset.grad == 3 * 8 * outputs[8].numel()


def test_dory_teacher_forcing_and_substitution():
    cfg = SimpleNamespace(
        vocab_size=5,
        hidden_size=4,
        intermediate_size=6,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=2,
        sliding_window=2,
        initializer_range=0.25,
        n_input_layers=1,
        n_recurrent_layers=2,
        ngpt_alpha_init=0.5,
        layer_types=["full_attention", "sliding_attention", "mlp", "mlp"],
        rope_parameters={
            kind: {"rope_type": "default", "rope_theta": 10000}
            for kind in ("full_attention", "sliding_attention")
        },
    )
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.manual_seed(7)
        model = Dory(cfg).eval()
        for param in model.parameters():
            param.normal_(0.0, 0.2)
        updated = deepcopy(model)
        updated.core[-1].mixer.up_proj.weight.neg_()
    baseline = readouts(model, "dory", IDS, MASK, [1, 4])
    prefix = readouts(model, "dory", IDS[:, :2], MASK[:, :2], [4])
    torch.testing.assert_close(prefix[4], baseline[4][:, :2])
    replay = dory_substitute(model, updated, IDS, MASK, "OOOU")
    torch.testing.assert_close(replay[1], baseline[1])
    assert not torch.allclose(replay[4], baseline[4])
    question = torch.tensor([[1, 1, 0], [1, 0, 0]], dtype=torch.bool)
    donor = IDS.clone()
    donor[:, 0] = 4
    swapped = dory_author_swap(model, IDS, MASK, donor, question)
    torch.testing.assert_close(swapped["baseline"], baseline[4])
    assert not torch.allclose(swapped["state"], swapped["input"])
    with pytest.raises(ValueError, match="outside"):
        dory_author_swap(model, IDS, MASK, donor.roll(1, 1), question)
    freeze_noncore(model, "dory")
    readouts(model, "dory", IDS, MASK, [4])[4].sum().backward()
    assert model.lm_head.weight.grad is None
    assert model.core[-1].mixer.up_proj.weight.grad.abs().sum() > 0
