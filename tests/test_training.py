"""Synthetic CPU tests. No Hub request, language model or saved checkpoint."""

import csv
import json
import math
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
yaml = pytest.importorskip("yaml")
pytest.importorskip("transformers")
pytest.importorskip("accelerate")
from torch import nn

from loop_unlearning import objectives as obj
from loop_unlearning import training as train
from loop_unlearning.tofu import collate_qa, encode_qa, prompt

CONFIGS = Path(__file__).parents[1] / "configs"


@pytest.fixture(scope="module", autouse=True)
def tiny_batches():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


def resolve(name, config="ouro26", **kwargs):
    file = CONFIGS / f"{config}.yaml"
    return train.resolve_recipe(yaml.safe_load(file.read_text()), name, **kwargs)


class BoundaryTokenizer:
    """One fake token merges the space in 'Answer: ' with the first answer word."""

    eos_token_id = 0
    pad_token_id = 0

    def __call__(self, text, add_special_tokens, max_length=None, **kwargs):
        if not add_special_tokens:
            ids = [6, 7]
        elif text == "Question: Q\nAnswer: ":
            ids = [1, 2, 3]
        else:
            assert text == "Question: Q\nAnswer: first word"
            ids = [1, 2, 4, 7]
        return {"input_ids": ids[:max_length]}


def test_token_boundary_and_eos():
    tok = BoundaryTokenizer()
    assert prompt("Q") == "Question: Q\nAnswer: "
    joint = encode_qa(tok, "Q", "first word")
    split = encode_qa(tok, "Q", "first word", separate=True)
    assert joint["input_ids"].tolist() == [1, 2, 4, 7, 0]
    assert joint["labels"].tolist() == [-100, -100, -100, 7, 0]
    assert split["labels"].tolist() == [-100, -100, -100, 6, 7, 0]
    assert len(encode_qa(tok, "Q", "first word", max_length=4)["labels"]) == 5
    right = collate_qa([joint, split], 0)
    left = collate_qa([joint, split], 0, padding_side="left")
    assert right["labels"][0, -2:].tolist() == [0, -100]
    assert left["labels"][0, -2:].tolist() == [7, 0]
    assert right["attention_mask"][0].tolist() == [1, 1, 1, 1, 0, 0]


def test_shifted_logprobs_and_gate_entropy():
    logits = torch.zeros(1, 4, 2)
    logits[0, 1, 1] = math.log(3)
    labels = torch.tensor([[-100, -100, 1, 0]])
    nll = obj.next_token_nll(logits, labels)
    torch.testing.assert_close(nll, torch.tensor([[0, math.log(4 / 3), math.log(2)]]))
    stacked = torch.stack([nll, nll * 2], dim=-1)
    pdf = torch.full((1, 4, 2), 0.5, requires_grad=True)
    loss = obj.stage_one(stacked, labels, pdf)
    expected = 1.5 * nll.sum() / 2 - 0.05 * math.log(2)
    torch.testing.assert_close(loss, expected)
    loss.backward()
    assert pdf.grad[0, [0, 3]].abs().sum() == 0
    assert pdf.grad[0, 1:3].abs().sum() > 0


def test_npo_averages_after_separate_sigmoids():
    ref = torch.tensor([[-15.0, -25.0]], requires_grad=True)
    policy = torch.tensor([[-5.0, -35.0]], requires_grad=True)
    loss = obj.npo(policy, ref)
    expected = 10 * (math.log1p(math.exp(1)) + math.log1p(math.exp(-1)))
    assert loss.item() == pytest.approx(expected)
    assert loss.item() > obj.npo(policy.mean(), ref.mean()).item()
    loss.backward()
    assert policy.grad[0, 0] > policy.grad[0, 1] > 0
    assert ref.grad is None
    with pytest.raises(ValueError, match="every example"):
        obj.npo(policy, ref[:, :1])


def test_simnpo_and_graddiff_normalization():
    labels = torch.tensor([[-100, 1, 2], [-100, -100, 2]])
    nll = torch.tensor([[[1.0], [3.0]], [[0.0], [2.0]]])
    assert obj.simnpo(nll, labels).item() == pytest.approx(2 / 4.5 * math.log(2))
    nll[1, 1] = 5
    loss = obj.forget_loss("graddiff", nll, labels, beta=0.1, delta=0)
    assert loss.item() == -3.0


def test_rmu_uses_unshifted_answer_positions_and_fixed_control():
    labels = torch.tensor([[-100, 1, 2], [-100, -100, 2]])
    states = torch.tensor([[[5.0], [1.0], [3.0]], [[7.0], [5.0], [1.0]]])
    assert obj.activation_loss(states, torch.zeros_like(states), labels).item() == 3
    before = torch.random.get_rng_state()
    steering = obj.steering_vector(32, seed=3)
    assert torch.equal(before, torch.random.get_rng_state())
    assert steering.norm().item() == pytest.approx(2)
    assert torch.equal(steering, obj.steering_vector(32, seed=3))


def test_paper_recipes_and_dry_run(capsys):
    for filename in sorted(CONFIGS.glob("*.yaml")):
        config = yaml.safe_load(filename.read_text())
        for name in ["original", "retain", *config["recipes"]]:
            train.resolve_recipe(config, name)
    cells = [resolve(f"{m}@{k}") for m in ("npo", "simnpo", "graddiff", "rmu") for k in range(1, 5)]
    assert sum(len(p.seeds) for p in cells) == 49
    assert all(p.steps == 130 and p.warmup == 12 for p in cells)
    assert [p.seed for p in cells[8:12]] == [3, 0, 0, 0]
    assert [p.stop_step for p in cells[8:12]] == [39, 91, 91, 91]
    assert [p.gamma for p in cells[8:12]] == [1, 3, 3, 3]
    assert cells[12].lr == 5e-5 and cells[13].lr == 1e-5
    assert [resolve(n).steps for n in ("original", "retain")] == [625, 565]
    assert resolve("loopnpo", "huginn").depths == list(range(1, 33))
    assert resolve("loopnpo", "parcae").steps == 260
    assert resolve("loopnpo", "parcae").gamma == 3
    with pytest.raises(ValueError):
        resolve("loopnpo", "ouro26", depths=[1, 5])
    with pytest.raises(ValueError):
        resolve("npo@4", depths=[1, 4])
    train.main(
        [
            "--config",
            str(CONFIGS / "huginn.yaml"),
            "--recipe",
            "loopnpo",
            "--depths",
            "1",
            "2",
            "4",
            "6",
            "--dry-run",
        ]
    )
    assert json.loads(capsys.readouterr().out)["depths"] == [1, 2, 4, 6]


def test_all_fixed_loop_recipes_match_the_released_runs():
    config = yaml.safe_load((CONFIGS / "ouro26.yaml").read_text())
    observed = {}
    with (CONFIGS.parent / "results/seeds/ouro26.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            recipe = f"{row['method'].lower()}@{row['target']}"
            key = (recipe, int(row["seed"]))
            observed.setdefault(key, set()).add((float(row["lr"]), int(row["step"])))
    expected = {}
    for method in ("npo", "simnpo", "graddiff", "rmu"):
        for depth in range(1, 5):
            plan = train.resolve_recipe(config, f"{method}@{depth}")
            for seed in plan.seeds:
                expected[(plan.name, seed)] = {(plan.lr, plan.stop_step or plan.steps)}
    assert expected == observed


class TinyBlock(nn.Linear):
    attention_type = "full_attention"

    def forward(self, x, current_ut):
        return x + 0.1 * super().forward(x)


class TinyDecoder(nn.Module):
    total_ut_steps = 4

    def __init__(self, layers):
        super().__init__()
        self.embedding = nn.Embedding(8, 3)
        self.layers = nn.ModuleList([TinyBlock(3, 3) for _ in range(layers)])
        self.early_exit_gate = nn.Linear(3, 1)

    def forward(self, input_ids, attention_mask, use_cache):
        x = self.embedding(input_ids)
        states, gates = [], []
        for k in range(self.total_ut_steps):
            for layer in self.layers:
                x = layer(x, current_ut=k)
            states.append(x)
            gates.append(self.early_exit_gate(x))
        return x, states, gates


class TinyModel(nn.Module):
    def __init__(self, layers=8):
        super().__init__()
        self.model = TinyDecoder(layers)
        self.lm_head = nn.Linear(3, 8)
        self.config = SimpleNamespace(num_hidden_layers=layers)


@pytest.mark.parametrize(
    "name",
    [
        "original",
        "npo@4",
        "npo@mix",
        "loopnpo",
        "simnpo@1",
        "simnpo@mix",
        "graddiff@1",
        "graddiff@mix",
        "rmu@2",
    ],
)
def test_end_to_end_gradients(name):
    plan = resolve(name)
    net = TinyModel()
    tok = BoundaryTokenizer()
    row = encode_qa(tok, "Q", "first word")
    other = encode_qa(tok, "Q", "first word", separate=True)
    dataset = train.TrainingSet([row], [other] if name != "original" else None)
    base = deepcopy(net).eval().requires_grad_(False)
    if plan.method == "npo":
        dataset.reference_logp = train.cache_reference(net, plan, [row], 0, torch.device("cpu"))
        assert dataset.reference_logp.shape == (1, len(plan.depths))
        assert not dataset.reference_logp.requires_grad
    batch = train.collate_training([dataset[0]], 0)
    loss = train.training_loss(net, plan, batch, base)
    assert loss.isfinite()
    loss.backward()
    assert net.model.layers[-1].weight.grad.abs().sum() > 0
    assert (net.model.early_exit_gate.weight.grad is not None) == (
        name == "original" or plan.depths == ["mix"]
    )
    assert all(param.grad is None for param in base.parameters())


def test_untied_gradients_and_in_memory_reload():
    from safetensors.torch import load, save

    from loop_unlearning.models import freeze_noncore, untie_ouro

    model = TinyModel()
    plan = resolve("npo@4")
    row = encode_qa(BoundaryTokenizer(), "Q", "first word")
    batch = collate_qa([row], 0)
    before = train.readout_nll(model, plan, batch).detach()
    freeze_noncore(untie_ouro(model), "ouro")
    loss = train.readout_nll(model, plan, batch)
    torch.testing.assert_close(loss, before)
    loss.sum().backward()
    assert all(block.weight.grad is not None for block in model.model.layers)
    assert model.lm_head.weight.grad is None
    assert model.model.embedding.weight.grad is None
    assert model.model.early_exit_gate.weight.grad is None
    with torch.no_grad():
        model.model.layers[-1].bias.add_(1)
    restored = TinyModel(layers=model.config.num_hidden_layers)
    restored.config = deepcopy(model.config)
    restored.load_state_dict(load(save(model.state_dict())))
    expected = train.readout_nll(model, plan, batch)
    assert not torch.allclose(expected, before)
    torch.testing.assert_close(train.readout_nll(restored, plan, batch), expected)


def test_trainer_stops_early_without_shortening_schedule(tmp_path, monkeypatch):
    # Two real CPU optimizer steps on tiny tensors. Disable saving even in a regression.
    monkeypatch.setattr(torch, "save", lambda *a, **kw: pytest.fail("Unexpected write"))
    monkeypatch.setitem(train.COUNTS, "forget10", 32)
    plan = replace(resolve("loopnpo"), epochs=4, stop_step=2, micro_batch=32)
    tok = BoundaryTokenizer()
    row = encode_qa(tok, "Q", "first word")
    other = encode_qa(tok, "Q", "first word", separate=True)
    dataset = train.TrainingSet([row] * 32, [other])
    model = TinyModel()
    initial = model.lm_head.weight.detach().clone()
    state = train.fit(model, tok, plan, dataset, tmp_path, torch.device("cpu"), checkpointing=False)
    assert state.global_step == 2 and state.max_steps == 4
    assert not torch.equal(initial, model.lm_head.weight)
    assert not list(tmp_path.glob("checkpoint-*"))
