"""Train one TOFU original, retain or unlearned model on a single device."""

from __future__ import annotations

import argparse
import json
import math
import os
from copy import deepcopy
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
import yaml
from torch.utils.checkpoint import checkpoint
from torch.utils.data import Dataset

from . import objectives as obj
from .tofu import DEFAULT_DATASET, TOFU_REVISION, collate_qa, encode_qa, load_tofu, load_tokenizer

COUNTS = {"full": 4000, "retain90": 3600, "forget10": 400}
FINE_TUNES = {"original": "full", "retain": "retain90"}
EFFECTIVE_BATCH = 32


@dataclass(frozen=True)
class Recipe:
    family: str
    name: str
    method: str
    depths: list[int | str]
    lr: float
    epochs: int
    micro_batch: int
    seeds: list[int]
    seed: int
    bf16: bool = False
    mix_pdf: str | None = None
    stop_step: int | None = None
    beta: float = 0.1
    gamma: float = 1.0
    forget_weight: float = 1.0
    delta: float = 0.0
    layer: int = 7
    steering: float = 2.0

    @property
    def split(self):
        return FINE_TUNES.get(self.name, "forget10")

    @property
    def steps(self):
        return math.ceil(COUNTS[self.split] / EFFECTIVE_BATCH) * self.epochs

    @property
    def warmup(self):
        return COUNTS[self.split] // EFFECTIVE_BATCH

    def validate(self):
        limit = {"ouro": 4, "parcae": 8, "huginn": 32}[self.family]
        if self.depths == ["mix"]:
            if self.family != "ouro" or self.method not in ("npo", "simnpo", "graddiff"):
                raise ValueError("Use mix only for Ouro logit unlearning")
            if self.mix_pdf not in ("fp32", "native"):
                raise ValueError("Specify the exit probability arithmetic as fp32 or native")
        elif self.mix_pdf is not None:
            raise ValueError("Only weighted output supervision uses mix_pdf")
        elif (
            not self.depths
            or len(set(self.depths)) != len(self.depths)
            or any(type(d) is not int or not 1 <= d <= limit for d in self.depths)
        ):
            raise ValueError(f"Expected distinct integer training depths in 1..{limit}")
        if self.method in ("stage1", "mixgate") and (
            self.family != "ouro" or self.depths != [1, 2, 3, 4]
        ):
            raise ValueError("Ouro gate training requires all four depths in order")
        if self.method == "rmu" and self.family != "ouro":
            raise ValueError("RMU in this release requires Ouro")
        methods = (
            ("stage1", "sft", "mixgate")
            if self.name in FINE_TUNES
            else ("npo", "simnpo", "graddiff", "rmu")
        )
        if self.method not in methods:
            raise ValueError(f"Expected one of {methods}")
        if self.micro_batch < 1 or EFFECTIVE_BATCH % self.micro_batch:
            raise ValueError(f"micro_batch must divide {EFFECTIVE_BATCH}")
        if self.stop_step is not None and not 1 <= self.stop_step <= self.steps:
            raise ValueError("stop_step is outside the full learning rate schedule")
        if self.beta <= 0 or self.lr <= 0 or self.epochs <= 0:
            raise ValueError("beta, lr and epochs must be positive")


def resolve_recipe(config, name, *, seed=None, depths=None):
    if name in FINE_TUNES:
        options = dict(config["finetune"])
    elif name in config["recipes"]:
        options = {**config["unlearning"], **config["recipes"][name]}
    else:
        choices = [*FINE_TUNES, *config["recipes"]]
        raise ValueError(f"Unknown recipe {name!r}. Choose from {', '.join(choices)}")
    if depths is not None:
        if not name.startswith("loopnpo"):
            raise ValueError("Use --depths with a loopnpo recipe")
        options["depths"] = depths
    selected = options["seeds"][0] if seed is None else seed
    plan = Recipe(family=config["family"], name=name, seed=selected, **options)
    plan.validate()
    return plan


class TrainingSet(Dataset):
    """Traverse each forget example once per epoch, drawing retain items with replacement."""

    def __init__(self, examples, retain=None):
        self.examples = examples
        self.retain = retain
        self.reference_logp = None

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, index):
        if self.retain is None:
            return {"train": self.examples[index]}
        j = torch.randint(len(self.retain), (1,)).item()
        row = {"forget": self.examples[index], "retain": self.retain[j]}
        if self.reference_logp is not None:
            row["reference_logp"] = self.reference_logp[index]
        return row


def collate_training(items, pad_id):
    result = {}
    for field in items[0]:
        rows = [x[field] for x in items]
        result[field] = torch.stack(rows) if field == "reference_logp" else collate_qa(rows, pad_id)
    return result


def training_data(tokenizer, plan, dataset, revision, separate):
    def encode_split(split):
        rows = load_tofu(split, dataset=dataset, revision=revision)
        if len(rows) != COUNTS[split]:
            raise ValueError(f"Expected {COUNTS[split]} questions in {split}, found {len(rows)}")
        return [encode_qa(tokenizer, r["question"], r["answer"], separate=separate) for r in rows]

    retain = encode_split("retain90") if plan.split == "forget10" else None
    return TrainingSet(encode_split(plan.split), retain)


def readout_nll(model, plan, batch):
    """Return [batch, time - 1, depths] losses from a single recurrent pass."""
    from .models import ouro_training_mix, readout_states

    inputs = (model, plan.family, batch["input_ids"], batch["attention_mask"], plan.depths)
    labels = batch["labels"]
    if plan.depths == ["mix"]:
        logits = ouro_training_mix(
            model,
            batch["input_ids"],
            batch["attention_mask"],
            train_gate=True,
            fp32_pdf=plan.mix_pdf == "fp32",
        )
        return obj.next_token_nll(logits, labels).unsqueeze(-1)

    # Discard each full vocabulary projection after scoring. Recompute it in
    # backward so even the 32-loop objective only keeps compact states alive.
    def score(state):
        return obj.next_token_nll(model.lm_head(state), labels)

    states = readout_states(*inputs)
    values = []
    for depth in plan.depths:
        state = states[depth]
        if torch.is_grad_enabled():
            values.append(checkpoint(score, state, use_reentrant=False))
        else:
            values.append(score(state))
    return torch.stack(values, dim=-1)


@torch.no_grad()
def cache_reference(model, plan, examples, pad_id, device):
    """Freeze the NPO baseline as one scalar per forget question and depth."""
    model.eval()
    scores = []
    for example in examples:
        batch = {k: v.to(device) for k, v in collate_qa([example], pad_id).items()}
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=plan.bf16):
            scores.append(-readout_nll(model, plan, batch).sum(dim=1).cpu())
    model.train()
    return torch.cat(scores)


def injection_loss(model, plan, batch):
    from .models import ouro_forward

    labels = batch["labels"]
    if plan.method == "sft":
        return obj.token_mean(readout_nll(model, plan, batch), labels)
    logits, pdf = ouro_forward(model, batch["input_ids"], batch["attention_mask"], plan.depths)
    if plan.method == "mixgate":
        mixed = sum(logits[d].float() * pdf[..., d - 1 : d] for d in plan.depths)
        loss = obj.next_token_nll(mixed, labels)
        return obj.token_mean(loss.unsqueeze(-1), labels)
    nll = torch.stack([obj.next_token_nll(logits[d], labels) for d in plan.depths], dim=-1)
    return obj.stage_one(nll, labels, pdf)


def rmu_terms(model, reference, plan, forget, retain):
    from .models import layer_activations

    def capture(network, batch):
        return layer_activations(
            network,
            plan.family,
            batch["input_ids"],
            batch["attention_mask"],
            plan.depths,
            layer=plan.layer,
        )

    with torch.no_grad():
        baseline = capture(reference, retain)
    f, r = capture(model, forget), capture(model, retain)
    first = f[plan.depths[0]]
    vector = obj.steering_vector(first.size(-1), plan.seed, plan.steering).to(first.device)
    f_loss = [obj.activation_loss(f[d], vector, forget["labels"]) for d in plan.depths]
    r_loss = [obj.activation_loss(r[d], baseline[d], retain["labels"]) for d in plan.depths]
    return torch.stack(f_loss).mean(), torch.stack(r_loss).mean()


def training_loss(model, plan, batch, reference=None):
    if plan.name in FINE_TUNES:
        return injection_loss(model, plan, batch["train"])
    forget, retain = batch["forget"], batch["retain"]
    if plan.method == "rmu":
        f_loss, r_loss = rmu_terms(model, reference, plan, forget, retain)
    else:
        f_loss = obj.forget_loss(
            plan.method,
            readout_nll(model, plan, forget),
            forget["labels"],
            beta=plan.beta,
            delta=plan.delta,
            reference_logp=batch.get("reference_logp"),
        )
        r_loss = obj.token_mean(readout_nll(model, plan, retain), retain["labels"])
    return plan.forget_weight * f_loss + plan.gamma * r_loss


def fit(model, tokenizer, plan, data, output, device, *, checkpointing=True):
    """Run the whole schedule or exit at the selected checkpoint. No interim weight files."""
    from transformers import Trainer, TrainerCallback, TrainingArguments

    reference = None
    if plan.method == "rmu":
        reference = deepcopy(model).eval().requires_grad_(False)
    if plan.method == "npo":
        data.reference_logp = cache_reference(
            model, plan, data.examples, tokenizer.pad_token_id, device
        )

    class LoopTrainer(Trainer):
        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            net = self.accelerator.unwrap_model(model)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=plan.bf16):
                loss = training_loss(net, plan, inputs, reference)
            return (loss, None) if return_outputs else loss

    class SelectStep(TrainerCallback):
        def on_step_end(self, args, state, control, **kwargs):
            if state.global_step == plan.stop_step:
                control.should_training_stop = True

    args = TrainingArguments(
        output_dir=str(output),
        use_cpu=device.type == "cpu",
        seed=plan.seed,
        per_device_train_batch_size=plan.micro_batch,
        gradient_accumulation_steps=EFFECTIVE_BATCH // plan.micro_batch,
        max_steps=plan.steps,
        warmup_steps=plan.warmup,
        lr_scheduler_type="linear",
        learning_rate=plan.lr,
        optim="adamw_torch",
        weight_decay=0.01,
        max_grad_norm=1.0,
        gradient_checkpointing=checkpointing,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        remove_unused_columns=False,
        dataloader_num_workers=0,
        logging_steps=5,
        logging_nan_inf_filter=False,
        report_to="none",
        save_strategy="no",
    )
    trainer = LoopTrainer(
        model=model,
        args=args,
        data_collator=lambda examples: collate_training(examples, tokenizer.pad_token_id),
        train_dataset=data,
        callbacks=[SelectStep()],
    )
    # Our loss already averages over labels in each microbatch.
    trainer.model_accepts_loss_kwargs = False
    result = trainer.train()
    if trainer.state.global_step != (plan.stop_step or plan.steps):
        raise RuntimeError("Training stopped at an unexpected step")
    if not math.isfinite(result.training_loss):
        raise FloatingPointError("Non-finite training loss")
    return trainer.state


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--recipe", required=True, help="original, retain or a named YAML recipe")
    parser.add_argument("--seed", type=int, help="Default to the first registered seed")
    parser.add_argument("--depths", nargs="+", type=int, help="Override LoopNPO's physical depths")
    parser.add_argument("--model", help="Pretrained for fine-tuning, original for unlearning")
    parser.add_argument("--revision", help="Model revision, if loading from the Hub")
    parser.add_argument("--tokenizer", help="Separate local tokenizer directory, if needed")
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument(
        "--dataset", default=DEFAULT_DATASET, help="Hub ID or local JSONL directory"
    )
    parser.add_argument("--dataset-revision")
    parser.add_argument("--separate", action="store_true", help="Tokenize answers separately")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument(
        "--no-checkpointing",
        action="store_true",
        help="Disable activation recomputation in the decoder",
    )
    parser.add_argument(
        "--core-only", action="store_true", help="Freeze weights outside the recurrent block"
    )
    parser.add_argument(
        "--untie",
        action="store_true",
        help="Give each Ouro loop its own decoder (implies --core-only)",
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--dry-run", action="store_true", help="Resolve recipe without loading weights or data"
    )
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    config = yaml.safe_load(args.config.read_text())
    plan = resolve_recipe(config, args.recipe.lower(), seed=args.seed, depths=args.depths)
    if args.untie:
        if plan.family != "ouro" or plan.name != "npo@4":
            raise ValueError("--untie implements the Ouro NPO@4 comparison")
        args.core_only = True
    if args.core_only and plan.mix_pdf:
        raise ValueError("Weighted output training needs a trainable gate")
    if args.core_only and plan.name in FINE_TUNES:
        raise ValueError("--core-only is an unlearning ablation")
    if plan.name in FINE_TUNES and not args.model:
        args.model = config.get("pretrained")
    if args.model and args.model == config.get("pretrained"):
        if plan.name not in FINE_TUNES:
            raise ValueError("Pass the full TOFU original as --model for unlearning")
        args.revision = args.revision or config.get("revision")
    if args.dataset == DEFAULT_DATASET:
        args.dataset_revision = args.dataset_revision or TOFU_REVISION
    manifest = {
        **asdict(plan),
        "split": plan.split,
        "batch_size": EFFECTIVE_BATCH,
        "schedule_steps": plan.steps,
        "warmup_steps": plan.warmup,
        "selected_step": plan.stop_step or plan.steps,
        "args": vars(args),
    }
    print(json.dumps(manifest, indent=2, default=str))
    if args.dry_run:
        return
    if not args.model or not args.output:
        raise ValueError("Training needs a model source and a new --output directory")
    if args.output.exists():
        raise FileExistsError(f"Choose an unused output directory: {args.output}")
    if int(os.environ.get("WORLD_SIZE", "1")) != 1:
        raise ValueError("Run one process with a single visible GPU")
    device = torch.device(args.device)
    if device.type == "cuda" and torch.cuda.device_count() != 1:
        raise ValueError("Set CUDA_VISIBLE_DEVICES to one available GPU, or select --device cpu")

    from transformers import set_seed

    from .models import freeze_gate, freeze_noncore, load_model, untie_ouro

    set_seed(plan.seed)
    tokenizer = load_tokenizer(
        args.tokenizer or args.model,
        plan.family,
        revision=None if args.tokenizer else args.revision,
        trust_remote_code=args.trust_remote_code,
    )
    data = training_data(tokenizer, plan, args.dataset, args.dataset_revision, args.separate)
    model = load_model(
        args.model,
        plan.family,
        dtype=torch.float32,
        revision=args.revision,
        trust_remote_code=args.trust_remote_code,
    )
    if args.untie:
        untie_ouro(model)
    model.to(device)
    if args.core_only:
        freeze_noncore(model, plan.family)
    elif plan.method in ("stage1", "mixgate") or plan.mix_pdf:
        model.model.early_exit_gate.requires_grad_(True)
    else:
        freeze_gate(model, plan.family)
    args.output.mkdir(parents=True)
    (args.output / "recipe.json").write_text(json.dumps(manifest, indent=2, default=str) + "\n")
    state = fit(
        model, tokenizer, plan, data, args.output, device, checkpointing=not args.no_checkpointing
    )
    model.save_pretrained(args.output, safe_serialization=True)
    tokenizer.save_pretrained(args.output)
    state.save_to_json(str(args.output / "trainer_state.json"))


if __name__ == "__main__":
    main()
