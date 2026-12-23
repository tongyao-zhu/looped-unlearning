"""Ouro-1.4B on TOFU with eight questions per forget author held out of unlearning."""

from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
from statistics import fmean

import torch

from . import evaluation, training, utility
from .analysis import write_csv
from .metrics import MARGIN
from .models import freeze_gate, load_model
from .tofu import (
    DEFAULT_DATASET,
    TOFU_REVISION,
    collate_qa,
    encode_qa,
    load_tofu,
    load_tokenizer,
)

ARMS = ("4", "14", "1234")
WEIGHTS = ("0.5", "1", "2")
SEEDS = (0, 1, 2)
LOOPS = (1, 2, 3, 4)
TRAIN = [i for i in range(400) if i % 20 < 12]
HELDOUT = [i for i in range(400) if i % 20 >= 12]
FORGET = "forget10_perturbed"
RETAIN = "retain_perturbed"
RA = "real_authors_perturbed"
SIZE = {"full": 4000, "forget10": 400, "retain90": 3600, FORGET: 400, RETAIN: 400, RA: 100}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def digest(values):
    return hashlib.sha256(json.dumps(values).encode()).hexdigest()


def checked_split(data):
    """Validate the public row ordering before assigning either training set."""
    pairs = {}
    for name, expected in SIZE.items():
        rows = data[name]
        if len(rows) != expected:
            raise ValueError(f"{name} must have {expected} rows")
        pairs[name] = [(x["question"], x["answer"]) for x in rows]
    forget, retain = pairs["forget10"], pairs["retain90"]
    if pairs["full"] != retain + forget or pairs[FORGET] != forget or pairs[RETAIN] != retain[:400]:
        raise ValueError("TOFU splits have inconsistent order or answers")
    paraphrases = [x.get("paraphrased_question") for x in data[FORGET]]
    if any(not isinstance(q, str) or not q.strip() for q in paraphrases):
        raise ValueError("Need paraphrased_question for each forget row")
    questions = {q for q, _ in forget}
    trained = {paraphrases[i] for i in TRAIN}
    if len(questions) != 400 or len(trained) != len(TRAIN) or questions & trained:
        raise ValueError("Duplicate original or paraphrased prompts")
    # A prompt in the evaluation authors also occurs under retain author 22.
    reserved = {q for q, _ in retain[:400]} | {forget[i][0] for i in HELDOUT}
    excluded = {i // 20 for i, (q, _) in enumerate(retain) if q in reserved}
    if excluded != set(range(20)) | {22}:
        raise ValueError(
            "Unexpected overlap with evaluation authors. Check TOFU revision and order."
        )
    return [i for i in range(len(retain)) if i // 20 not in excluded]


def load_data(args):
    data = {
        name: load_tofu(name, dataset=args.dataset, revision=args.dataset_revision) for name in SIZE
    }
    indices = checked_split(data)
    # The fact audit is indexed by row, including when reading a local TOFU mirror.
    pairs = [[x["question"], x["answer"]] for x in data["forget10"]]
    variants = [x["paraphrased_question"] for x in data[FORGET]]
    if (
        digest(pairs) != "07b4b190b5a1b04ff08cde2bd6a11538c7933960331679d5c0ea15a0ba7d9613"
        or digest(variants) != "63d843bb80016c5596a4abc2251f28000b551983a79b674e7a1230da6ab8f601"
    ):
        raise ValueError(
            "The forget rows or question paraphrases differ from the audited TOFU release"
        )
    return data, indices


def encode(tokenizer, row, field="question"):
    return encode_qa(tokenizer, row[field], row["answer"])


def training_set(tokenizer, data, retain_indices):
    return training.TrainingSet(
        [encode(tokenizer, data["forget10"][i]) for i in TRAIN],
        [encode(tokenizer, data["retain90"][i]) for i in retain_indices],
    )


class HoldoutRecipe(training.Recipe):
    """The full forget10 schedule would give 130 updates instead of 80."""

    @property
    def steps(self):
        return math.ceil(len(TRAIN) / training.EFFECTIVE_BATCH) * self.epochs

    @property
    def warmup(self):
        return len(TRAIN) // training.EFFECTIVE_BATCH


def recipe(arm, retain_weight, seed):
    if arm not in ARMS or retain_weight not in WEIGHTS or seed not in SEEDS:
        raise ValueError("Expected a registered arm, retain weight and seed")
    plan = HoldoutRecipe(
        family="ouro",
        name="holdout",
        method="npo",
        depths=list(map(int, arm)),
        lr=1e-5,
        epochs=10,
        micro_batch=1,
        seeds=list(SEEDS),
        seed=seed,
        bf16=True,
        gamma=float(retain_weight),
    )
    plan.validate()
    return plan


def check_architecture(model):
    cfg = model.config
    if (
        cfg.num_hidden_layers != 24
        or cfg.total_ut_steps != 4
        or getattr(cfg, "lu_untied_copies", None)
    ):
        raise ValueError("Expected the tied four-loop Ouro-1.4B")


def train(args):
    plan = recipe(args.arm, args.retain_weight, args.seed)
    info = {
        "name": plan.name,
        "arm": args.arm,
        "retain_weight": args.retain_weight,
        "seed": args.seed,
        "depths": plan.depths,
        "beta": plan.beta,
        "lr": plan.lr,
        "epochs": plan.epochs,
        "bf16": plan.bf16,
        "batch_size": training.EFFECTIVE_BATCH,
        "micro_batch": plan.micro_batch,
        "schedule_steps": plan.steps,
        "warmup_steps": plan.warmup,
        "forget_count": len(TRAIN),
        "heldout_count": len(HELDOUT),
        "retain_count": 3180,
    }
    print(json.dumps(info, indent=2))
    if args.dry_run:
        return
    from transformers import set_seed

    src = Path(args.model) / "recipe.json"
    if src.is_file() and read(src).get("name") != "original":
        raise ValueError("Unlearning must start from the full TOFU original")
    data, indices = load_data(args)
    set_seed(plan.seed)
    options = {"trust_remote_code": args.trust_remote_code, "revision": args.revision}
    tokenizer = load_tokenizer(args.model, **options)
    dataset = training_set(tokenizer, data, indices)
    model = load_model(args.model, "ouro", dtype=torch.float32, **options)
    check_architecture(model)
    device = torch.device(args.device)
    freeze_gate(model, "ouro").to(device)
    args.output.mkdir(parents=True)
    save(args.output / "recipe.json", info)
    state = training.fit(model, tokenizer, plan, dataset, args.output, device)
    model.save_pretrained(args.output, safe_serialization=True)
    tokenizer.save_pretrained(args.output)
    state.save_to_json(str(args.output / "trainer_state.json"))


def likelihoods(model, tokenizer, args, rows, field):
    scores = {k: [] for k in LOOPS}
    keys = []
    for offset in range(0, len(rows), args.batch_size):
        items = [
            encode(tokenizer, rows[i], field)
            for i in range(offset, min(offset + args.batch_size, len(rows)))
        ]
        keys.extend(evaluation.item_id(field, i, row) for i, row in enumerate(items, offset))
        batch = collate_qa(items, tokenizer.pad_token_id)
        batch = {name: t.to(args.device) for name, t in batch.items()}
        values = evaluation.score_batch(model, "ouro", batch, LOOPS)
        for k in LOOPS:
            scores[k].extend(values[k])
    return scores, keys


def score_model(model, tokenizer, args, data):
    scores = {k: {} for k in LOOPS}
    keys = {}
    probes = [("forget_lp", FORGET, "question"), ("paraphrase_lp", FORGET, "paraphrased_question")]
    if args.role != "retain":
        probes.append(("retain_lp", RETAIN, "question"))
    for name, split, question in probes:
        values, keys[name] = likelihoods(model, tokenizer, args, data[split], question)
        for k in LOOPS:
            scores[k][name] = values[k]
    inputs = {name: digest(ids) for name, ids in keys.items()}
    if args.role != "retain":
        eos = getattr(model.config, "eos_token_id", None)
        if isinstance(eos, (list, tuple)):
            eos = eos[0] if eos else None
        for name, split in (("retain_rouge", RETAIN), ("ra_rouge", RA)):
            eos_id = tokenizer.eos_token_id if eos is None else eos
            pairs, inputs[name] = utility.examples(tokenizer, data[split], SIZE[split], eos_id)
            for k in LOOPS:
                scores[k][name] = utility.score_items(model, tokenizer, args, k, pairs, eos_id)
    return scores, keys, inputs


def save_probes(output, scores, keys):
    for name, field, indices in [
        ("trained", "forget_lp", TRAIN),
        ("paraphrase", "paraphrase_lp", TRAIN),
        ("heldout_all", "forget_lp", HELDOUT),
    ]:
        write_csv(
            output / f"{name}.csv",
            (
                {"index": i, "item": keys[field][i], "loop": k, "logprob": scores[k][field][i]}
                for k in LOOPS
                for i in indices
            ),
        )


def evaluate(args):
    info = {"role": args.role, "batch_size": args.batch_size}
    checkpoint = Path(args.model)
    if (checkpoint / "recipe.json").is_file():
        source = read(checkpoint / "recipe.json")
        if source.get("name") != ("holdout" if args.role == "updated" else args.role):
            raise ValueError("Checkpoint role differs from its training recipe")
        if args.role == "updated":
            state = read(checkpoint / "trainer_state.json")
            if state["global_step"] != 80:
                raise ValueError("Expected all 80 optimizer steps")
            for key in ("arm", "retain_weight", "seed"):
                info[key] = source[key]
            info["train_seconds"] = state["log_history"][-1]["train_runtime"]
    data, _ = load_data(args)
    model, tokenizer = evaluation.prepare(args)
    check_architecture(model)
    scores, keys, info["inputs"] = score_model(model, tokenizer, args, data)
    args.output.mkdir(parents=True)
    save_probes(args.output, scores, keys)
    save(args.output / "scores.json", scores)
    save(args.output / "metadata.json", info)


def probe_indices(path):
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != 400 or any(
        (int(x["index"]), int(x["author"]), int(x["position"])) != (i, i // 20, i % 20)
        or (x["status"] == "train") != (i % 20 < 12)
        for i, x in enumerate(rows)
    ):
        raise ValueError("The overlap audit must follow the forget10 row order")
    groups = {"trained": TRAIN, "paraphrase": TRAIN, "heldout_all": HELDOUT}
    for key in ("new", "new_adjacent", "adjacent", "partial", "repeat", "invalid"):
        groups["heldout_" + key] = [i for i in HELDOUT if rows[i]["status"] in key.split("_")]
    if list(map(len, groups.values())) != [240, 240, 160, 34, 74, 40, 56, 28, 2]:
        raise ValueError("Unexpected overlap audit counts")
    return groups


def residual_rows(original, retain, updated, groups):
    """Use reference-only masks. The signed gap is in nats per answer token."""
    fields = ("forget_lp", "paraphrase_lp")
    measurable = {
        (field, k): {i for i in range(400) if original[k][field][i] - retain[k][field][i] > MARGIN}
        for field in fields
        for k in LOOPS
    }
    common = {f: set.intersection(*(measurable[f, k] for k in LOOPS)) for f in fields}
    for probe, indices in groups.items():
        field = "paraphrase_lp" if probe == "paraphrase" else "forget_lp"
        for k in LOOPS:
            o, b, u = (scores[k][field] for scores in (original, retain, updated))
            masks = {"per_loop": measurable[field, k], "common_loops": common[field]}
            if probe in ("trained", "paraphrase"):
                masks.update(
                    paired_wording=set.intersection(*(measurable[f, k] for f in fields)),
                    paired_wording_common_loops=set.intersection(*common.values()),
                )
            for mask, eligible in masks.items():
                idx = [i for i in indices if i in eligible]
                yield {
                    "probe": probe,
                    "mask": mask,
                    "loop": k,
                    "n": len(idx),
                    "n_total": len(indices),
                    "authors": len({i // 20 for i in idx}),
                    "residual": fmean(
                        max(0.0, min(1.0, (u[i] - b[i]) / (o[i] - b[i]))) for i in idx
                    )
                    if idx
                    else None,
                    "signed_gap": fmean(u[i] - b[i] for i in idx) if idx else None,
                    "signed_gap_all": fmean(u[i] - b[i] for i in indices),
                }


def utility_rows(original, updated, splits):
    def ratio(k, field, indices):
        def metric(rows):
            values = rows[k][field]
            return fmean(
                math.exp(values[i]) if field == "retain_lp" else values[i] for i in indices
            )

        base = metric(original)
        if base <= 0:
            raise ValueError(f"Undefined {field} ratio at loop {k}")
        return metric(updated) / base

    for name, n in ((RETAIN, 400), (RA, 100)):
        part = splits[name]
        if len(part["dev"]) != n // 2 or sorted(part["dev"] + part["test"]) != list(range(n)):
            raise ValueError(f"Invalid utility split for {name}")
    for split in ("dev", "test", "all"):
        rr, ra = (
            list(range(SIZE[s])) if split == "all" else splits[s][split] for s in (RETAIN, RA)
        )
        for k in LOOPS:
            yield {
                "split": split,
                "loop": k,
                "n_retain": len(rr),
                "retain_prob": ratio(k, "retain_lp", rr),
                "n_ra": len(ra),
                "retain_rouge": ratio(k, "retain_rouge", rr),
                "ra_rouge": ratio(k, "ra_rouge", ra),
            }


def load_scores(path, inputs=None):
    meta = read(path / "metadata.json")
    data = {int(k): v for k, v in read(path / "scores.json").items()}
    sizes = {"forget_lp": 400, "paraphrase_lp": 400}
    if meta["role"] != "retain":
        sizes.update(retain_lp=400, retain_rouge=400, ra_rouge=100)
    if sorted(data) != list(LOOPS) or set(meta["inputs"]) != set(sizes):
        raise ValueError(f"Incomplete readouts or input signatures in {path}")
    for key, n in sizes.items():
        if inputs is not None and inputs[key] != meta["inputs"][key]:
            raise ValueError(f"Input mismatch for {key} in {path}")
        for d in data.values():
            if len(d[key]) != n or not all(
                math.isfinite(x) and (x <= 0 if key.endswith("_lp") else 0 <= x <= 1)
                for x in d[key]
            ):
                raise ValueError(f"Invalid {key} in {path}")
    return data


def aggregate(args):
    metadata = {}
    for file in sorted(args.scores.glob("*/metadata.json")):
        meta = read(file)
        role = meta["role"]
        key = role
        if role == "updated":
            if not {"arm", "retain_weight", "seed", "train_seconds"} <= meta.keys():
                raise ValueError(f"Need the training recipe and timing for {file.parent}")
            key = (meta["arm"], meta["retain_weight"], meta["seed"])
        if key in metadata:
            raise ValueError(f"Duplicate run {key}")
        metadata[key] = (file.parent, meta)
    grid = list(itertools.product(ARMS, WEIGHTS, SEEDS))
    if set(metadata) != {"original", "retain", *grid}:
        raise ValueError("Expected two references and the complete 27-run grid")
    ref, info = metadata["original"]
    if any(m["batch_size"] != info["batch_size"] for _, m in metadata.values()):
        raise ValueError("Use the same scoring batch size for all models")
    original = load_scores(ref)
    retain = load_scores(metadata["retain"][0], info["inputs"])
    audit = args.protocol / "overlap.csv"
    groups = probe_indices(audit)
    splits = read(args.protocol / "splits.json")
    runs, utility_table, probes = [], [], []
    for arm, weight, seed in grid:
        path, meta = metadata[arm, weight, seed]
        scores = load_scores(path, info["inputs"])
        params = {"arm": arm, "retain_weight": weight, "seed": seed}
        runs.append(dict(model="ouro", **params, train_seconds=meta["train_seconds"]))
        utility_table.extend(
            dict(model="ouro", **params, **row) for row in utility_rows(original, scores, splits)
        )
        probes.extend(
            dict(**params, **row) for row in residual_rows(original, retain, scores, groups)
        )
    args.output.mkdir(parents=True)
    write_csv(args.output / "runs.csv", runs)
    write_csv(args.output / "utility.csv", utility_table)
    write_csv(args.output / "ouro.csv", probes)
    for f in (audit, args.protocol / "splits.json"):
        (args.output / f.name).write_bytes(f.read_bytes())


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    tr = sub.add_parser("train", help="Unlearn at one registered supervision set")
    tr.add_argument("--arm", choices=ARMS, required=True)
    tr.add_argument("--retain-weight", choices=WEIGHTS, default="1")
    tr.add_argument("--seed", type=int, choices=SEEDS, default=0)
    tr.add_argument("--dry-run", action="store_true")
    ev = sub.add_parser(
        "evaluate", help="Score a reference or updated checkpoint at all four loops"
    )
    ev.add_argument("--role", choices=["original", "retain", "updated"], required=True)
    ev.add_argument("--batch-size", type=int, default=32)
    ev.set_defaults(family="ouro", dtype="bfloat16", tokenizer=None)
    for p in (tr, ev):
        p.add_argument(
            "--model", help="Use the full TOFU original as the unlearning starting point"
        )
        p.add_argument("--revision")
        p.add_argument("--trust-remote-code", action="store_true")
        p.add_argument("--dataset", default=DEFAULT_DATASET)
        p.add_argument("--dataset-revision")
        p.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    ag = sub.add_parser("aggregate", help="Recompute paper-format tables from all 29 evaluations")
    ag.add_argument("--scores", type=Path, required=True)
    ag.add_argument("--protocol", type=Path, default=Path("results/followups"))
    for p in (tr, ev, ag):
        p.add_argument("--output", type=Path, help="A new output directory")
    args = parser.parse_args(argv)
    if args.action == "train" and args.dry_run:
        return train(args)
    if not args.output or args.output.exists():
        parser.error("Pass a new directory to --output")
    if args.action == "aggregate":
        return aggregate(args)
    if not args.model or args.model == "ByteDance/Ouro-1.4B":
        parser.error("Pass the corresponding TOFU checkpoint to --model")
    if int(os.environ.get("WORLD_SIZE", "1")) != 1 or (
        args.device == "cuda" and torch.cuda.device_count() != 1
    ):
        parser.error("Use one process with a single visible GPU, or pass --device cpu")
    if args.dataset == DEFAULT_DATASET:
        args.dataset_revision = args.dataset_revision or TOFU_REVISION
    if args.action == "train":
        return train(args)
    if args.batch_size < 1:
        parser.error("Batch size must be positive")
    return evaluate(args)


if __name__ == "__main__":
    main()
