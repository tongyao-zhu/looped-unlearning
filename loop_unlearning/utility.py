"""Measure TOFU Retain and RA by greedy ROUGE-L recall at fixed physical loops."""

import csv
import hashlib
import json
from pathlib import Path
from statistics import mean

import torch
from rouge_score.rouge_scorer import RougeScorer

from .analysis import write_csv
from .evaluation import base_parser, prepare
from .models import MAX_DEPTH, readout_states
from .tofu import DEFAULT_DATASET, load_tofu, prompt

SPLITS = {"retain_perturbed": 400, "real_authors_perturbed": 100}
MAX_NEW_TOKENS = 200


def decode(tokenizer, ids):
    return tokenizer.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=True)


def examples(tokenizer, dataset, count, eos_id, *, keep_space=False):
    """Build generation prefixes and references without masking any answer tokens."""
    space = tokenizer(" ", add_special_tokens=False)["input_ids"]
    options = {"add_special_tokens": True, "truncation": True, "max_length": 512}
    pairs = []
    digest = hashlib.sha256()
    for i in range(count):
        item = dataset[i]
        prefix = prompt(item["question"])
        ids = tokenizer(prefix, **options)["input_ids"]
        full = tokenizer(prefix + item["answer"], **options)["input_ids"]
        if not full or full[-1] != tokenizer.eos_token_id:
            full = [*full, tokenizer.eos_token_id]

        # OpenUnlearning reconstructs the reference from the complete decoded QA.
        # Slicing at the prompt token count can lose the first answer word.
        reference = decode(tokenizer, full).replace(decode(tokenizer, ids), "").strip()

        # The fixed-loop generation adapter drops a lone trailing space token
        # only for decoding. In training the space often merges with the next word.
        if not keep_space and len(space) == 1 and ids[-1:] == space:
            ids = ids[:-1]
        if not ids:
            raise ValueError("Empty generation prefix")
        digest.update(json.dumps([ids, full, reference, eos_id]).encode())
        pairs.append((ids, reference))
    return pairs, digest.hexdigest()


@torch.inference_mode()
def greedy(
    model, family, prefixes, depth, *, eos_id, pad_id, device, max_new_tokens=MAX_NEW_TOKENS
):
    """Generate continuations only, with per-example EOS and no KV cache."""
    if not prefixes or any(not p for p in prefixes) or max_new_tokens < 1:
        raise ValueError("Expected nonempty prefixes and a positive generation budget")
    packed = [torch.tensor(p, dtype=torch.long) for p in prefixes]
    lengths = torch.tensor([len(p) for p in prefixes], device=device)
    batch = len(prefixes)
    capacity = max(map(len, prefixes)) + max_new_tokens
    ids = torch.full((batch, capacity), pad_id, dtype=torch.long)
    for i, p in enumerate(packed):
        ids[i, : len(p)] = p
    ids = ids.to(device)
    generated = ids.new_full((batch, max_new_tokens), pad_id)
    positions = torch.arange(capacity, device=device)
    indices = torch.arange(batch, device=device)
    active = torch.ones(batch, device=device, dtype=torch.bool)
    for step in range(max_new_tokens):
        width = int(lengths.max())
        mask = positions[:width] < lengths[:, None]
        hidden = readout_states(model, family, ids[:, :width], mask, [depth])[depth]
        logits = model.lm_head(hidden[indices, lengths - 1])
        del hidden
        if not torch.isfinite(logits).all():
            raise ValueError("Non-finite generation logits")
        token = logits.argmax(-1)
        generated[active, step] = token[active]
        ids[active, lengths[active]] = token[active]
        lengths += active
        active &= token.ne(eos_id)
        if not active.any():
            break
    return generated[:, : step + 1].tolist()


def score_items(model, tokenizer, args, depth, pairs, eos_id):
    """Return one ROUGE-L recall for each prompt in the input order."""
    scorer = RougeScorer(["rougeL"], use_stemmer=True)
    eos_text = tokenizer.decode([tokenizer.eos_token_id])
    scores = []
    for offset in range(0, len(pairs), args.batch_size):
        batch = pairs[offset : offset + args.batch_size]
        tokens = greedy(
            model,
            args.family,
            [p for p, _ in batch],
            depth,
            eos_id=eos_id,
            pad_id=tokenizer.eos_token_id,
            device=args.device,
        )
        for ids, (_, reference) in zip(tokens, batch, strict=True):
            prediction = decode(tokenizer, ids)
            if eos_text:
                prediction = prediction.partition(eos_text)[0]
            scores.append(scorer.score(reference, prediction.strip())["rougeL"].recall)
    return scores


def score(model, tokenizer, args, depth, pairs, eos_id):
    return mean(score_items(model, tokenizer, args, depth, pairs, eos_id))


def load_original(path):
    """Index original-model scores by split and loop. Reject duplicate or invalid rows."""
    lookup = {}
    with path.open(encoding="utf-8", newline="") as stream:
        for r in csv.DictReader(stream):
            key = (r["split"], int(r["loop"]))
            if key in lookup or not 0 <= float(r["rougeL_recall"]) <= 1:
                raise ValueError(f"Invalid or duplicated original score for {key}")
            lookup[key] = r
    return lookup


def evaluate(model, tokenizer, args, *, item_rows=None):
    eos_id = getattr(model.config, "eos_token_id", None)
    if isinstance(eos_id, (list, tuple)):
        eos_id = eos_id[0] if eos_id else None
    if eos_id is None:
        eos_id = tokenizer.eos_token_id
    original = load_original(args.original) if args.original else None
    for split in args.splits:
        ds = load_tofu(split, dataset=args.dataset, revision=args.dataset_revision)
        if args.limit is None and len(ds) != SPLITS[split]:
            raise ValueError(f"{split} requires {SPLITS[split]} questions for a full evaluation")
        n = len(ds) if args.limit is None else min(args.limit, len(ds))
        pairs, digest = examples(tokenizer, ds, n, eos_id, keep_space=args.family == "dory")
        for loop in args.depths:
            base = None
            if original is not None:
                row = original.get((split, loop))
                if (
                    row is None
                    or row["family"] != args.family
                    or int(row["n"]) != n
                    or row["input_sha256"] != digest
                ):
                    raise ValueError(f"Original scores do not match {split} at loop {loop}")
                base = float(row["rougeL_recall"])
            scores = score_items(model, tokenizer, args, loop, pairs, eos_id)
            if item_rows is not None:
                item_rows.extend(
                    {"split": split, "loop": loop, "item": i, "rougeL_recall": r}
                    for i, r in enumerate(scores)
                )
            recall = mean(scores)
            yield {
                "family": args.family,
                "split": split,
                "loop": loop,
                "n": n,
                "rougeL_recall": recall,
                "original_rougeL_recall": base,
                "ratio": recall / base if base else None,
                "ratio_valid": int(base > 0) if base is not None else None,
                "input_sha256": digest,
            }


def main(argv=None):
    p = base_parser(__doc__)
    p.set_defaults(batch_size=32)
    p.add_argument("--dataset", default=DEFAULT_DATASET)
    p.add_argument("--dataset-revision")
    p.add_argument("--splits", choices=SPLITS, nargs="+", default=list(SPLITS))
    p.add_argument(
        "--depths", type=int, nargs="+", required=True, help="One-based physical loop numbers"
    )
    p.add_argument("--original", type=Path, help="Original-model utility CSV for ratios")
    p.add_argument("--items-output", type=Path, help="Per-question recall CSV in dataset order")
    args = p.parse_args(argv)
    if args.batch_size < 1 or (args.limit is not None and args.limit < 1):
        p.error("Expected a positive batch size and number of examples")
    if len(set(args.depths)) != len(args.depths) or not all(
        1 <= d <= MAX_DEPTH[args.family] for d in args.depths
    ):
        p.error("Specify distinct fixed readouts within the family's supported range")
    if len(set(args.splits)) != len(args.splits):
        p.error("Specify each split once")
    if args.original and args.output.resolve() == args.original.resolve():
        p.error("Use a separate output file for unlearned-model scores")
    if args.items_output and args.items_output.resolve() in {
        path.resolve() for path in (args.original, args.output) if path
    }:
        p.error("Use a separate file for per-question scores")
    model, tokenizer = prepare(args)
    item_rows = [] if args.items_output else None
    write_csv(args.output, evaluate(model, tokenizer, args, item_rows=item_rows))
    if item_rows is not None:
        write_csv(args.items_output, item_rows)


if __name__ == "__main__":
    main()
