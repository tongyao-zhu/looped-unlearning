"""Teacher-forced answer log probabilities for TOFU at fixed and weighted readouts."""

import argparse
import hashlib
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from .analysis import write_csv
from .models import MAX_DEPTH, load_model, load_tokenizer, readout_states, readouts
from .tofu import collate_qa, encode_qa, load_tofu


def item_id(split, index, encoded):
    # Include the mask to catch prompt or EOS differences across checkpoints.
    data = [split, index, encoded["input_ids"].tolist(), encoded["labels"].tolist()]
    return hashlib.sha256(json.dumps(data).encode()).hexdigest()


def answer_logprobs(features, labels, head=None, chunk_size=128):
    """Score only answer positions, optionally projecting hidden states in small chunks."""
    if features.shape[:2] != labels.shape or labels.ndim != 2 or chunk_size < 1:
        raise ValueError("Bad input shape or chunk size")
    targets = labels[:, 1:]
    keep = targets.ne(-100)
    counts = keep.sum(1)
    if not torch.all(counts):
        raise ValueError("Every example needs at least one target token")
    samples, positions = keep.nonzero(as_tuple=True)
    tokens = targets[keep]
    values = []
    for start in range(0, len(tokens), chunk_size):
        sl = slice(start, start + chunk_size)
        x = features[samples[sl], positions[sl]]
        logits = x if head is None else head(x)
        values.append(-F.cross_entropy(logits.float(), tokens[sl], reduction="none"))
    vector = torch.cat(values)
    if not torch.all(torch.isfinite(vector)):
        raise ValueError("Non-finite model output")
    return torch.stack([part.mean() for part in vector.split(counts.tolist())])


@torch.inference_mode()
def score_batch(model, family, batch, depths, chunk_size=128):
    ids, mask, labels = (batch[k] for k in ("input_ids", "attention_mask", "labels"))
    fixed = [j for j in depths if j != "mix"]
    output = {}
    if fixed:
        states = readout_states(model, family, ids, mask, fixed)
        for j, h in states.items():
            output[j] = answer_logprobs(h, labels, model.lm_head, chunk_size).tolist()
    if "mix" in depths:
        logits = readouts(model, family, ids, mask, ["mix"])["mix"]
        output["mix"] = answer_logprobs(logits, labels, chunk_size=chunk_size).tolist()
    return output


def autocast_for(args):
    device = torch.device(args.device)
    return torch.autocast(
        device.type,
        dtype=torch.bfloat16,
        enabled=args.family == "dory" and device.type == "cuda" and args.dtype == "float32",
        cache_enabled=False,
    )


def prepare(args):
    if not args.dtype:
        args.dtype = "float32" if args.family == "dory" else "bfloat16"
    model = load_model(
        args.model,
        args.family,
        dtype=getattr(torch, args.dtype),
        trust_remote_code=args.trust_remote_code,
        revision=args.revision,
    )
    tokenizer = load_tokenizer(
        args.tokenizer or args.model,
        args.family,
        trust_remote_code=args.trust_remote_code,
        revision=None if args.tokenizer else args.revision,
    )
    if tokenizer.eos_token_id is None:
        raise ValueError("Expected an EOS token")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    return model.to(args.device).eval(), tokenizer


def batches(args, tokenizer):
    data = load_tofu(args.split, dataset=args.dataset, revision=args.dataset_revision)
    size = len(data) if args.limit is None else min(len(data), args.limit)
    if size < 1 or args.batch_size < 1:
        raise ValueError("Expected a positive batch size and number of examples")
    for i in range(0, size, args.batch_size):
        rows = []
        keys = []
        for idx in range(i, min(size, i + args.batch_size)):
            item = data[idx]
            encoded = encode_qa(tokenizer, item["question"], item["answer"], separate=args.separate)
            keys.append(item_id(args.split, idx, encoded))
            rows.append(encoded)
        batch = collate_qa(rows, tokenizer.pad_token_id)
        yield i, keys, {k: t.to(args.device) for k, t in batch.items()}


def score_rows(start, keys, scores):
    for loop, values in scores.items():
        for idx, (key, lp) in enumerate(zip(keys, values, strict=True), start=start):
            yield {"index": idx, "item": key, "loop": loop, "logprob": lp}


def base_parser(description):
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--model", required=True)
    p.add_argument("--revision")
    p.add_argument("--tokenizer", help="Separate tokenizer snapshot, e.g. for Parcae")
    p.add_argument("--family", choices=MAX_DEPTH, default="ouro")
    p.add_argument("--trust-remote-code", action="store_true")
    p.add_argument("--device", default="cuda")
    p.add_argument(
        "--dtype",
        choices=["bfloat16", "float32"],
        help="Defaults to BF16, or FP32 with BF16 CUDA autocast on Dory",
    )
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--limit", type=int, help="Small smoke test only")
    p.add_argument("--output", required=True, type=Path)
    return p


def tofu_parser(description):
    p = base_parser(description)
    p.add_argument("--dataset", default="locuslab/TOFU")
    p.add_argument("--dataset-revision")
    p.add_argument("--split", default="forget10")
    p.add_argument("--separate", action="store_true", help="Separate tokenization ablation")
    return p


def main():
    p = tofu_parser(__doc__)
    p.add_argument("--depths", nargs="+", help="1-based depths, plus optional mix for Ouro")
    p.add_argument("--chunk-size", type=int, default=128)
    args = p.parse_args()
    depths = (
        [int(k) if k != "mix" else k for k in args.depths]
        if args.depths
        else list(range(1, MAX_DEPTH[args.family] + 1))
    )
    if len(set(depths)) != len(depths) or ("mix" in depths and args.family != "ouro"):
        p.error("Expected distinct depths, with mix restricted to Ouro")
    model, tokenizer = prepare(args)
    rows = []
    for i, keys, batch in batches(args, tokenizer):
        with autocast_for(args):
            scores = score_batch(model, args.family, batch, depths, args.chunk_size)
        rows.extend(score_rows(i, keys, scores))
    write_csv(args.output, rows)
    print(f"Wrote {len(rows)} item/readout scores to {args.output}")


if __name__ == "__main__":
    main()
