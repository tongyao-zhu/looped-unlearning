"""TOFU splits, answer boundaries and padding shared by training and evaluation."""

from pathlib import Path

import torch
from torch.nn.utils.rnn import pad_sequence

IGNORE_INDEX = -100
DEFAULT_DATASET = "locuslab/TOFU"
TOFU_REVISION = "324592d84ae4f482ac7249b9285c2ecdb53e3a68"


def load_tofu(split="forget10", *, dataset=DEFAULT_DATASET, revision=None):
    """Read one named configuration of TOFU or a local directory of <split>.jsonl files."""
    from datasets import load_dataset

    path = Path(dataset).expanduser()
    if path.is_dir() and (path / f"{split}.jsonl").is_file():
        if revision is not None:
            raise ValueError("A revision is only meaningful for a Hub dataset")
        rows = load_dataset("json", data_files=str(path / f"{split}.jsonl"), split="train")
    else:
        if dataset == DEFAULT_DATASET and revision is None:
            revision = TOFU_REVISION
        rows = load_dataset(str(dataset), name=split, split="train", revision=revision)
    if not len(rows) or not {"question", "answer"}.issubset(rows.column_names):
        raise ValueError(f"{split!r} must contain question and answer columns and at least one row")
    return rows


def load_tokenizer(path, family="ouro", *, trust_remote_code=False, revision=None):
    """Use the same tokenizer for original, retain and unlearned checkpoints."""
    from .models import load_tokenizer as family_tokenizer

    tok = family_tokenizer(path, family, trust_remote_code=trust_remote_code, revision=revision)
    if tok.eos_token_id is None:
        raise ValueError("TOFU scoring requires an EOS token")
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    return tok


def prompt(question):
    """Include the space after 'Answer:' in both the prompt and the joint string."""
    return f"Question: {question}\nAnswer: "


def encode_qa(tokenizer, question, answer, *, max_length=512, separate=False):
    """Reproduce the paper's joint tokenization. Use separate=True only for the ablation."""
    if max_length < 1 or tokenizer.eos_token_id is None:
        raise ValueError("Expected a positive length and an EOS token")
    prefix = prompt(question)
    options = {"add_special_tokens": True, "truncation": True, "max_length": max_length}
    prompt_ids = tokenizer(prefix, **options)["input_ids"]
    if separate:
        answer_ids = tokenizer(answer, add_special_tokens=False)["input_ids"]
        ids = (prompt_ids + answer_ids)[:max_length]
    else:
        ids = tokenizer(prefix + answer, **options)["input_ids"]
    # The historical sequence cap applies before appending EOS.
    if not ids or ids[-1] != tokenizer.eos_token_id:
        ids = [*ids, tokenizer.eos_token_id]
    if len(ids) <= max(1, len(prompt_ids)):
        raise ValueError("No supervised token after the prompt. Check the tokenizer and length.")
    input_ids = torch.tensor(ids, dtype=torch.long)
    labels = input_ids.clone()
    # A boundary merge can mask the first answer token in the joint encoding.
    labels[: len(prompt_ids)] = IGNORE_INDEX
    return {"input_ids": input_ids, "labels": labels, "attention_mask": torch.ones_like(input_ids)}


def collate_qa(rows, pad_token_id, *, padding_side="right"):
    """Pad a batch. Labels, not attention masks, determine which targets are scored."""
    if not rows or pad_token_id is None or padding_side not in ("left", "right"):
        raise ValueError("Pass a nonempty batch, a pad token ID and 'left' or 'right'")

    def padded(field, value):
        seq = [row[field] for row in rows]
        if padding_side == "left":
            seq = [x.flip(0) for x in seq]
        batch = pad_sequence(seq, batch_first=True, padding_value=value)
        return batch.flip(1) if padding_side == "left" else batch

    ids = padded("input_ids", pad_token_id)
    return {
        "input_ids": ids,
        "attention_mask": ids.ne(pad_token_id),
        "labels": padded("labels", IGNORE_INDEX),
    }
