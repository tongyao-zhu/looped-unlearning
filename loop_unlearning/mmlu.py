"""Zero-shot MMLU on Ouro with four cyclic answer orders, as in the full evaluation."""

import hashlib
import json
from collections import Counter

import torch

from .analysis import write_csv
from .evaluation import base_parser, prepare
from .models import readout_states

REVISION = "c30699e8356da336a370243923dbaf21066bb9fe"
EXPECTED = "89e6df4252d684184398cd2bd26101dd2c56974cd12687afee41e159ae35215a"


def prompt(row, rotation):
    choices = row["choices"]
    if len(choices) != 4 or row["answer"] not in range(4) or rotation not in range(4):
        raise ValueError("Expected four options and zero-based answer and rotation")
    subject = row["subject"].replace("_", " ")
    options = "".join(f"{c}. {choices[(i - rotation) % 4]}\n" for i, c in enumerate("ABCD"))
    return (
        (
            f"The following are multiple choice questions (with answers) about {subject}.\n\n"
            f"{row['question']}\n{options}Answer:"
        ),
        (row["answer"] + rotation) % 4,
    )


def verify_tokenizer(tok, rows):
    """Fingerprint all unpadded prompts against the recorded Ouro evaluation."""
    digest = hashlib.sha256()
    for rotation in range(4):
        for i in range(0, len(rows), 128):
            texts = [prompt(r, rotation)[0] for r in rows[i : i + 128]]
            sequences = tok(texts, truncation=False, padding=False).input_ids
            digest.update(json.dumps(sequences).encode())
    if digest.hexdigest() != "47f71e336c584ed45dfd4c6dac7d34e50b08d7cb88c9f784fa8e105fe6b3c55e":
        raise ValueError("Prompt tokenization differs from the recorded Ouro evaluation")


def dataset():
    from datasets import load_dataset

    rows = list(load_dataset("cais/mmlu", "all", split="test", revision=REVISION))
    content = [
        [i, r["question"], r["choices"], r["answer"], r["subject"]] for i, r in enumerate(rows)
    ]
    digest = hashlib.sha256(
        json.dumps(content, ensure_ascii=False, sort_keys=True).encode()
    ).hexdigest()
    if len(rows) != 14042 or digest != EXPECTED:
        raise ValueError("Dataset content or order differs from the 14,042-question evaluation")
    return rows


@torch.inference_mode()
def measure(model, tok, rows, batch_size, device):
    tok.padding_side = "left"
    sequences = [tok(" " + c, add_special_tokens=False).input_ids for c in "ABCD"]
    letters = [seq[0] for seq in sequences if len(seq) == 1]
    if letters != [330, 389, 340, 422]:
        raise ValueError("Expected the four recorded Ouro answer tokens")
    counts = Counter()
    subset = []
    for r in rows:
        counts[r["subject"]] += 1
        subset.append(counts[r["subject"]] <= 25)
    result = []
    for k in range(4):
        correct = {j: [] for j in range(1, 5)}
        longest = 0
        for i in range(0, len(rows), batch_size):
            prompts, targets = zip(*(prompt(row, k) for row in rows[i : i + batch_size]))
            x = tok(list(prompts), padding=True, truncation=False, return_tensors="pt").to(device)
            if not x.attention_mask[:, -1].all():
                raise ValueError("Left padding required")
            longest = max(longest, x.input_ids.size(1))
            if longest > 2048:
                raise ValueError("A prompt exceeds 2048 tokens. This protocol forbids truncation.")
            states = readout_states(model, "ouro", x.input_ids, x.attention_mask, [1, 2, 3, 4])
            for j, h in states.items():
                values = model.lm_head(h[:, -1:, :])[:, 0, letters]
                if not torch.isfinite(values).all():
                    raise ValueError("Non-finite answer scores")
                pred = values.argmax(1).tolist()
                correct[j].extend(a == b for a, b in zip(pred, targets, strict=True))
        for j, hits in correct.items():
            result.append(
                {
                    "loop": j,
                    "rotation": k,
                    "n": len(hits),
                    "correct": sum(hits),
                    "subset_n": sum(subset),
                    "subset_correct": sum(a and b for a, b in zip(hits, subset, strict=True)),
                    "max_length": longest,
                }
            )
    return result


def main():
    p = base_parser(__doc__)
    p.set_defaults(batch_size=16)
    a = p.parse_args()
    if a.family != "ouro" or a.batch_size < 1 or (a.limit is not None and a.limit < 1):
        p.error("Use Ouro with positive batch size and limit")
    rows = dataset()
    model, tokenizer = prepare(a)
    if a.limit is None:
        verify_tokenizer(tokenizer, rows)
    result = measure(model, tokenizer, rows[: a.limit], a.batch_size, a.device)
    write_csv(a.output, result)
    print(f"Wrote {len(result)} loop/order counts for {result[0]['n']} questions.")


if __name__ == "__main__":
    main()
