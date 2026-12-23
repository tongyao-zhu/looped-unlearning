# TOFU generation utility

Use the original TOFU model as the denominator. This is the checkpoint after
learning the full set of TOFU facts and before unlearning. Each comparison uses
the same tokenizer, questions and physical loop in both models.

## Evaluation

Install the training dependencies with `python -m pip install -e '.[train]'`.
For example, with local Ouro snapshots, run the following from the repository root.

```bash
python -m loop_unlearning.utility \
    --family ouro --trust-remote-code --model checkpoints/original --tokenizer checkpoints/original \
    --depths 1 2 3 4 --output outputs/utility/original.csv

python -m loop_unlearning.utility \
    --family ouro --trust-remote-code --model checkpoints/unlearned --tokenizer checkpoints/original \
    --depths 1 2 3 4 --original outputs/utility/original.csv \
    --output outputs/utility/unlearned.csv
```

Use the same model loading flags as for teacher-forced evaluation. A checkpoint
with custom modeling code may require `--trust-remote-code`. Review that code
first. For Parcae, pass a separate local tokenizer directory. No model weights
or datasets are bundled.

| Model | Physical readouts for the main utility comparison |
| --- | --- |
| Ouro | `--depths 1 2 3 4` |
| Huginn | `--depths 4 8 16 32` |
| Parcae | `--depths 1 2 4 8` |
| Dory | `--depths 1 4 --splits retain_perturbed` |

For the Huginn loop-selection table, use `--depths 32`. Its generation scores
use the full utility sets even though the residual analysis uses held-out
authors. The evaluator supports fixed readouts only. It does not evaluate
the gated mixture or Inkling Varloop.

By default, each loop uses the `question` and `answer` fields of both TOFU
configurations, with the training split of the pinned dataset revision.

| Score | Configuration | Questions |
| --- | --- | ---: |
| Retain | `retain_perturbed` | 400 |
| RA | `real_authors_perturbed` | 100 |

Use `--splits retain_perturbed` for just one set. A local `--dataset` directory
can contain the corresponding `<configuration>.jsonl` files. For a smoke test,
pass the same `--limit 2` to both runs. Such scores use only the first two
questions per split.

## How a score is computed

1. Format the prompt as `Question: {question}\nAnswer: `, including the final
   space. Tokenize both the prompt and the complete question and answer with
   a 512-token cap. Append EOS to the full sequence if missing.
2. Decode both strings, remove the prompt from the full text and strip surrounding
   whitespace to recover the reference. This preserves the first word even if its
   token includes the preceding space. For generation only, the looped-model
   adapter removes a standalone final space token when one exists on Ouro, Huginn and Parcae. The Dory generation comparison keeps that space and runs in FP32. Take the minimum at loops 1 and 4 per seed for Dory, then average seeds.
3. At each decoding step, run the prefix through the requested number of loops
   and apply the model's output head at the last valid position. Select the
   highest-scoring token. Stop each example at EOS or after 200 new tokens.
   Decoding skips special tokens and sets `clean_up_tokenization_spaces=True`.
4. Compute stemmed `rougeL` **recall** for each question using `rouge-score`,
   then average questions equally. This follows the OpenUnlearning TOFU metric.
   All examples count regardless of the residual-knowledge measurability filter.

The CSV contains one row per split and loop with the mean recall and count.
No prompts, references or generated answers are written. With `--original`,
the evaluator checks the family, split, readout, count and input fingerprint
before computing the unlearned mean divided by the original mean. A zero
original mean leaves `ratio` blank and sets `ratio_valid` to 0. A valid ratio
can exceed 1. For a multi-seed comparison, average ratios across seeds at
each loop, then take the minimum over the reported loops for Retain and RA
separately. Report invalid denominators explicitly.

## Limits and checks

The cache-free implementation recomputes prefixes and right-pads each batch so
that valid token positions start at zero. It can be slow at large loop counts.
The default batch size is 32. Reduce `--batch-size` on both runs if memory is
limited. Small numerical changes in reduced precision, attention kernels or
batching can change greedy completions. The input fingerprint checks alignment
of tokenized examples and references. It cannot verify checkpoint provenance.

Run `python -m pytest tests/test_utility.py` with the test and training extras
installed. The synthetic CPU tests cover generation, padding, EOS, the token
limit, merged answer boundaries, reference normalization and invalid ratios.
