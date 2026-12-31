# Where should we supervise Huginn?

We fix the last training loop at 8 and move one loss from loop 6 to loop 1.
The comparison holds the number of supervised readouts at four. Two more
settings measure what we gain by supervising all eight loops or the last
loop alone. We evaluate every integer loop from 1 through 64.

| Arm | Supervised physical loops | Question |
| --- | --- | --- |
| `1-2-4-8` | 1, 2, 4, 8 | Does direct supervision cover the first readout? |
| `2-4-6-8` | 2, 4, 6, 8 | What changes if we move that loss to loop 6? |
| `1-2-3-4-5-6-7-8` | 1 through 8 | Does filling in every intermediate readout help? |
| `8` | 8 | How far does a single loss transfer? |

To reproduce the [comparison](followups.md) from the saved tables,
run `python scripts/followups.py --model huginn`. No model is required.

## Inspect a new training run

Run the following from the repository root. The default prints the plan
without creating files, loading models or fetching data.

```bash
python scripts/run_placement.py --dry-run \
  --arms 1-2-4-8 2-4-6-8 --retain-weights 1 --seeds 0 \
  --references checkpoints/original checkpoints/retain
```

Supply a matched pair of local Huginn snapshots. The original learned full
TOFU and the retain reference learned retain90. Both start from the same
[pinned Huginn model](models.md) and use loop 32 for five epochs at a learning
rate of 3e-6. Omitting `--references` adds both fine-tunes to the plan.

## Run the study

Install the [training dependencies](training.md) and expose one CUDA GPU.
Review the model code first. `--execute` enables custom Transformers code.
Use a new output directory and allow storage for one complete FP32
checkpoint per run. The full grid saves 36 unlearned models, about 514 GB
for weights alone. Training the two references adds two more checkpoints.

```bash
python scripts/run_placement.py --execute \
  --references checkpoints/original checkpoints/retain \
  --output-dir runs/placement

python scripts/followups.py --model huginn \
  --input-dir runs/placement/followups --output-dir outputs/placement
```

For only the fixed comparison, add `--retain-weights 1` to the training
command. This gives 12 runs. The per-seed tables support partial grids.
The second command requires all 36 runs for utility matching.

To use local TOFU data, pass `--dataset DIRECTORY` with the five ordered
JSONL splits `full`, `retain90`, `forget10`, `retain_perturbed`
and `real_authors_perturbed`. Preserve the benchmark order, including
the first 400 retain90 items and their matching retain_perturbed entries.

## Training and evaluation

Every run starts from the same original. At each selected loop we compare
the summed forget-answer log probability against its frozen original value
at that loop. We average the NPO losses over the selected loops, then add
the mean retain NLL at those same loops multiplied by the retain weight.
The [recipe](../configs/huginn_placement.yaml) uses beta 0.1, FP32 parameters
with BF16 autocast, AdamW at 1e-6 and 130 updates. We accumulate 32
single-example microbatches per full update. The schedule warms up for
12 steps before linear decay. We run seeds 0, 1 and 2 at each retain
weight of 1, 0.5 and 2.

- **Forgetting.** We read the coda at each physical step of one 64-loop
  trajectory per question. We compute residual knowledge on questions
  where the original exceeds the retain reference by more than 0.5
  nats per answer token. The two signed gap columns measure updated minus
  retain log probability on measurable questions and on all questions
  in the same split. The exporter requires at least 20 measurable development
  questions at every loop. The original study had 21 measurable test
  questions at loop 1. Compare the worst residual over 1–64 with the worst
  over 2–64 to see how much the result depends on this readout.
- **Utility.** RetainProb divides the sum of exponentiated mean answer log
  probabilities by the same sum for the original model. We evaluate it
  at all 64 loops. At loop 32 we also compute greedy ROUGE-L recall ratios
  on retained and real-author questions. [Table D.2](../results/tables/21_huginn_loop_selection.csv)
  uses the pooled generation scores on 400 and 100 questions, respectively.
  For utility matching we use the [author splits](../results/followups/splits.json)
  to select weights on development data and verify them on test data.
  All forget10 questions and the full retain90 sampling pool remain available
  during training. The holdout applies to selection.
- **Aggregation.** The analysis averages seeds at each loop before taking
  extrema. It writes the chosen retain weights before checking test utility.
  The declared tolerance is 0.05 for each of the three utility ratios on both
  splits. The [study results](followups.md) distinguish fixed-weight comparisons
  from comparisons that meet this criterion.

## Files and reproducibility

`placement.json` records the grid. Each run saves the model and training
record under `models/` and numeric per-question measurements under
`scores/`. The exporter checks the recipe, step count, input digests and
generation denominators. It writes `huginn.csv`, `utility.csv` and
`runs.csv` under `followups/`. To rebuild those files from a completed
run without launching a model, use

```bash
python scripts/run_placement.py --export-only --output-dir runs/placement
```

The paper reused the three existing {1, 2, 4, 8} runs at weight 1. The
portable launcher trains every selected run afresh. The trainer reports
unlearning time separately from the original-score cache, evaluation and
serialization. Fresh fine-tuning, numerical kernels, library versions and
sampling order can affect scores and timing. We checked the reduction
against the archived per-question measurements for all 36 runs. The
portable end-to-end training has yet to be repeated on this grid.
