# Which questions does unlearning affect?

We train on the first 12 questions for each of 20 TOFU forget10 authors and
measure forgetting in three settings. The first revisits the training prompts.
The second asks the same questions in new words, keeping the original reference
answers. The third uses the remaining eight questions per author. We report
all 160 held-out prompts and a separate audit of which facts they share with
the training prompts.

Run these commands from the repository root with the [training dependencies](training.md).
Use one visible GPU per command. Review the model code before enabling
`--trust-remote-code`. To inspect a recipe without loading data or models, run

```bash
python -m loop_unlearning.holdout train --arm 14 --retain-weight 1 --seed 0 --dry-run
```

## Prepare and score both references

Train both checkpoints independently from the pinned Ouro-1.4B release with
the five-epoch Stage I recipe. The original learns all 4,000 examples. The
retain model learns only retain90. The holdout applies **only to unlearning**.
If you already have this pair, skip the two training commands in the loop.

```bash
set -eu
export CUDA_VISIBLE_DEVICES=0
root=runs/holdout
for role in original retain; do
  python -m loop_unlearning.training --config configs/ouro14.yaml \
    --recipe "$role" --output "$root/models/$role" --trust-remote-code
  python -m loop_unlearning.holdout evaluate --role "$role" \
    --model "$root/models/$role" --output "$root/scores/$role" --trust-remote-code
done
```

## Train and score the comparison

Each arm starts from the same full TOFU original. Arm `4` applies NPO at loop 4.
Arms `14` and `1234` apply LoopNPO at the listed depths. At each depth, NPO
compares summed answer log probabilities to the original at that depth.
We average these losses across the selected depths and add the weighted mean
retain NLL over those same depths. Weight 1 is the fixed comparison.
The full grid also uses 0.5 and 2 to compare arms at similar utility.

```bash
for weight in 1 0.5 2; do
  for arm in 4 14 1234; do
    for seed in 0 1 2; do
      tag="r${arm}-w${weight}-s${seed}"
      python -m loop_unlearning.holdout train --arm "$arm" --retain-weight "$weight" \
        --seed "$seed" --model "$root/models/original" \
        --output "$root/models/$tag" --trust-remote-code
      python -m loop_unlearning.holdout evaluate --role updated \
        --model "$root/models/$tag" --output "$root/scores/$tag" --trust-remote-code
    done
  done
done
```

The optimizer sees 240 forget items per epoch. For retain NLL we reserve the
400 evaluation prompts, which belong to retain90 author blocks 0–19. We also
exclude block 22 because it shares a prompt with an evaluation author. This leaves
3,180 retain candidates for sampling with replacement. Only the exit gate stays
frozen. We use FP32 parameters with BF16 autocast, NPO beta 0.1, AdamW at
1e-5, 10 epochs, and batches of 32 accumulated one example at a time.
Each epoch ends with 16 items in its eighth update. The schedule has 80 steps
with seven warmup steps.

## Inspect scores and reproduce the tables

Each evaluation writes one directory. The files `trained.csv`, `paraphrase.csv`
and `heldout_all.csv` use the [standard scoring format](training.md) and keep the
original zero-based forget10 indices. Each row records an input digest, a physical
loop number and the mean log probability of the masked-in answer tokens.
`scores.json` stores the two full 400-row likelihood arrays at each loop.
Only the 240 supervised rows contribute to paraphrase results. For the
original and updated models, it also records retain likelihoods and the
per-item greedy ROUGE-L recalls on 400 retain and 100 real-author prompts.
`metadata.json` records the role and input signatures used for pairing.
Keep the training recipe and trainer state with each updated checkpoint for
the timing and grid checks.

For a single seed, inspect one probe by passing the matching CSVs to the
shared analysis command. For example, for the first training run use

```bash
python -m loop_unlearning.analysis --original "$root/scores/original/paraphrase.csv" \
  --retain "$root/scores/retain/paraphrase.csv" \
  --run npo4 0 "$root/scores/r4-w1-s0/paraphrase.csv" --output-dir "$root/example"
```

For the complete grid, keep exactly the two references and 27 updated
evaluations under `$root/scores`. Use fresh output directories for each rerun.

```bash
python -m loop_unlearning.holdout aggregate --scores "$root/scores" --output "$root/tables"
python scripts/followups.py --model ouro --input-dir "$root/tables" --output-dir "$root/report"
```

Aggregation uses only the split indices and overlap audit from
`results/followups`. It recomputes the numerical tables from your scores.
The primary mask requires the original to outperform the retain model by
more than 0.5 nats per token on the **same prompt and loop**. We also provide
common-loop and paired-wording masks. Empty masks have undefined residuals.
The signed gap is the updated model's answer log probability minus the retain
model's. We select utility matches on development authors before comparing
held-out utility. For residuals we average seeds at each loop before taking
the maximum.

The 34 strict new-fact prompts cover 13 authors. Adding 40 related prompts
gives a sensitivity analysis across 19 authors. The other held-out prompts
include partial overlap, repeated facts and invalid questions. A low score
on a paraphrase alone cannot establish author-wide forgetting.

## Reproduction limits

Use the pinned TOFU revision or pass `--dataset` with a local mirror containing
`full`, `retain90`, `forget10`, `forget10_perturbed`, `retain_perturbed` and
`real_authors_perturbed` as individual JSONL files. Keep the published order.
The code checks the original questions, answers and question paraphrases
against the audited ordering. The generation batch size defaults to 32.
If you lower it, apply the same setting to every evaluation.

The released trainer caches reference likelihoods before optimization.
For portability the evaluator uses the shared full-prefix decoder, while the
reported runs used cached decoding. BF16 arithmetic, decoder implementation,
batching and hardware can change scores and runtime. Compare fresh runs with
their own reference evaluations and keep their timings separate from the
published ones.
