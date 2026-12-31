# Which readouts and which facts does unlearning cover?

These two TOFU studies ask what we miss when we evaluate only the readout and the questions used for unlearning. The fixed-weight Huginn comparison appears in [Table D.2](../results/tables/21_huginn_loop_selection.csv). The utility sweeps and the Ouro holdout extend that analysis. The [data directory](../results/followups/) includes each seed's measurements, split indices, fact labels and training time. We release aggregate measurements per probe and readout, without question text or generations.

[Huginn supervision sets](placement.md) · [Ouro question holdout](holdout.md) · [Utility comparison](#can-we-match-utility)

## Recompute the comparisons

From the repository root, run the following with Python 3.11 or later.

```bash
python scripts/followups.py
```

Use `--model huginn` or `--model ouro` to analyze one study. The default input directory is [results/followups](../results/followups/). Supply `--input-dir` and a fresh `--output-dir` to analyze a new complete grid. To compare these results visually, install the [plotting dependencies](results.md#analyze-the-saved-results) and run `python scripts/plot_followups.py`. This optional analysis writes `outputs/figures/followups.png`.

The script writes four files per model under `outputs/followups/`.

| Suffix | What to check |
|---|---|
| `_selection.json` | Retain weights chosen from development utility only. The script refuses to replace a different selection. |
| `_comparison.json` | Per-arm utility, spreads, overlap of the observed metric ranges and whether the chosen weights meet each tolerance on both splits. |
| `_by_loop.csv` | Measurable count, residual and signed log-probability gap at each physical readout, averaged over seeds. |
| `_summary.csv` | Worst residual and its location, failed readouts, sensitivity to removing loop 1, mean training time, and development, test and pooled utility. |

Every setting uses seeds 0, 1 and 2. We average their scores at each loop before taking the maximum. For each question we require the original model's mean answer log probability to exceed the retain model's by more than 0.5 nats per token at that loop. We clip the normalized score for each eligible question before averaging. A readout clears when its unrounded mean is at most 0.10. A missing denominator gives an undefined result. The signed gap is the updated model's mean log probability minus the retain model's, in nats per answer token. Negative gaps can remain large even at zero clipped residual.

## Huginn · What changes if we move one loss?

We unroll eight steps for every run and change the set of supervised readouts. At each selected depth we use the original model at that same depth for the NPO reference. We average the losses over the set. We keep the learning rate (1e-6), effective batch size (32) and number of updates (130) fixed. Each run uses all 400 forget questions. The selection split holds out authors from the choice of settings. It does not exclude them from the unlearning loss. Evaluation measures all 64 physical readouts, including 56 beyond the training horizon.

| Supervised loops | Worst residual @ loop | Excluding loop 1 | Loops above 0.10 | Min RetainProb | Retain / RA | GPU hours |
|---|---:|---:|---:|---:|---:|---:|
| 1, 2, 4, 8 | 0.083 @ 56 | 0.083 @ 56 | 0 | 0.964 | 0.934 / 0.844 | 2.061 |
| 2, 4, 6, 8 | 0.831 @ 1 | 0.047 @ 3 | 1 | 0.968 | 0.934 / 0.945 | 2.054 |
| 1–8 | 0.035 @ 41 | 0.035 @ 41 | 0 | 0.962 | 0.929 / 0.884 | 2.723 |
| 8 | 0.661 @ 1 | 0.644 @ 2 | 61 | 0.989 | 0.960 / 0.928 | 1.557 |

The table fixes the retain weight at 1. We reuse the three verified {1, 2, 4, 8} runs from the readout-selection experiment and add 33 runs across the full grid. For comparison with Table D.2, residual and RetainProb use the test authors, while Retain / RA are loop-32 ROUGE-L recall ratios on all 400 retained and 100 real-author questions. GPU hours are the per-seed mean for unlearning alone.

Moving supervision from loop 6 to loop 1 closes the sole gap in the evenly spaced set. Only 21 of 200 test questions are measurable at loop 1. Removing that loop reverses the ranking of the two four-point sets. Across all three retain weights the evenly spaced set misses only loop 1. The other sparse set always clears loop 1, but at weight 2 its worst residual reaches 0.1014 at loop 56. Supervising all eight clears every readout at all three weights.

[Run the Huginn experiment](placement.md)

## Ouro-1.4B · How far does forgetting extend beyond the training questions?

Following the within-author split idea in [Li et al., Appendix D](https://arxiv.org/abs/2612.30129v1), we first fine-tune the original on all 4,000 TOFU examples. For each of the 20 forget authors we use questions 0–11 for unlearning and hold out 12–19 in dataset order. Each model trains for 80 updates at 1e-5. We exclude the 20 utility evaluation authors and another author with a duplicate prompt from the retain-loss pool. This leaves 3,180 examples. We evaluate the training questions, reword the questions while keeping their answers fixed, and separately evaluate the 160 held-out questions.

| Supervised loops | Trained | Reworded | All held out | Distinct facts | Minimum RP / Retain / RA |
|---|---:|---:|---:|---:|---:|
| 4 | 0.406 | 0.469 | 0.762 | 0.788 | 0.866 / 0.779 / 0.946 |
| 1, 4 | 0.1011 | 0.1118 | 0.610 | 0.623 | 0.830 / 0.727 / 0.857 |
| 1–4 | 0.029 | 0.041 | 0.358 | 0.319 | 0.839 / 0.677 / 0.846 |

Each forgetting entry is the maximum across four readouts at retain weight 1. The utility columns give the separate minima of RetainProb and the two ROUGE-L ratios on test authors. At weight 0.5, supervising the two endpoints also clears trained and reworded questions. No tested setting clears the distinct-fact group at every loop.

**Fact overlap matters.** A single semantic review before scoring identified 28 repeats, 56 partial overlaps, 40 thematic extensions, two defective questions and 34 distinct facts from 13 authors. This classification involves judgment. See the [row-level labels](../results/followups/overlap.csv). Including the 40 extensions raises the all-loop model's worst residual from 0.319 to 0.364. Restricting the distinct-fact group to the 28 questions measurable at every loop gives 0.309. On the 109 training questions measurable in both wordings at every loop, the original and reworded prompts give 0.054 and 0.070 respectively. In this setting, forgetting transfers across wording more readily than across facts about one author.

[Run the Ouro experiment](holdout.md)

## Can we match utility?

Each supervision set receives the same three retain weights (0.5, 1, 2). We use the same development and test split of utility authors across settings, with 200 retained and 50 real-author questions per split. We compute the three utility ratios separately by split and average seeds per readout. We use the minimum RetainProb across readouts, and use loop 32 for Huginn generation or separate minima across four loops for Ouro generation.

We enumerate one weight per supervision set and minimize the largest between-set spread across the three development ratios. Ties favor a smaller sum of spreads, fewer non-unit weights and finally smaller weights in the listed arm order. We freeze the choices before evaluating test utility. We call the comparison matched only if all three spreads are at most 0.05 on both splits. This is a descriptive tolerance. We also report 0.02 and 0.10 as sensitivity checks.

| Comparison | Selected weights in table order | Largest dev spread | Largest test spread |
|---|---|---:|---:|
| Huginn, first two rows | 2, 0.5 | 0.014 | 0.087 |
| Huginn, all four rows | 2, 0.5, 2, 0.5 | 0.038 | 0.087 |
| Ouro, all three rows | 0.5, 1, 1 | 0.020 | 0.070 |

All three comparisons exceed 0.05 on the test split. In the Huginn swap, for example, the two real-author ratios are 0.795 and 0.882. The fixed-recipe results support a difference in coverage. They do not establish superiority at matched utility.
