# From paper to code

The numbered files in [results/tables](../results/tables/) follow the main paper and its publication appendix. Run `python scripts/tables.py` to render the 23 CSV snapshots as Markdown. These preserve printed precision, including the signs of changes, missing cells and the asterisks on single-seed timing measurements. The unrounded data used for independent calculations live outside that directory.

[Figure and table inputs](results.md) identifies the CSV behind each plot. To investigate a value, start with the experiment in the following table.

| Paper | Question | What can be run here |
| --- | --- | --- |
| §2, Figure 2 | What fraction of the answer advantage remains? | [Paired scoring](../loop_unlearning/metrics.py) with per-question clipping, a signed diagnostic and optional common items |
| §3.1–3.2, Figures 1 and 3 | How much transfer does each objective produce? | [Training](training.md) for 16 fixed-loop configurations, [answer scoring and full MMLU](evaluation.md), [saved measurements](../results/seeds/ouro26.csv) |
| §3.3–3.4, Tables 1–2 | Does the weighted output or the way facts were taught change coverage? | Mixture recipes and fine-tuning variants in [the training guide](training.md) |
| §3.5, Figure 4 | Does the gap extend to knowledge acquired before fine-tuning? | [WMDP-Bio and MMLU aggregates](../results/wmdp.csv) and plotting. No restricted training text or WMDP training pipeline. |
| §4.1, Figure 5 | How does transfer vary by model? | [Readout adapters](models.md) for Ouro, Huginn, Parcae and Dory. The [matrix data](../results/families.csv) also include Inkling Varloop. |
| §4.2, Figure 6 | What changes when we untie decoder weights? | Decoder-copy routing, core-only recipes and [training curves](../results/weight_tying.csv). The large run used memory optimizations outside this release. |
| §4.3, Figures 7–8 | Which uses of the updated block matter? | [Block replay and state transplants](evaluation.md#block-substitution-and-state-transplant) and the Dory matched-question swap primitive |
| §4.4, Figure 9 | Does reducing dependence on the previous state improve transfer? | [Gate and perturbation kernels](interventions.md) and [the 20-setting sweep](../results/reinjection.csv). The full LoopedLM-P2 loader and sweep runner are external. |
| §4.5, Table 3 | Can a larger update substitute for broader supervision? | [Parameter scaling](interventions.md) and [the measured utility costs](../results/scaling.csv) |
| §5.1, Table 4 | Does full supervision clear all evaluated readouts? | Four training configurations and [Huginn and Parcae per-seed scores](../results/seeds/coverage.csv) |
| §5.2, Figure 10 | Which loops should we supervise? | [Huginn selection](evaluation.md#huginn-author-split), [per-loop measurements](../results/huginn.csv) and [dev/test comparison](../results/seeds/huginn_search.csv) |

## Follow-up experiments

The [supervision placement and question holdout studies](followups.md) expand the analysis of LoopNPO. Their training grids, scores and utility checks are separate from the numbered paper tables. Run `python scripts/followups.py` to analyze both. The [Huginn](placement.md) and [Ouro](holdout.md) guides describe how to start new runs.

## Reading the appendix

| Tables | Contents | Interpretation |
| --- | --- | --- |
| 5–7 | Model sizes, training schedules, measurable counts | Widths and parameter counts describe dense models. The appendix gives separate counts for the sparse Inkling model. |
| 8–9 | Common questions, ranking and generation | The 224 questions also satisfy a ranking condition at every loop. Intersecting the four measurable sets alone leaves 359 questions. |
| 10–11 | Ouro objectives and WMDP accuracy | The `mmlu_n` column distinguishes the 14,042-question test from the 1,425-question subset in Table 10. |
| 12–14 | Families, matched Parcae, Inkling Base | The Base checkpoint has three passes. Figure 5 instead uses the five-readout variable-loop research model. |
| 15–19 | Sharing, re-injection, matched architectures and agreement | The gain experiment uses random Gaussian perturbations with 5% root-mean-square norm. See [the implementation](interventions.md). Parcae's agreement row uses a pretrained model. |
| 20–23 | Scaling, compute matching and loop selection | Table 23 gives held-out residuals and loop-32 generation utility. Asterisks indicate seed 0 only for GPU time. |

## What the offline audit verifies

- **Ouro-2.6B.** [The compressed CSV](../results/seeds/ouro26_logprobs.csv.gz) contains 400 ordinal question IDs per readout, four readouts, the two reference scores, and 49 evaluation columns. Each model column contains a mean log probability in nats per answer token. A name such as `NPO4_s0` identifies the method, training loop and seed. No prompts or answer strings are included.
- **Original measurements and matched repeats.** The `paper_residual` column records the transfer plot. Only NPO@4 reuses the original three checkpoints for full MMLU. The other 46 runs are matched repeats. The script verifies `paired_residual` against the per-question records and recomputes accuracy changes from integer counts. All 64 decisions at the 0.10 threshold agree after averaging the relevant seeds. Individual repeat scores can differ.
- **Huginn and Parcae.** Table 4 uses the full forget split and four specified readouts. In `coverage.csv`, `last` identifies the Table 4 baseline and `study_last` the separate Huginn selection baseline. Restrict each protocol to its own split. For the held-out 64-loop test, dense Huginn supervision gives a maximum mean residual of 0.00497. For Parcae the dense run covers all eight loops. The archived last-loop comparison is available only at 1, 2, 4 and 8.
- **Huginn selection.** The expanded comparison includes 5, 6 and 7. Loop 7 is the shallowest fourth target to pass on the development split, yet fails on the held-out split. The trial with loop 8 passes both. The procedure tests a finite list of choices. There is no guarantee that a choice will generalize across authors.

## Precision and scope

The manuscript rounds some entries twice. For example, the underlying GradDiff@2 score at loop 4 is about 0.1248. Table 10 prints 0.13. Use the unrounded measurements for all decisions. Table 1 has a separate [aggregation-order discrepancy](results.md#reproducing-the-figures-and-tables) in Mixture SimNPO's Retain score.

The release provides a portable training implementation and the saved measurements used to audit it. Replotting a measurement does not constitute an independent training run. Exact reruns of the mixed-depth Dory and Inkling training procedures, the full IFM pipeline and every appendix ablation are outside this release. The archive of exploratory experiments is excluded.
