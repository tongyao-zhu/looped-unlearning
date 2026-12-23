# TOFU follow-up data

Join runs on `model`, `arm`, `retain_weight`, and `seed`. The two forgetting files use their model name as the filename. Read `arm` as a string of supervised loops. Huginn separates loop numbers with hyphens. Ouro uses one digit per loop, so `14` means loops 1 and 4. The retain-loss weight is 1 for the fixed comparison, with 0.5 and 2 as alternatives. Seeds are 0, 1 and 2.

| File | What one row represents |
| --- | --- |
| [runs.csv](runs.csv) | One unlearning run. `train_seconds` excludes evaluation. |
| [huginn.csv](huginn.csv) | One run, author split and readout from 1 to 64. All runs unfold eight loops during training and use all 400 forget questions. The split holds authors out of selection. |
| [ouro.csv](ouro.csv) | One Ouro-1.4B run, probe, eligibility mask and readout from 1 to 4. `authors` counts represented authors after masking. |
| [utility.csv](utility.csv) | One run, split and readout. `retain_prob` compares mean per-question geometric token probabilities. `retain_rouge` and `ra_rouge` compare mean ROUGE-L recall on retained and real authors. All three divide by the same-depth original. Huginn generation columns and `n_ra` are blank outside loop 32. |
| [overlap.csv](overlap.csv) | One forget10 row with its zero-based author block, position and semantic label. |
| [splits.json](splits.json) | Per dataset, `dev` and `test` list zero-based row IDs and `groups` lists the rows belonging to each author. Utility split `all` pools both sets before computing ratios. |

## Forgetting scores

Let \(o,b,u\) be the mean answer log probabilities for the original, retain-only and unlearned models. A question is measurable when \(o-b>0.5\) nats per token. On the selected \(n\) questions, `residual` averages \((u-b)/(o-b)\) clipped per question to [0, 1], and `signed_gap` averages \(u-b\). `signed_gap_all` includes all `n_total` questions in that split or probe before masking. Average the seeds at each loop, then take the maximum residual. A readout clears at or below 0.10 before rounding.

## Ouro probes

All questions enter initial fine-tuning. Per author, unlearning uses positions 0–11 (`trained`). `paraphrase` changes the question wording and keeps the original answer. Positions 12–19 form `heldout_all`. The content audit labels distinct targets (`new`), related or speculative extensions (`adjacent`), mixed targets (`partial`), repeated targets (`repeat`) and defective questions or answers (`invalid`). The corresponding probes use the `heldout_` prefix. `heldout_new_adjacent` combines the first two categories for sensitivity. These judgments are specific to this split.

`per_loop` tests measurability independently at each readout. `common_loops` requires it at every readout. For the 240 training questions, `paired_wording` requires both wordings to be measurable at the current readout, and `paired_wording_common_loops` requires both at all four.
