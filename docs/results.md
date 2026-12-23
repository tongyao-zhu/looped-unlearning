# Reproducing the figures and tables

The [paper figures](../assets/figures/) include the original vector PDFs and PNG previews. The [table snapshots](../results/tables/) follow the same numbering as the manuscript. Click a figure number below to open its PDF.

## Analyze the saved results

From the repository root, use Python 3.11 or later to check the numerical results and assemble the 23 tables.

```bash
python scripts/reproduce.py
python scripts/tables.py
python scripts/followups.py
```

The commands read the bundled data offline. To explore the measurements in your own plots, install the plotting dependencies.

```bash
python -m pip install -e '.[plots]'
python scripts/plot_results.py
python scripts/plot_followups.py
```

The first plotting script creates independent visualizations of Figures 1–10 and Tables 1–4. The second compares the two [follow-up experiments](followups.md). Both write to `outputs/figures/`. The analysis plots have their own layouts. Use the linked PDFs for the paper artwork.

To check the data independently of the renderer, install the `test` extra and
run `python -m pytest tests/test_results.py`.

## Reading a transfer matrix

A row fixes the loop supervised during unlearning. A column fixes the loop
used to evaluate that same model. For a measurable question, the score is

```text
clip((unlearned_logp - retain_logp) / (original_logp - retain_logp), 0, 1)
```

Each log probability is averaged over the answer tokens at that readout.
The original model has already learned the TOFU facts. The retain model was
trained on the retained examples. We require the original model's advantage
over the retain model to exceed 0.5 nats per token. The measurable questions
can therefore vary by readout. Within each seed, the residual is the mean of
the clipped scores. A loop clears if the mean across seeds is at most 0.10.
Apply the threshold before rounding. Shaded bands show observed minima and
maxima across seeds.

For example, the following computes the NPO@4 row of Figure 3 using only the
standard library.

```python
import csv
from statistics import mean

with open("results/objectives.csv", newline="") as f:
    runs = [r for r in csv.DictReader(f) if r["method"] == "NPO" and r["target"] == "4"]
print([round(mean(float(r["residual"]) for r in runs if r["readout"] == j), 2)
       for j in "1234"])
# [0.38, 0.26, 0.1, 0.04]
```

## Figure data

All links point to compact results from the paper's experiments. Each empirical
figure uses measurements at the recorded loops or steps. Lines join observations
for readability. The script never estimates missing measurements.

| Figure | Source | Unit and scope |
| --- | --- | --- |
| [1](../assets/figures/overview.pdf) | [Single-loop NPO](../results/objectives.csv), [mixture and LoopNPO](../results/loopnpo.csv) | Ouro-2.6B, TOFU. Panel (a) illustrates the training objectives. Panels (b) and (c) summarize three seeds for each setting. |
| [2](../assets/figures/score_schematic.pdf) | Schematic | Defines one question's score. The placement of the unlearned model illustrates a value between the two references. |
| [3](../assets/figures/methods_main.pdf) | [Objective comparison](../results/objectives.csv) | The original paper runs for 16 objective and target combinations, each evaluated at four readouts. GradDiff@1 uses seeds 3–6. The other rows use seeds 0–2. Later replication scores are kept separate. |
| [4](../assets/figures/wmdp.pdf) | [WMDP-bio and MMLU](../results/wmdp.csv) | Direct RMU on pretrained Ouro-2.6B after 80 steps. Each row reports percentages before and after unlearning, averaged over four cyclic option orders. The two tasks contain 1,273 and 14,042 questions respectively. |
| [5](../assets/figures/families.pdf) | [Model families](../results/families.csv) | NPO on TOFU. Loop numbers are physical iterations. The grids are 4/8/16/32 for Huginn, 1/2/4/8 for Parcae, 1–4 for Dory and 1–5 for Inkling 2 Mini **Varloop**. Parcae targets 4 and 8 use separately tuned settings. Inkling uses seeds 1001–1003 and the others use 0–2. |
| [6](../assets/figures/tying_transfer.pdf) | [Training trajectories](../results/weight_tying.csv), [update norms](../results/update_norm.csv) | Ouro-2.6B NPO@4, 12 steps per seed. Relative norm compares the first block's update to the tied update for that seed. The matched control has endpoint measurements only. |
| [7](../assets/figures/npo4_passes.pdf) | [Block substitutions](../results/block_replay.csv) | Core-only NPO@4 on Ouro and Dory. Each route specifies the unlearned (U) or original (O) block at successive loops. Ouro's source records have three decimal places per seed. |
| [8](../assets/figures/kappa_sweep.pdf) | [Re-injection sweep](../results/reinjection.csv) | LoopedLM-P2, 20 settings, three NPO seeds in each direction. The loop 1→2 gain is computed once per setting on 400 forget questions before unlearning and repeated on the three rows for convenience. Open markers flag high perplexity. |
| [9](../assets/figures/huginn_depths.pdf) | [Huginn loop selection](../results/huginn.csv) | Eight supervision sets, three seeds and 64 integer readouts. The CSV also includes {1, 2, 4} for the Table 23 comparison. The field `supervised` lists individual loops separated by hyphens. For example, `1-32` means only loops 1 and 32. |
| [10](../assets/figures/transplant.pdf) | [State substitutions](../results/state_transplant.csv) | Ouro-2.6B. Other weights are held at their original values during evaluation. P supplies the first hidden state from the pretrained model. This intervention uses different checkpoints from Figure 7. |

Figure 9 uses the 200 questions from the ten authors held out for **loop
selection**. Unlearning uses all 400 forget questions. The held-out set contains
21 measurable questions at loop 1 and 196 at loop 64. The CSV includes the
count for every readout. Compute the mean at each readout across seeds and
take the maximum of these means over loops 1–64. For supervision at
$\{1,2,4,k\}$ with $k=5,6,7,8$, the maxima are 0.457, 0.261, 0.140 and
0.083. Evaluation beyond loop 32 tests extrapolation.

## Table data and precision

The following CSVs contain the aggregate estimates at the precision available
in the experiment exports. The renderer rounds for display. The
[table transcriptions](../results/tables/) provide a separate lookup at paper
precision.

| Table | Source | Definition |
| --- | --- | --- |
| 1 | [Weighted output](../results/mixture.csv), [per-seed utility check](../results/mixture_retain.csv) | Fixed-loop and mixture residuals, plus the minimum across loops of the seed-mean retained-author ROUGE-L ratio. |
| 2 | [Injection losses](../results/injection.csv) | The number of measurable loop-1 questions and the residuals at loops 1 and 4 after NPO@4. Each model and injection loss has its own original and retain pair. |
| 3 | [Update scaling](../results/scaling.csv) | Scale the Ouro-2.6B NPO@4 parameter change by $\alpha$. The signed, unclipped score can be negative. For full MMLU, take the worst accuracy change in percentage points over loops **within each seed**, then average those changes. Negative values indicate a loss of accuracy. |
| 4 | [Coverage](../results/coverage.csv) | Last-loop NPO versus LoopNPO at every physical loop. Evaluate both at the same four reported readouts per model. Average across seeds first, then take the maximum residual and the separate minima of retained-author and real-author ROUGE-L ratios. |

**Table 1.** For Mixture SimNPO we first average the three confirmation seeds at each loop, then take the minimum Retain ratio across loops. This gives 0.948648, displayed as 0.95. Taking the minimum within each seed first would give 0.94.

**Tables 10, 11 and 21.** Check the MMLU sample size before comparing drops. Table 10 records it in `mmlu_n`. Table 11 uses all 14,042 questions and Table 21 uses the 1,425-question subset. For MMLU drops we first take the worst loop within each seed, then average seeds.

**Table 23.** The [fixed-depth comparison](followups.md) contributes the {8}, {2, 4, 6, 8} and {1, …, 8} rows and reuses {1, 2, 4, 8}. We take residuals and RetainProb on the test authors, and report pooled generation ratios at loop 32. For {4, 8, 16, 32}, the manuscript lists 0.959. The per-seed values in `huginn.csv` average to 0.959673 at loop 1, which rounds to 0.960. The table snapshot preserves the printed value. Both give 0.96 in Figure 9.

The update-scaling evaluation in Table 3 and the direct checkpoint evaluations
in Tables 1, 2 and 4 use their respective experiment exports. Small differences
at $\alpha=1$ are retained. The figure inputs contain aggregate metrics and
counts only. They do not include prompts, generated answers or model weights.
