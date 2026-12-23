# Experiment and analysis scripts

Run commands from the repository root. To inspect the original paper figures, open [the PDF index](../assets/figures/). To find a specific experiment, use the [paper map](../docs/paper_map.md).

## Work from the saved measurements

These commands run offline with Python 3.11 or later.

| Command | What it checks or produces |
| --- | --- |
| [`python scripts/reproduce.py`](reproduce.py) | Checks per-question scores, MMLU counts, loop coverage and Huginn selection. Writes four CSVs to `outputs/audit/`. |
| [`python scripts/tables.py`](tables.py) | Collects the 23 rounded table snapshots in `outputs/tables.md`. |
| [`python scripts/followups.py`](followups.py) | Recomputes the Huginn placement and Ouro holdout comparisons. Records the choices made on the development split under `outputs/followups/`. |
| [`python scripts/verify_checkpoint.py`](verify_checkpoint.py) | Takes a role and local directory. Checks every file against the [checkpoint manifest](../docs/checkpoints.md). |

With the [plotting dependencies](../docs/results.md#analyze-the-saved-results) installed, [`plot_results.py`](plot_results.py) and [`plot_followups.py`](plot_followups.py) create optional CSV visualizations under `outputs/figures/`.

## Start a new experiment

Install the [training dependencies](../README.md#train-npo4-and-loopnpo-on-ouro-26b) and review the [model requirements](../docs/models.md). These commands print plans without launching training.

| Experiment | Preview | Guide |
| --- | --- | --- |
| Ouro-2.6B, NPO@4 and LoopNPO | [`python scripts/run_ouro.py --comparison last`](run_ouro.py) | [Training on TOFU](../docs/training.md) |
| Huginn, supervision through loop 8 | [`python scripts/run_placement.py --dry-run`](run_placement.py) | [Supervision sets and utility](../docs/placement.md) |
| Ouro-1.4B, held-out facts | [`python -m loop_unlearning.holdout train --arm 14 --retain-weight 1 --seed 0 --dry-run`](../loop_unlearning/holdout.py) | [Within-author split](../docs/holdout.md) |

Use `--execute` for the Ouro-2.6B and Huginn launchers. The Ouro-1.4B module has separate commands for training, scoring and aggregation. See the linked guide for its required inputs.
