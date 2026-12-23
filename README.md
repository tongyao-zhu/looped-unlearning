# Shared Weights, Uneven Forgetting: Unlearning in Looped Language Models

**Tongyao Zhu · Wai Hong Teh · Min-Yen Kan**<br>
National University of Singapore

[![Python](https://img.shields.io/badge/Python-3.11%2B-3776ab)](pyproject.toml)
[![License](https://img.shields.io/badge/Code-Apache%202.0-2d745c)](LICENSE)
[Reproduce the results](#reproduce-the-results) · [Two follow-up experiments](docs/followups.md) · [Train a model](#train-a-model) · [Paper guide](docs/paper_map.md) · [Checkpoints](docs/checkpoints.md)

**Can a model recover a forgotten fact simply by running fewer loops?** On TOFU, we apply negative preference optimization (NPO) at loop 4 of Ouro-2.6B. At that loop the model retains only **0.04** of its original log-likelihood advantage over a model trained without the forget set. Read the same weights after a single loop and the residual rises to **0.38**.

<p align="center">
  <img src="assets/figures/figure01.png" alt="Ouro reuses the same block four times. After NPO at loop 4, residual knowledge is 0.38, 0.26, 0.10 and 0.04 at loops 1 through 4. LoopNPO keeps it below 0.05 at every loop." width="100%">
</p>

Read the matrix **across a row** to see what happens when only the inference depth changes. Lower values indicate stronger forgetting. We call a readout cleared when its mean residual across unlearning seeds is at most 0.10, before rounding.

## What did we find?

| Question | Result | Evidence |
| --- | --- | --- |
| Does forgetting at the supervised loop transfer? | All 16 tested single-loop configurations clear their target on Ouro-2.6B. Only RMU@2 clears all four loops. | [Objective comparison](results/objectives.csv) |
| Does the last application suffice? | Using the updated block only on the final pass leaves 0.57 residual at loop 4 on Ouro and 0.12 on Dory. | [Block substitutions](results/block_replay.csv) |
| Can we improve coverage? | LoopNPO reduces the worst residual on Ouro-2.6B from 0.38 to 0.04. | [Matched comparisons](results/coverage.csv) |
| Must we supervise every loop? | On Huginn, supervising loops 1, 2, 4 and 8 clears all 64 evaluated readouts on held-out authors. Replacing 8 with 7 leaves a worst residual of 0.14. | [Readout selection](results/tables/23_huginn_loop_selection.csv) |

## Reproduce the results

With **Python 3.11+** you can recompute the objective comparison, audit the coverage results and export the tables. This step runs offline from the cloned repository without a checkpoint or GPU.

```bash
git clone git@github.com:tongyao-zhu/looped-unlearning.git
cd looped-unlearning
python scripts/reproduce.py
python scripts/tables.py
python scripts/followups.py
```

- `reproduce.py` checks 196 seed/readout scores against the saved answer log probabilities and recomputes the full MMLU drops from correct-answer counts for all four answer orders. Inspect `outputs/audit/ouro26_summary.csv` for both the original TOFU scores and the scores paired with full MMLU.
- `tables.py` renders 23 tables from rounded manuscript snapshots in `outputs/tables.md`.
- `followups.py` recomputes the Huginn and Ouro comparisons below and records the development-set choices in `outputs/followups/`.

To redraw all 10 figures and the four main tables as PDF and PNG, install the plotting dependencies.

```bash
python -m pip install -e '.[plots]'
python scripts/plot_results.py --output-dir outputs/figures
python scripts/plot_followups.py
```

See [how the results were computed](docs/results.md) and [which experiments have runnable training code](docs/paper_map.md). This release includes portable implementations of the main TOFU experiments. The other benchmarks and some model families are represented by measurements and analysis code.

## Two follow-up experiments

**Which loops need direct supervision?** We hold Huginn's training depth at eight and replace one of four supervised loops. With the standard retain weight, supervising {2, 4, 6, 8} clears loops 2–64 but leaves a residual of 0.831 at loop 1. Moving supervision from loop 6 to loop 1 brings every loop below 0.10. Excluding loop 1 reverses the ranking. [Huginn training and evaluation](docs/placement.md)

**Does forgetting extend to other facts about the same author?** We unlearn 12 of each author's 20 questions on Ouro-1.4B. Supervising all four loops yields a worst residual of 0.029 on those questions and 0.041 when we rephrase them. On 34 held-out questions about distinct facts, it reaches 0.319. [Ouro training and evaluation](docs/holdout.md)

![Worst residual on Huginn with and without the first loop, and on Ouro across question types](assets/figures/followups.png)

We report these comparisons at a fixed retain weight. The settings we selected for similar utility on development authors exceeded our tolerance on test authors. See the [full comparison and its limits](docs/followups.md) or recompute the summaries in `outputs/followups/` with `python scripts/followups.py`.

## How LoopNPO works

A learned gate can combine the four logits into a single output. That objective leaves room for the individual readouts to disagree. **LoopNPO computes a separate loss at each supervised loop and averages the losses.** Each forget loss uses the original model at the same depth as its reference. Each retain loss is the negative log likelihood of the retained answers.

$$
\mathcal L(S) = \frac{1}{|S|}\sum_{k \in S}
\left(\mathcal L_{\rm NPO}^{(k)} + \gamma\,\mathcal L_{\rm retain}^{(k)}\right).
$$

With four supervised loops, placement matters. In Huginn, four evenly spaced targets on a logarithmic grid can leave earlier readouts exposed. Moving two targets to loops 1 and 2 covers the earlier readouts and shortens the forward pass during unlearning.

<p align="center">
  <img src="assets/figures/figure10.png" alt="Huginn residuals over 64 loops and worst residual as the deepest supervised loop varies." width="94%">
</p>

The result establishes that four targets suffice in this comparison. It does not identify a universally minimal set of targets.

## Train a model

Use a separate environment on a training machine. Install a PyTorch build appropriate for your CUDA runtime first. The training guide lists the memory requirements, pinned revisions and recipe-specific settings.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m loop_unlearning.training --config configs/ouro26.yaml --recipe npo@4 --dry-run
python scripts/run_ouro.py --comparison last --seeds 0
```

The last command prints a plan. To train, first review the [pinned model code](docs/models.md). The following command enables custom Transformers code and executes the full three-seed comparison on one visible GPU. It fine-tunes the two reference models, trains NPO@4 and LoopNPO from the original model, scores all four readouts and writes the transfer matrix. Use a new output directory and allow room for eight complete checkpoints.

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/run_ouro.py --comparison last \
  --output-dir runs/ouro26 --execute
```

Use `--comparison matrix` for NPO@1 through NPO@4 plus LoopNPO. Use `--references PATH_TO_ORIGINAL PATH_TO_RETAIN` to reuse a matched pair. For individual objectives, other model families or a custom set of loops, see [Training on TOFU](docs/training.md).

## What you will find here 📦

| Directory | Contents |
| --- | --- |
| [configs/](configs/) | Ouro-1.4B, Ouro-2.6B, Huginn and Parcae recipes |
| [loop_unlearning/](loop_unlearning/) | Physical readouts, training objectives, evaluation, interventions and analysis |
| [results/](results/) | Numeric figure inputs, anonymized answer scores, per-seed measurements and table snapshots |
| [scripts/](scripts/) | Offline reproduction, plotting, checkpoint verification and the Ouro workflow |
| [tests/](tests/) | Numerical regression tests and synthetic CPU checks |
| [docs/](docs/) | [Paper guide](docs/paper_map.md), [evaluation](docs/evaluation.md), [utility](docs/utility.md) and [mechanism experiments](docs/interventions.md) |

Run `python -m pytest -q` with the full dependencies installed. Tests use the included measurements and synthetic tensors. They do not download models.

## Citation

```bibtex
@unpublished{zhu2026shared,
  title  = {Shared Weights, Uneven Forgetting: Unlearning in Looped Language Models},
  author = {Zhu, Tongyao and Teh, Wai Hong and Kan, Min-Yen},
  year   = {2026},
  note   = {Manuscript}
}
```

## Acknowledgments and license

Our work builds on [OpenUnlearning](https://github.com/locuslab/open-unlearning), [TOFU](https://huggingface.co/datasets/locuslab/TOFU) and the model releases linked in the [model guide](docs/models.md). See [LICENSE](LICENSE), [NOTICE](NOTICE) and the [upstream MIT notice](third_party/OpenUnlearning.LICENSE). Obtain external models and data under their own terms. No model weights, raw benchmark documents or generated answers are bundled.
