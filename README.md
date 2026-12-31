# 🔁 Shared Weights, Uneven Forgetting: Unlearning in Looped Language Models

Tongyao Zhu<sup>1</sup>, Wai Hong Teh<sup>1</sup>, Timothy Baldwin<sup>2</sup>, and Min-Yen Kan<sup>1</sup>

<sub><sup>1</sup>National University of Singapore, <sup>2</sup>Mohamed bin Zayed University of Artificial Intelligence</sub>

[![arXiv](https://img.shields.io/badge/arXiv-2612.49111-b31b1b.svg)](https://arxiv.org/abs/2612.49111)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.11%2B-green.svg)](pyproject.toml)
[![Figures](https://img.shields.io/badge/paper-figures-674ea7.svg)](assets/figures/)
[![Tables](https://img.shields.io/badge/paper-tables-674ea7.svg)](results/tables/)

<p align="center">
  <a href="assets/figures/overview.pdf"><img src="assets/figures/overview.png" width="100%" alt="Figure 1. Ouro applies the same block four times. NPO at loop 4 leaves residuals of 0.38, 0.26, 0.10 and 0.04. LoopNPO keeps the residual at or below 0.04 at every loop."></a>
  <br>
  <sub><b>Figure 1.</b> Read across a row to change the number of loops at inference while keeping the model fixed. Darker blue means more knowledge remains.</sub>
</p>

**If a model forgets a fact after four loops, what happens when we stop after one?** Looped language models apply the same block of layers repeatedly. We use this flexibility to test whether forgetting transfers across loops.

On [TOFU](https://huggingface.co/datasets/locuslab/TOFU), we apply negative preference optimization (NPO) at loop 4 of Ouro-2.6B. We compare the log probability of each target answer against a reference model trained without the forget set. The fraction of the original gap that remains, or [residual knowledge](assets/figures/score_schematic.pdf), rises from **0.04 at loop 4** to **0.38 at loop 1**.

We propose **LoopNPO**, which averages the unlearning losses at several loops. Supervising all four loops brings the worst residual on Ouro-2.6B down to **0.04**. On Huginn, we can cover 64 readouts by supervising just four.

## Main Results 🔎

| Question | What we find |
| --- | --- |
| Does forgetting transfer across loops? | All 16 [objective and loop combinations](results/tables/09_ouro_objectives.csv) clear the supervised loop on Ouro-2.6B. Only RMU at loop 2 clears all four. |
| Does the model matter? | After NPO at loop 4, [Ouro-2.6B](assets/figures/overview.pdf) and [Dory](assets/figures/families.pdf) both clear loop 4. At loop 1, their residuals are 0.38 and 0.09, respectively. |
| What do earlier loops contribute? | We [swap the original and unlearned blocks](assets/figures/npo4_passes.pdf) at inference. Using the unlearned block only on the final pass recovers most of the forgetting in Dory. In Ouro, forgetting builds up over several passes. |
| Can we change how far forgetting transfers? | On [LoopedLM-P2](assets/figures/kappa_sweep.pdf), [doubling the decay rate](results/tables/15_independent_multipliers.csv) of the previous hidden state improves transfer in both directions between loops 1 and 5. |
| Which loops need supervision? | On [Huginn](results/tables/21_huginn_loop_selection.csv), supervising {1, 2, 4, 8} clears all 64 readouts on the test authors. Moving supervision from loop 1 to loop 6 leaves **0.83** at loop 1, even though every later loop clears. |

<table>
  <tr>
    <td width="50%" align="center" valign="top">
      <a href="assets/figures/methods_main.pdf"><img src="assets/figures/methods_main.png" width="100%" alt="Figure 3. Four objective-specific transfer matrices for Ouro-2.6B."></a>
      <br>
      <sub><b>Figure 3 · Ouro-2.6B.</b> The outlined cells show forgetting at the supervised loop. The other cells show how far it transfers.</sub>
    </td>
    <td width="50%" align="center" valign="top">
      <a href="assets/figures/huginn_depths.pdf"><img src="assets/figures/huginn_depths.png" width="100%" alt="Figure 9. Huginn residuals across 64 readouts as the early loops and deepest supervised loop vary."></a>
      <br>
      <sub><b>Figure 9 · Huginn.</b> With loops 1, 2 and 4 fixed, moving the fourth target from loop 7 to 8 brings the entire curve below 0.10.</sub>
    </td>
  </tr>
</table>

We call a loop *cleared* when its [mean residual knowledge](docs/results.md#reading-a-transfer-matrix) across seeds is at most 0.10 before rounding. For Huginn, we hold out ten authors when choosing loops. All 20 forget authors participate in unlearning.

## What You Will Find Here 📦

```text
loop_unlearning/   Model readouts, training objectives, evaluation and interventions
configs/           TOFU recipes for Ouro, Huginn and Parcae
scripts/           Experiment launchers and offline analysis
assets/figures/    Original paper PDFs and PNG previews
results/           Per-seed measurements, figure data and 22 paper tables
docs/              Experiment guides and a map from paper sections to code
tests/             CPU tests for training, scoring and reported results
```

## Reproduce the Main Run 🚀

### Check the results without a GPU

With Python 3.11 or later, run the following from the repository root. These commands use the bundled measurements and require no additional packages or model downloads.

```bash
python scripts/reproduce.py
python scripts/tables.py
python scripts/followups.py
```

The first command checks the Ouro-2.6B transfer matrices and Huginn loop selection. Look for the NPO@4 row **0.383, 0.257, 0.096, 0.039** in the terminal. The other commands write the manuscript tables to `outputs/tables.md` and the [two additional comparisons](docs/followups.md) to `outputs/followups/`.

### Train NPO@4 and LoopNPO on Ouro-2.6B

On a CUDA machine, install a compatible PyTorch build in a fresh Python environment. Preview the commands before running them.

```bash
python -m pip install -r requirements.txt
python scripts/run_ouro.py --comparison last
```

Review the [pinned model code](docs/models.md) before enabling execution. The following command loads custom Transformers code, fine-tunes the original and retain models, then trains both methods with seeds 0, 1 and 2. Allow space for eight complete checkpoints.

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/run_ouro.py --comparison last \
  --output-dir runs/ouro26 --execute
```

Inspect `matrix.csv` and `per_seed.csv` under `runs/ouro26/transfer/`. To include NPO at loops 1–3, use `--comparison matrix` in a fresh output directory. The [weighted output](docs/training.md#multi-loop-and-weighted-outputs) uses a separate recipe.

## Where to Go Next 🧭

| I want to… | Start here |
| --- | --- |
| Find the code and data for a paper result | [Paper map](docs/paper_map.md) · [Original figures](assets/figures/) · [Tables](results/tables/) · [Script guide](scripts/) |
| Run another objective or model | [Training recipes](docs/training.md) · [Model support](docs/models.md) |
| Check forgetting and utility | [Evaluation](docs/evaluation.md) · [Utility](docs/utility.md) · [Checkpoint verification](docs/checkpoints.md) |
| Reproduce the mechanism experiments | [Block and state substitutions](docs/evaluation.md#block-substitution-and-state-transplant) · [Input re-injection](docs/interventions.md) |
| Compare supervision sets at fixed training depth | [Huginn placement](docs/placement.md) · [Table D.2](results/tables/21_huginn_loop_selection.csv) |
| Test reworded questions and other facts about the same author | [Ouro-1.4B holdout](docs/holdout.md) · [Results and utility checks](docs/followups.md) |
| Analyze the figure data | [CSV inputs and plotting commands](docs/results.md) · [Tests](tests/) |

We release eight [Ouro-2.6B checkpoints](docs/checkpoints.md) on Hugging Face: the [original](https://huggingface.co/tyzhu/Ouro-2.6B-TOFU-original) and [retain](https://huggingface.co/tyzhu/Ouro-2.6B-TOFU-retain90) models, NPO@4 with seeds [0](https://huggingface.co/tyzhu/Ouro-2.6B-TOFU-NPO4-seed0), [1](https://huggingface.co/tyzhu/Ouro-2.6B-TOFU-NPO4-seed1) and [2](https://huggingface.co/tyzhu/Ouro-2.6B-TOFU-NPO4-seed2), and LoopNPO with seeds [0](https://huggingface.co/tyzhu/Ouro-2.6B-TOFU-LoopNPO-seed0), [1](https://huggingface.co/tyzhu/Ouro-2.6B-TOFU-LoopNPO-seed1) and [2](https://huggingface.co/tyzhu/Ouro-2.6B-TOFU-LoopNPO-seed2). The repository includes their file digests and recorded scores. The [paper map](docs/paper_map.md#precision-and-scope) lists which experiments include runnable training code and which provide measurements for analysis.

## Citation ✍️

```bibtex
@misc{zhu2026shared,
  title         = {Shared Weights, Uneven Forgetting: Unlearning in Looped Language Models},
  author        = {Zhu, Tongyao and Teh, Wai Hong and Baldwin, Timothy and Kan, Min-Yen},
  year          = {2026},
  eprint        = {2612.49111},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG},
  url           = {https://arxiv.org/abs/2612.49111}
}
```

## Acknowledgements and License

We build on [OpenUnlearning](https://github.com/locuslab/open-unlearning), [TOFU](https://huggingface.co/datasets/locuslab/TOFU) and the [model releases](docs/models.md). The code is available under the [Apache 2.0 license](LICENSE). See [NOTICE](NOTICE) and the [upstream MIT license](third_party/OpenUnlearning.LICENSE). Models and datasets retain their respective terms.
