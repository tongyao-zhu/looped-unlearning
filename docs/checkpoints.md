# Ouro-2.6B checkpoints

The reference experiment uses [ByteDance/Ouro-2.6B](https://huggingface.co/ByteDance/Ouro-2.6B/tree/1ed04250da1a9936042725d302e81c8fa2ab5abd) and [TOFU](https://huggingface.co/datasets/locuslab/TOFU/tree/324592d84ae4f482ac7249b9285c2ecdb53e3a68). The checkpoints below are available on Hugging Face and identified by [file digests](../results/checkpoint_files.json). Each download is about 10.7 GB. To train your own pair, follow [Training on TOFU](training.md).

| Role | Initialization | Data and training |
| --- | --- | --- |
| [`original`](https://huggingface.co/tyzhu/Ouro-2.6B-TOFU-original) | Released Ouro-2.6B | Stage I on full TOFU, 4,000 examples, five epochs |
| [`retain`](https://huggingface.co/tyzhu/Ouro-2.6B-TOFU-retain90) | Same released weights | Stage I on retain90, 3,600 examples, five epochs |
| [`npo4-s0`](https://huggingface.co/tyzhu/Ouro-2.6B-TOFU-NPO4-seed0) | Original | NPO@4, step 130, seed 0 |
| [`npo4-s1`](https://huggingface.co/tyzhu/Ouro-2.6B-TOFU-NPO4-seed1) | Original | NPO@4, step 130, seed 1 |
| [`npo4-s2`](https://huggingface.co/tyzhu/Ouro-2.6B-TOFU-NPO4-seed2) | Original | NPO@4, step 130, seed 2 |
| [`loopnpo-s0`](https://huggingface.co/tyzhu/Ouro-2.6B-TOFU-LoopNPO-seed0) | Original | LoopNPO, loops 1–4, step 130, seed 0, exit gate refitted |
| [`loopnpo-s1`](https://huggingface.co/tyzhu/Ouro-2.6B-TOFU-LoopNPO-seed1) | Original | LoopNPO, loops 1–4, step 130, seed 1, exit gate refitted |
| [`loopnpo-s2`](https://huggingface.co/tyzhu/Ouro-2.6B-TOFU-LoopNPO-seed2) | Original | LoopNPO, loops 1–4, step 130, seed 2, retrained, exit gate refitted |

For the LoopNPO checkpoints, we refit the exit gate (one linear layer) after unlearning. This leaves the readouts at loops 1–4 unchanged and changes the `mix` readout and adaptive exit. For seeds 0 and 1, all other weights are those of the paper's runs. The weights of the paper's seed 2 run are no longer available, so `loopnpo-s2` is a retrained run with the same settings and seed.

The paper reports the **mean of three seeds**. These are the per-seed residuals of NPO@4 from the logged answer likelihoods in the release.

| Unlearning seed | Loop 1 | Loop 2 | Loop 3 | Loop 4 |
| --- | ---: | ---: | ---: | ---: |
| 0 | 0.446949 | 0.232070 | 0.072773 | 0.031597 |
| 1 | 0.307045 | 0.265950 | 0.089935 | 0.034553 |
| 2 | 0.394494 | 0.271736 | 0.124102 | 0.049888 |
| Mean | 0.382829 | 0.256585 | 0.095604 | 0.038679 |

The LoopNPO checkpoints give the following residuals. The paper's LoopNPO row averages over seeds 0, 1 and the paper's seed 2 run.

| Unlearning seed | Loop 1 | Loop 2 | Loop 3 | Loop 4 |
| --- | ---: | ---: | ---: | ---: |
| 0 | 0.001483 | 0.024055 | 0.027775 | 0.033344 |
| 1 | 0.001822 | 0.022457 | 0.028076 | 0.035430 |
| 2 (released checkpoint) | 0.001559 | 0.024352 | 0.028910 | 0.038189 |
| 2 (paper's run) | 0.001345 | 0.028258 | 0.032245 | 0.040942 |

## Verify a local snapshot

Each model uses three FP32 safetensors shards. The digest check reads files in place and requires only Python 3.11. It checks the tokenizer, code, configuration, index and every shard. It never imports the model's code.

```bash
huggingface-cli download tyzhu/Ouro-2.6B-TOFU-original --local-dir checkpoints/original
python scripts/verify_checkpoint.py original checkpoints/original
python scripts/verify_checkpoint.py retain checkpoints/retain
python scripts/verify_checkpoint.py npo4-s0 checkpoints/npo4-s0
python scripts/verify_checkpoint.py loopnpo-s0 checkpoints/loopnpo-s0
```

A different serialization, dtype or training run changes the digests. For a newly trained model, compare [the scores](evaluation.md) instead. An eight-epoch gate-trained pair and a core-only checkpoint serve different experimental purposes. Use the matched five-epoch pair above to interpret these residuals.

## Validation scope

The archived original and all three NPO@4 snapshots match the weight digests used for full MMLU. We checked the retain reference against its recorded role and evaluation data. All five snapshots passed weight-index checks and a one-question, four-readout forward pass using the portable scorer on CPU in FP32. The offline check recomputes all 400-question residuals from the recorded likelihoods. We also rescored the original, retain, NPO@4 seed 0 and the LoopNPO checkpoints for seeds 0 and 1 on all 400 questions with this package on an A100. Every per-loop residual matches the recorded value to within 1e-5. We scored the retrained `loopnpo-s2` in the same way. We tested the portable implementation with synthetic CPU training steps, without retraining the published checkpoints.
