# Physical readouts and interventions

A depth counts applications of the recurrent block. For Huginn, `[4, 8, 16, 32]` requests those four physical iterations. A request for `[1, 2, 3, 4]` evaluates only the first four. All requested depths share a single trajectory on the same token prefix.

## Checkpoints

The table identifies the starting models. TOFU evaluation requires the matching full-data fine-tune, retain-only fine-tune and unlearned model. We distribute code and measurements separately from the weights. Follow each provider's license and access requirements.

| Family | Upstream snapshot | Readouts in this package | Scope |
| --- | --- | --- | --- |
| `ouro` | [ByteDance/Ouro-2.6B](https://huggingface.co/ByteDance/Ouro-2.6B/tree/1ed04250da1a9936042725d302e81c8fa2ab5abd) | 1–4, `mix` | Fine-tuning, unlearning, scoring, decoder and state interventions |
| `ouro` | [ByteDance/Ouro-1.4B](https://huggingface.co/ByteDance/Ouro-1.4B/tree/574fa66cb8bf5abdc979642d01cf2b79b16bfab1) | 1–4, `mix` | Same model interface |
| `huginn` | [tomg-group-umd/huginn-0125](https://huggingface.co/tomg-group-umd/huginn-0125/tree/bb6621b65e90b6a4b9b29ef88dc83866d450470c) | 1–64 | Training up to 32 in the paper. Depths 33–64 test extrapolation. |
| `parcae` | [SandyResearch/parcae-1.3b](https://huggingface.co/SandyResearch/parcae-1.3b/tree/517f8e6add927e3d73e15beec13a5b500537b9cc) | 1–8 | Fine-tuning, unlearning and scoring with the upstream source package |
| `dory` | [NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16/tree/f6c832e6963ddb74f62c75813a3e8c74b1af67b1) | 1–4 | Experimental dense scoring and interventions on local snapshots |

Inkling's variable-loop research checkpoint and fixed three-pass Base have different readouts and training procedures. This adapter set does not load either model.

## Read a checkpoint

Install the `train` extra. Ouro and Huginn use custom Transformers code. Review the pinned snapshot before enabling `trust_remote_code`, which defaults to `False`. The example expects the model and tokenizer in the same local snapshot.

```python
import os
import torch
from loop_unlearning.models import load_model, load_tokenizer, readouts

path = os.environ["OURO_SNAPSHOT"]
model = load_model(path, "ouro", dtype=torch.bfloat16, trust_remote_code=True).to("cuda")
tokenizer = load_tokenizer(path, "ouro", trust_remote_code=True)
batch = tokenizer("Question: Where is Paris?\nAnswer: ", return_tensors="pt").to("cuda")
with torch.inference_mode():
    logits = readouts(model, "ouro", batch.input_ids, batch.attention_mask, [1, 4, "mix"])
    print({k: value.shape for k, value in logits.items()})
```

Each tensor has shape `[batch, sequence, vocabulary]`. Position `i` predicts token `i + 1`. The scoring scripts use teacher forcing and disable KV caching. For long runs, `readout_states` returns only the pre-head states at integer depths. Project each with `model.lm_head` as needed. The model is in evaluation mode after loading. Use `model.train()` to fine-tune it. Serialize forward calls on a given model instance, as the adapters use temporary execution state.

### Ouro

The normalized output of a pass feeds the next pass and the language modeling head. The gate gives each token a conditional probability of exiting at that depth. The last pass receives all remaining probability mass. The `mix` readout combines the four **logits** before softmax, using the gate's native dtype. A fixed loop-4 readout always takes the fourth state, regardless of gate values.

The three paths below preserve the different arithmetic used in the experiments.

- `ouro_forward(model, ids, mask, depths)` returns the requested logits and a differentiable FP32 exit distribution of shape `[batch, sequence, 4]` for Stage-I fine-tuning.
- `ouro_training_mix(model, ids, mask, train_gate=True, fp32_pdf=...)` propagates gradients through the exit distribution. The mixture NPO recipe computes the PDF in FP32 and casts the weights to the hidden-state dtype. Mixture SimNPO and GradDiff use native gate arithmetic. Set `train_gate=False` together with `freeze_gate(model, "ouro")` for a detached, frozen-gate control.
- `readouts(..., ["mix"])` detaches the exit distribution and uses native arithmetic for scoring. Use BF16 parameters to reproduce the BF16 evaluation.

RMU uses `layer_activations(..., layer=7)` on tied Ouro. Layer indices start at zero. This captures the decoder layer's output before the end-of-pass normalization. Use non-reentrant activation checkpointing or disable checkpointing.

### Huginn and Parcae

Both adapters initialize the recurrence at zero. A requested depth branches through the coda and head, leaving the recurrent state unchanged. Use **right padding**. Causal attention then prevents padding tokens from affecting the valid prefix.

Parcae requires a reviewed checkout of [sandyresearch/parcae](https://github.com/sandyresearch/parcae) on the Python import path. Check that `from parcae_lm.models.parcae.config import ParcaeConfig` succeeds. Record the source commit alongside your run. Supply the local model directory and the separate [tokenizer snapshot](https://huggingface.co/SandyResearch/parcae-tokenizer/tree/6247b5d0592876b73660f34c2dd16c9db9e9045c) via `--tokenizer`. The model directory needs `config.json` and exactly one weight file. The upstream `pytorch_model.bin` and historical `model.pt` use the weights-only loader. New fine-tunes save `model.safetensors`. The adapter preserves value embeddings, the coda projection, rotary tables in FP32 and the output scale.

### Dory

Use a local directory containing `config.json` and `model.safetensors` for the post-trained 4B model. The computation uses 16 input, 40 recurrent and 16 output sublayers. Attention and MLP count as separate sublayers. Each pass combines the incoming state with the original encoded input. The scorer uses full-prefix causal attention with the specified sliding windows, up to 2,048 tokens. The Dory mixed-depth fine-tuning pipeline and cached generation are outside the package.

For Dory teacher forcing and replay, use CUDA with `--batch-size 1`. The experiment loads FP32 parameters and uses BF16 autocast for the entire forward, including the head. When using the Python API directly, pass `dtype=torch.float32` to `load_model` and run each scoring call inside `torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False)`.

## Mechanism controls

**Tied and untied Ouro.** Start two runs from the same TOFU original. In one run call `untie_ouro(model)` before constructing the optimizer. It allocates four independent, initially identical decoder stacks. Call `freeze_noncore(model, "ouro")` in both runs. Keep the optimizer, steps and target depth fixed for the basic control. The update-norm matching experiment also needs per-stack learning rates. After `save_pretrained`, reload through this package and always use its readout functions. The stock Transformers forward does not interpret the decoder copy metadata.

**Substitution.** Keep the original embedding, final normalization and head fixed. `O` selects the original decoder or recurrent block. `U` selects its unlearned counterpart. Use paired models in evaluation mode on the same device and in the same dtype.

```python
from loop_unlearning.models import ouro_substitute, readout_states

# original and updated are the paired TOFU checkpoints. pretrained precedes TOFU.
last_only = ouro_substitute(original, updated, ids, mask, "OOOU")[4]
with torch.inference_mode():
    h1 = readout_states(pretrained, "ouro", ids, mask, [1])[1]
    replaced = ouro_substitute(original, updated, ids, mask, "OUUU", patches={1: h1})[4]
```

A patch replaces the state **entering the next pass** at every position. It leaves the preceding readout unchanged. For Dory, `dory_substitute(original, updated, ids, mask, "OOOU")` routes only the core, keeping the original prelude and coda.

**Dory author swap.** For each matched pair, preserve the tokenized answer prefix and replace the author's name with one of equal token length. Call `dory_author_swap(model, ids, mask, donor_ids, question_mask)` on the TOFU original. The boolean question mask marks every question position. The result contains loop-4 logits for the unchanged question (`baseline`), substituted encoded input (`input`) and substituted loop-3 state (`state`). Score the same answer in all branches, average the change within each author and then across authors. Pair construction is left to the caller.

## Validation boundary

The CPU tests exercise the recurrence, routing, gradient paths, gate arithmetic, masking and interventions on small synthetic models. They require no model files. Full-size checkpoint parity and GPU memory requirements should be checked in the target environment before starting a sweep. Begin with a short prefix, compare fixed logits at the same depth, and verify that a fresh untied copy or an all-original replay reproduces the baseline.
