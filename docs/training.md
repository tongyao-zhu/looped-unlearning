# Training on TOFU

Run these commands from the repository root after installing the training dependencies.
A dry run prints the resolved split, physical depths, seed, learning rate and schedule
without loading a model or dataset.

```bash
python -m loop_unlearning.training --config configs/ouro26.yaml --recipe graddiff@1 --dry-run
```

## Start from the right checkpoints

Train two models independently from the **same pretrained checkpoint**. The original
learns all 4,000 TOFU examples. The retain model learns only the 3,600 examples in
`retain90`. Each unlearning run starts from the original. The retain model enters
the residual calculation at evaluation time.

Use one visible GPU per process. The Ouro and Huginn recipes pin their Hub revisions.
Review the model code before enabling `--trust-remote-code`. Use `--model` to supply
a local pretrained snapshot for the two fine-tunes. See [Model adapters](models.md)
for model-specific requirements.

```bash
export CUDA_VISIBLE_DEVICES=0
python -m loop_unlearning.training --config configs/ouro26.yaml --recipe original \
  --output runs/original --trust-remote-code
python -m loop_unlearning.training --config configs/ouro26.yaml --recipe retain \
  --output runs/retain --trust-remote-code

for seed in 0 1 2; do
  for recipe in npo@4 loopnpo; do
    python -m loop_unlearning.training --config configs/ouro26.yaml --recipe "$recipe" \
      --model runs/original --seed "$seed" --output "runs/${recipe}_s${seed}" --trust-remote-code
  done
done
```

Each invocation takes a new output directory. It writes `recipe.json` before training,
then saves the final selected model, tokenizer and `trainer_state.json`. It writes no
intermediate checkpoints. To compare a run with the two reference models, use the same
tokenizer, depths and scoring options for all three.

```bash
for model in original retain npo@4_s0; do
  python -m loop_unlearning.evaluation --model "runs/$model" --family ouro \
    --depths 1 2 3 4 --output "runs/$model.csv" --trust-remote-code
done
```

## Select a comparison

All loop numbers are **physical depths**, starting at one. A recipe runs a single
seed. If omitted, `--seed` defaults to the first entry in its `seeds` list.

| Config | TOFU fine-tuning | Last-loop NPO | Default `loopnpo` | Unlearning LR, retain weight, steps |
|---|---|---|---|---|
| [ouro26](../configs/ouro26.yaml) | Stage I, 5 epochs | `npo@4` | 1–4 | 1e-5, 1, 130 |
| [ouro14](../configs/ouro14.yaml) | Stage I, 5 epochs | `npo@4` | 1–4 | 1e-5, 1, 130 |
| [huginn](../configs/huginn.yaml) | Loop 32, 5 epochs | `npo@32` | 1–32 | 1e-6, 1, 130 |
| [parcae](../configs/parcae.yaml) | Loop 8, 8 epochs | `npo@8` | 1–8 | 1e-4, 3, 260 |

Parcae requires a local model directory and a separate `--tokenizer` directory for
the two fine-tunes. Its `loopnpo-matched4` recipe instead matches `npo@4` at 5e-5
with retain weight 1 for 260 steps. For the sparse comparison with `npo@8`, use
`loopnpo --depths 1 2 4 8`.

### Fixed-loop objectives on Ouro-2.6B

Substitute the target depth for `k` in each recipe. The 16 settings correspond to
49 training runs. Use seeds 0, 1 and 2 except at GradDiff@1.

| Recipe | Forget term | Retain term | Selected step |
|---|---|---|---|
| `npo@k` | NPO, β = 0.1 | NLL | 130 |
| `simnpo@k` | 0.25 × SimNPO, β = 4.5, δ = 2 | NLL | 130 |
| `graddiff@1` | Negative NLL | NLL | 39, seeds 3–6 |
| `graddiff@2`, `@3`, `@4` | Negative NLL | 3 × NLL | 91 |
| `rmu@k` | MSE to a fixed random vector of norm 2 | MSE to original activations | 130 |

GradDiff uses 2e-6 at loop 1 and 5e-6 elsewhere. We stop at the selected step on
the full 130-step schedule. RMU uses 5e-5 at loop 1 and 1e-5 elsewhere. It acts on
**unshifted** answer positions at the output of decoder layer 7 (zero-based).
The control direction comes from a uniform draw with the run seed. The layer
number specifies the intervention site. Parameters receiving gradients through
that site are trainable.

### Multi-loop and weighted outputs

For NPO, each question has one summed answer log-probability per supervised depth.
At each depth we compare it to the original model at that same depth. We cache
these fixed scores in memory before the first update. LoopNPO applies the nonlinear
loss separately at each depth, then averages over depths. The retain term averages
answer NLL at the same depths. In the YAML files, `gamma` multiplies the retain term.

Use `--depths` to select a subset in a LoopNPO run. For example, after preparing
Huginn with the commands above and separate output directories, use

```bash
python -m loop_unlearning.training --config configs/huginn.yaml --recipe loopnpo \
  --model runs/huginn-original --depths 1 2 4 6 --seed 0 \
  --output runs/huginn-1246-s0 --trust-remote-code
```

Replace the last depth with 5, 7, 8, 16 or 32 for the other four-depth arms.
Evaluation can extend to loop 64. Depths 33–64 are extrapolation.

For the Ouro fine-tuning controls, copy its YAML file and change the
`finetune` block for **both** `original` and `retain`. Set `method: sft`,
`micro_batch: 2` and `depths` to `[1, 2, 3, 4]`, `[2, 4]` or `[4]`
for equally weighted losses with a frozen gate. Setting only
`method: mixgate` in the original Stage-I config trains the gate using
cross-entropy on the weighted logits.

Ouro's `@mix` recipes first combine the four logits, then apply each loss to
the combined output. The exit gate is trainable. These runs have their own settings.

| Weighted recipe | Exit probabilities during training | Retain weight | Seeds |
|---|---|---|---|
| `npo@mix` | FP32, cast to state dtype for weighting | 1 | 0–2 |
| `simnpo@mix` | Native arithmetic | 3 | 4–6 |
| `graddiff@mix` | Native arithmetic | 9 | 4–6 |

All three use 1e-5 for 130 steps under BF16 autocast. The NPO variant corresponds
to the row with loop-1 residual 0.167. A separate native-arithmetic NPO control
gave 0.153. Evaluation uses native exit arithmetic.

### Shared and independent decoder weights

The tied intervention updates only the decoder. This checkpoint also supplies
the unlearned decoder for the block substitution analysis. In the untied arm,
`--untie` initializes four independent copies of the same decoder and implies
`--core-only`. Both arms backpropagate through all four applications.

```bash
python -m loop_unlearning.training --config configs/ouro26.yaml --recipe npo@4 \
  --model runs/original --seed 0 --core-only --output runs/tied-s0 --trust-remote-code
python -m loop_unlearning.training --config configs/ouro26.yaml --recipe npo@4 \
  --model runs/original --seed 0 --untie --output runs/untied-s0 --trust-remote-code
```

Use this package's readout functions to reload and evaluate the independent copies.
The stock forward does not interpret the decoder assignment. These commands cover
the equal-learning-rate endpoints. They omit the intermediate trajectory and the
per-copy learning-rate adjustment for the norm control.

## Data and implementation details

- The default data source is [locuslab/TOFU](https://huggingface.co/datasets/locuslab/TOFU)
  at revision `324592d84ae4f482ac7249b9285c2ecdb53e3a68`. For local data, pass
  `--dataset DIR` with `full.jsonl`, `retain90.jsonl` and `forget10.jsonl` in the
  released order. Each row needs `question` and `answer` strings.
- Use the exact prompt `Question: {question}\nAnswer: ` with a trailing space. The
  main runs tokenize prompt and answer jointly and mask the length of the separately
  tokenized prompt. A tokenizer can merge the space into the first answer token,
  which then falls inside this mask. `--separate` changes that boundary. Use that
  ablation consistently for training and scoring. The length cap is 512 before
  appending EOS. EOS is scored even when it doubles as padding.
- Stage I uses expected per-loop cross-entropy minus 0.05 times exit entropy at
  answer prediction positions. The gate receives gradients. In fixed-loop
  unlearning the gate is frozen. All other weights are trainable by default.
- Each epoch shuffles 400 forget items and pairs each one with a random retain
  item drawn with replacement. The effective batch size is 32 with a smaller
  last batch. AdamW uses weight decay 0.01, global gradient clipping at 1 and
  linear decay after one warm-up epoch (12 unlearning updates).
- We use FP32 parameters. The direct per-loop losses use FP32 by default.
  `bf16: true` selects BF16 autocast for the paths that historically used a
  wrapped model forward, including fixed-loop SimNPO and GradDiff. Readouts
  share the same recurrent pass. The trainer recomputes vocabulary projections
  during backward to reduce memory.
- This implementation keeps Adam state on the training device. Budget roughly
  16 bytes per trainable parameter for parameters, gradients and moments alone,
  plus activations and temporary buffers. The four-copy 2.6B run can exceed
  140 GB before activations. RMU keeps a frozen reference in memory. The
  archived runs also used hardware-specific memory optimizations. Test capacity
  before a full run.
- The tests exercise the loss formulas, masking, gradient paths, a synthetic
  optimizer run and in-memory tensor restoration. Results from new runs can
  vary with model code, precision, kernels and training order. Use the provided
  measurements to recover the reported tables.
