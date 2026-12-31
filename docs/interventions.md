# Re-injection and update scaling

[interventions.py](../loop_unlearning/interventions.py) supplies the numerical
operations for Sections 4.4 and 4.5. The LoopedLM-P2 experiments also require
an external implementation of the pretrained model, its tokenizer, and the
matched TOFU fine-tunes. This module does not provide an IFM model loader or
launch any training.

## Vary the P2 re-injection gate

Set the initial state to the prelude output, $z_0=e$. The gate uses a positive
step size $d=\mathrm{softplus}(b)$ and rate $a=\exp(A_{\log})$. The recurrent
layers at step $t$ receive

$$
\exp(-\lambda_{\rm dec} d a)\odot z_{t-1} +
\lambda_{\rm in} d\odot W_{\rm inj}(e).
$$

`p2_input` expects a module with `dt_bias`, `A_log` and `input_adapter`.
In the code, `kappa_in` and `kappa_decay` are $\lambda_{\rm in}$ and
$\lambda_{\rm dec}$, and `kappa` sets both to the same $\lambda$.
The default `kappa=1` recovers the standard gate. Setting both coefficients
to zero passes the previous state through. The main sweep changes both terms
together. The decoupled controls use `kappa_in=2, kappa_decay=1` and
`kappa_in=1, kappa_decay=2`.

```python
from loop_unlearning.interventions import p2_input

def step(z):
    mixed = p2_input(z, encoded, injection, kappa=1.5)
    return recurrent_layers_and_exit_norm(mixed)
```

Here `encoded` is the fixed prelude output and `recurrent_layers_and_exit_norm`
includes the model's positional information and any recurrent exit norm.
Avoid applying the gate a second time inside that function. Set the multipliers
before fine-tuning. For each setting, fit an original and a retain model from the
same pretrained starting point. Hold the multipliers fixed for subsequent
core-only NPO at physical loop 1 or 5. Changing the multipliers on an already
fine-tuned checkpoint answers a different question.

## Measure the loop 1→2 gain

Before unlearning, use the original model in evaluation mode. Process the
400 TOFU `forget10` questions in order, one unpadded sequence at a time. P2
uses the joint question-answer encoding capped at 384 tokens before appending
EOS. `answer_start` is the zero-based index of the first answer token.

```python
import torch
from loop_unlearning.interventions import p2_gain

# Initialize once per model setting and reuse across all questions.
generator = torch.Generator(device=device).manual_seed(0)
gains = []
with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
    for encoded, step, answer_start in examples:
        z1 = step(encoded)
        gains.append(p2_gain(z1, step, answer_start, generator=generator).item())
mean_gain = sum(gains) / len(gains)
```

Each example supplies its own step function with the same input and positions
for both passes. The kernel draws Gaussian noise at **every** token position.
At hidden width $H$, the coordinate standard deviation is
$0.05\max(\|z_1\|_2,10^{-6})/\sqrt H$. The 5% target is a root-mean-square
norm. Individual draws vary. We cast the noise to the state dtype, divide
the loop-2 difference norm by the realized noise norm (floor $10^{-8}$), and
average the ratios over positions predicting answer tokens, including EOS.
A second noise draw per example preserves the random stream used for the
original loop 2→5 control. The final mean weights each question equally.
The gain measures local sensitivity along sampled perturbations.

## Scale a full-model update

For each seed, use the original and full-model NPO@4 checkpoints. The reported
sweep loaded both endpoints in BF16, computed the update in FP32, then cast
each resulting tensor back to BF16.

```python
from loop_unlearning.interventions import scaled_state_dict

# original and unlearned are the two fixed endpoints, probe is a separate model.
for alpha in (0.5, 1.0, 1.5, 2.0, 2.5, 3.0):
    probe.load_state_dict(scaled_state_dict(original, unlearned, alpha), strict=True)
    evaluate(probe.eval(), alpha)
```

Every call starts from the same two endpoints. For each floating state tensor,
the kernel constructs $\theta_0 + \alpha(\theta_U-\theta_0)$. It copies
nonfloating buffers from the original model and checks that parameter ties
agree. A shared embedding and output head receive one update. Score both clipped
and signed residuals and compare utility across the same readouts for every
scale. The archived measurements are in [results](results.md).
