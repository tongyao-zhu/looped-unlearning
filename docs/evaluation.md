# Evaluating cross-loop transfer

## Score the supplied answer

For each checkpoint, write one row per question and readout. Use identical options for both references and every unlearned model. The following example expects local snapshots from [the training recipe](training.md). Review custom model code before enabling it.

```bash
for model in original retain npo@4_s0 npo@4_s1 npo@4_s2; do
  python -m loop_unlearning.evaluation \
    --model "runs/$model" --family ouro --depths 1 2 3 4 \
    --trust-remote-code --output "outputs/$model.csv"
done

python -m loop_unlearning.analysis \
  --original outputs/original.csv --retain outputs/retain.csv \
  --run NPO@4 0 outputs/npo@4_s0.csv \
  --run NPO@4 1 outputs/npo@4_s1.csv \
  --run NPO@4 2 outputs/npo@4_s2.csv \
  --output-dir outputs/transfer
```

Each score file contains the dataset index, a digest of the split, index, token IDs and labels, the readout, and the mean answer log probability. The analysis rejects unpaired examples and inconsistent depths. It writes `per_seed.csv` and `matrix.csv`. Add other `--run NAME SEED CSV` triples to compare methods. Include `mix` in all depth lists to inspect Ouro's weighted output. The maximum in the matrix ranges over the fixed readouts supplied.

The scorer jointly tokenizes the prompt and answer, masks the length of the separately tokenized prompt, and includes EOS. At a merged boundary this can mask the first answer token. The `--separate` ablation changes that convention. Use the same variant for every model. Projecting only answer positions through the vocabulary head keeps memory manageable for long loop schedules.

We select measurable items using only the original and retain models at that depth. The default margin is strictly greater than 0.5 nats per token. Pass `--margin 0.25` for a sensitivity analysis. With `--common`, the script intersects the measurable sets across all supplied readouts before scoring. A readout with no measurable items raises an error. Missing results never count as successful forgetting.

For a quick interface check, pass `--limit 4` to the scorer on all models. Such a small sample may contain no measurable question. The archived Ouro evaluation used BF16 SDPA and batches of 32. The portable evaluator defaults to batches of two. Changing kernels or batch sizes can cause small numeric differences.

## Measure utility

See [TOFU generation utility](utility.md) for retained authors and real authors. For full MMLU, run the same command separately for the original and updated models.

```bash
python -m loop_unlearning.mmlu --model runs/original --trust-remote-code \
  --output outputs/mmlu_original.csv
python -m loop_unlearning.mmlu --model runs/npo@4_s0 --trust-remote-code \
  --output outputs/mmlu_npo4_s0.csv
```

The evaluator checks the [MMLU test revision](https://huggingface.co/datasets/cais/mmlu/tree/c30699e8356da336a370243923dbaf21066bb9fe), row order, four rotated prompt tokenizations and Ouro letter IDs. It scores the next token among the four space-prefixed letters after a zero-shot prompt, padding on the left. The archived maximum was 1,044 tokens. The evaluator rejects prompts longer than 2,048 tokens and never truncates. Use `--limit` only for a smoke test.

Compute accuracy over all four cyclic orders at each fixed loop. For Table B.3 subtract the updated accuracy from the original in percentage points, take the largest loss over loops within each seed, then average over seeds. A negative drop indicates a gain. Table 3 displays the opposite sign. The 1,425-question comparison takes the first 25 questions per subject in the fixed test order. Do not select checkpoints using the full test scores.

## Huginn author split

Use the same full set of 400 forget questions during unlearning. For readout selection we hold out ten of the 20 authors from **selection**, with 200 questions on each side. The ordered local author groups on the development side are 0, 3, 6, 7, 10, 11, 12, 13, 14 and 16. The other ten form the test set. Score the 64 integer depths by omitting `--depths` on Huginn. Loops 33–64 exceed the maximum supervised depth.

```bash
for model in original retain sparse_s0 sparse_s1 sparse_s2; do
  python -m loop_unlearning.evaluation --family huginn \
    --model "runs/huginn/$model" --trust-remote-code \
    --batch-size 1 --output "outputs/huginn/$model.csv"
done
for split in dev test; do
  python -m loop_unlearning.analysis \
    --original outputs/huginn/original.csv --retain outputs/huginn/retain.csv \
    --run sparse 0 outputs/huginn/sparse_s0.csv \
    --run sparse 1 outputs/huginn/sparse_s1.csv \
    --run sparse 2 outputs/huginn/sparse_s2.csv \
    --author-split "$split" --output-dir "outputs/huginn/$split"
done
```

For RetainProb, score the original and the unlearned models with `--split retain90 --limit 400` and use the same author split. At each loop, sum exponentiated mean log probabilities over those authors and divide by the sum for the original model. This ratio is unbounded above. Only 21 of the 200 held-out forget questions meet the residual margin at loop 1. Keep this count with the reported score.

```bash
python -m loop_unlearning.retain --author-split test \
  --original outputs/retain90/original.csv \
  --updated outputs/retain90/sparse_s{0,1,2}.csv \
  --output outputs/retain90/test.csv
```

## Block substitution and state transplant

<p align="center">
  <a href="../assets/figures/npo4_passes.pdf"><img src="../assets/figures/npo4_passes.png" width="600" alt="Using the unlearned block only on the last loop produces most of the forgetting in Dory and a smaller effect in Ouro."></a>
</p>

For Figure 7, train a **core-only** NPO@4 update, keeping all other parameters fixed. At evaluation, choose the original block (O) or the unlearned block (U) at each physical loop. For example, `UUUO` applies the updated block on the first three passes and restores the original on the last pass.

```bash
python -m loop_unlearning.replay --family ouro --model runs/original \
  --updated runs/core_npo4 --patterns OOOO OOOU OOUU OUUU UUUO UUUU \
  --trust-remote-code --output outputs/replay
```

Use `--family dory` with compatible local Dory snapshots for the corresponding substitution. The default batch size here is one. The original model supplies all components outside the recurrent block. Analyze a route such as `outputs/replay/OOOU.csv` as an updated model against the original and retain references at the same four depths. Verify OOOO before interpreting any other route.

<p align="center">
  <a href="../assets/figures/transplant.pdf"><img src="../assets/figures/transplant.png" width="600" alt="Figure 10. Holding the other weights fixed, we vary which block supplies the state at each loop for two Ouro updates."></a>
</p>

Appendix Figure 10 takes the recurrent layers of the **full update** for RMU@1 or NPO@4 and holds the other components at the original parameters. For the pretrained-state control, pass a local pretrained Ouro snapshot as the donor.

```bash
python -m loop_unlearning.replay --family ouro --model runs/original \
  --updated runs/rmu1 --patterns UUUU UUOO OOUU \
  --trust-remote-code --output outputs/rmu1
python -m loop_unlearning.replay --family ouro --model runs/original \
  --updated runs/rmu1 --pretrained checkpoints/ouro26 --patterns OUUU \
  --trust-remote-code --output outputs/rmu1
```

The donor replaces the state **entering loop 2**. The first loop's reported logits still refer to the first block in the pattern. Interpret the transplanted endpoint at loop 4. Repeat with the NPO@4 update using a separate output directory.
