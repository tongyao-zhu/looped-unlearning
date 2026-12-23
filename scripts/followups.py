"""Recompute TOFU placement and within-author holdout results without downloading models."""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from loop_unlearning.analysis import write_csv
from loop_unlearning.followups import ARMS, choose, compare, summarize, utility_grid


def reproduce(folder, output, model):
    output.mkdir(parents=True, exist_ok=True)
    arms = ARMS[model]
    groups = {"joint": arms}
    if model == "huginn":
        groups["swap"] = arms[:2]
    dev = utility_grid(folder, model, "dev")
    choices = {key: choose(dev, group) for key, group in groups.items()}
    # Freeze all weights before aggregating test utilities or any forgetting scores.
    lock = output / f"{model}_selection.json"
    if lock.exists() and json.loads(lock.read_text()) != choices:
        raise ValueError(f"Selection differs from {lock}. Use a new output directory.")
    lock.write_text(json.dumps(choices, indent=2) + "\n")
    test = utility_grid(folder, model, "test")
    pooled = utility_grid(folder, model, "all")
    matches = {key: compare(dev, test, choice) for key, choice in choices.items()}
    (output / f"{model}_comparison.json").write_text(json.dumps(matches, indent=2) + "\n")
    curves, summary = summarize(folder, model)
    for row in summary:
        key = row["arm"], row["retain_weight"]
        for prefix, grid in (("dev", dev), ("test", test), ("pooled", pooled)):
            row.update({f"{prefix}_{k}": v for k, v in grid[key].items()})
    write_csv(output / f"{model}_by_loop.csv", curves)
    write_csv(output / f"{model}_summary.csv", summary)
    print(f"\n{model.capitalize()}   |   retain weight 1")
    for r in summary:
        if r["retain_weight"] != 1 or r["mask"] != "per_loop":
            continue
        if r["probe"] not in ("test", "trained", "paraphrase", "heldout_new"):
            continue
        worst = "undefined" if r["r_max"] is None else f"{r['r_max']:.4f} @ {r['worst_loop']}"
        print(f"  {r['arm']:16} {r['probe']:14} {worst}")
    for label, m in matches.items():
        print(f"  {label} | within 0.05 on both splits: {m['within_both']['0.05']}")
    return summary, matches


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", choices=list(ARMS), help="Default: both models")
    p.add_argument("--input-dir", type=Path, default=ROOT / "results/followups")
    p.add_argument("--output-dir", type=Path, default=ROOT / "outputs/followups")
    args = p.parse_args()
    for model in [args.model] if args.model else ARMS:
        reproduce(args.input_dir, args.output_dir, model)


if __name__ == "__main__":
    main()
