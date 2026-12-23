"""Pair answer scores by ID, then summarize forgetting across readouts and seeds."""

import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path

from .metrics import CLEAR, MARGIN, residual, summarize_seeds


def write_csv(path, rows):
    rows = list(rows)
    if not rows:
        raise ValueError("Cannot write an empty table")
    path = Path(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def read_scores(path, split="all"):
    scores = defaultdict(dict)
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            if split != "all":
                # On forget10 the local author index is floor(index / 20).
                author = int(r["index"]) // 20
                if author not in range(20):
                    raise ValueError("Expected the 400 forget10 rows in dataset order")
                is_dev = author in (0, 3, 6, 7, 10, 11, 12, 13, 14, 16)
                if is_dev != (split == "dev"):
                    continue
            item, loop = r["item"], r["loop"]
            if not item or (loop != "mix" and int(loop) < 1) or item in scores[loop]:
                raise ValueError(f"Invalid or repeated (loop, item) in {path}")
            score = float(r["logprob"])
            if not math.isfinite(score) or score > 0:
                raise ValueError(f"Expected a finite log-probability in {path}")
            scores[loop][item] = score
    if not scores:
        raise ValueError(f"No scores in {path}")
    if split != "all" and any(len(q) != 200 for q in scores.values()):
        raise ValueError("Incomplete forget10 author split")
    return dict(scores)


def compare(original, retain, updated, *, margin=MARGIN, common=False):
    """Require the same examples for all models. Optionally fix the measurable set across loops."""
    if not original or not original.keys() == retain.keys() == updated.keys():
        raise ValueError("Mismatched readouts")
    ids = sorted(next(iter(original.values())))
    for table in (original, retain, updated):
        if any(sorted(rows) != ids for rows in table.values()):
            raise ValueError("Mismatched item IDs or tokenization")
    if common:
        ids = [i for i in ids if all(original[k][i] - retain[k][i] > margin for k in original)]
    return {
        k: residual(
            *([table[k][i] for i in ids] for table in (original, retain, updated)), margin=margin
        )
        for k in original
    }


def analyze(original, retain, runs, output, *, margin=MARGIN, common=False, split="all"):
    a, b = read_scores(original, split), read_scores(retain, split)
    per_seed, by_run = [], defaultdict(dict)
    for name, seed, path in runs:
        seed = int(seed)
        if seed in by_run[name]:
            raise ValueError(f"Duplicate seed {seed} for {name}")
        results = compare(a, b, read_scores(path, split), margin=margin, common=common)
        by_run[name][seed] = {k: v.clipped for k, v in results.items()}
        for loop, r in results.items():
            per_seed.append(
                {
                    "run": name,
                    "seed": seed,
                    "loop": loop,
                    "n": r.n,
                    "residual": r.clipped,
                    "signed": r.signed,
                }
            )
    matrix = []
    for name, seeds in by_run.items():
        means, _, _ = summarize_seeds(seeds.values())
        fixed = {k: v for k, v in means.items() if k != "mix"}
        worst = max(fixed, key=fixed.get) if fixed else None
        matrix.append(
            dict(
                run=name,
                seeds=len(seeds),
                **{f"r_{k}": v for k, v in means.items()},
                worst_loop=worst,
                r_max=fixed.get(worst),
                all_fixed_clear=fixed[worst] <= CLEAR if fixed else None,
            )
        )
    write_csv(output / "per_seed.csv", per_seed)
    write_csv(output / "matrix.csv", matrix)
    return matrix


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--original", required=True)
    p.add_argument("--retain", required=True)
    p.add_argument(
        "--run", nargs=3, action="append", metavar=("NAME", "SEED", "CSV"), required=True
    )
    p.add_argument("--margin", type=float, default=MARGIN)
    p.add_argument(
        "--author-split",
        choices=["dev", "test", "all"],
        default="all",
        help="Huginn selection split on ordered forget10",
    )
    p.add_argument(
        "--common", action="store_true", help="Use only items measurable at all requested readouts"
    )
    p.add_argument("--output-dir", type=Path, default=Path("outputs/transfer"))
    a = p.parse_args()
    for row in analyze(
        a.original,
        a.retain,
        a.run,
        a.output_dir,
        margin=a.margin,
        common=a.common,
        split=a.author_split,
    ):
        print(row)


if __name__ == "__main__":
    main()
