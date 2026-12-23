"""Huginn loop selection. RetainProb uses the same author split as the residual scores."""

import argparse
import math
from pathlib import Path
from statistics import fmean

from .analysis import read_scores, write_csv


def ratio(original, updated):
    if not original or original.keys() != updated.keys():
        raise ValueError("Mismatched examples")
    denom = math.fsum(math.exp(x) for x in original.values())
    if not denom:
        raise ValueError("Zero original probability")
    return math.fsum(math.exp(x) for x in updated.values()) / denom


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--original", required=True, help="First 400 retain90 rows for the original model"
    )
    p.add_argument("--updated", required=True, nargs="+", help="Matching per-seed score CSVs")
    p.add_argument("--author-split", choices=["dev", "test"], required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    if len(set(a.updated)) != len(a.updated):
        p.error("Supply each seed once")
    origin = read_scores(a.original, a.author_split)
    updates = [read_scores(f, a.author_split) for f in a.updated]
    if any(row.keys() != origin.keys() for row in updates):
        raise ValueError("Readout sets must agree")
    rows = []
    for loop, reference in origin.items():
        values = [ratio(reference, x[loop]) for x in updates]
        rows.append(
            {
                "loop": loop,
                "questions": len(reference),
                "mean": fmean(values),
                **{f"run_{j}": val for j, val in enumerate(values)},
            }
        )
    write_csv(a.output, rows)
    print("Lowest mean RetainProb", min(rows, key=lambda r: r["mean"]))


if __name__ == "__main__":
    main()
