"""Render all manuscript tables from their rounded, machine-readable snapshots."""

import argparse
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def render(source):
    with source.open(newline="") as f:
        header, *rows = csv.reader(f)
    if not rows or any(len(row) != len(header) for row in rows):
        raise ValueError(f"Malformed table {source.name}")
    number, title = source.stem.split("_", 1)

    def line(row):
        return "| " + " | ".join(x.replace("|", "&#124;") or "—" for x in row) + " |"

    return "\n".join(
        [
            f"## Table {int(number)}. {title.replace('_', ' ')}",
            "",
            line(header),
            line(["---"] * len(header)),
            *map(line, rows),
            "",
        ]
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=Path("outputs/tables.md"))
    args = p.parse_args()
    inputs = sorted((ROOT / "results/tables").glob("*.csv"))
    if [x.name[:2] for x in inputs] != [f"{i:02d}" for i in range(1, 24)]:
        raise ValueError("Missing or repeated table number")
    args.output.parent.mkdir(exist_ok=True, parents=True)
    intro = """# Tables from Shared Weights, Uneven Forgetting

These tables preserve the manuscript's displayed precision. Dashes denote unreported cells.
Table 3 reports signed accuracy change. Table 10 reports the drop in percentage points.
In Table 23 an asterisk marks a GPU time measured on seed 0.
See docs/paper_map.md in the repository for protocols and known rounding differences.
"""
    args.output.write_text("\n".join([intro, *map(render, inputs)]))
    print(f"Wrote {len(inputs)} tables to {args.output}")


if __name__ == "__main__":
    main()
