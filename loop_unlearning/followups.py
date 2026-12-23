"""Aggregate the two TOFU grids and compare supervision sets at similar utility."""

import csv
from collections import defaultdict
from decimal import Decimal
from itertools import product
from math import isfinite
from statistics import fmean

from .metrics import CLEAR

ARMS = {
    "huginn": ("1-2-4-8", "2-4-6-8", "1-2-3-4-5-6-7-8", "8"),
    "ouro": ("4", "14", "1234"),
}
WEIGHTS = (0.5, 1.0, 2.0)
SEEDS = (0, 1, 2)
METRICS = ("retain_prob", "retain_rouge", "ra_rouge")


def rows(path, model):
    with path.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row.get("model", model) == model:
                yield row


def _index(records, key):
    result = {}
    for row in records:
        idx = (row["arm"], float(row["retain_weight"]), int(row["seed"]), *key(row))
        if idx in result:
            raise ValueError(f"Duplicate record {idx}")
        result[idx] = row
    return result


def _number(text):
    value = float(text)
    if not isfinite(value):
        raise ValueError(f"Non-finite value {text}")
    return value


def _depths(model):
    return range(1, 65 if model == "huginn" else 5)


def utility_grid(folder, model, split):
    """Minimize each utility across readouts only after averaging each readout over seeds."""
    records = (r for r in rows(folder / "utility.csv", model) if r["split"] == split)
    cells = _index(records, lambda r: (int(r["loop"]),))
    if set(cells) != set(product(ARMS[model], WEIGHTS, SEEDS, _depths(model))):
        raise ValueError(f"Incomplete or unexpected utility grid for {model} {split}")
    grid = {}
    for arm, weight in product(ARMS[model], WEIGHTS):
        metrics = {}
        for metric in METRICS:
            depths = [32] if model == "huginn" and metric != "retain_prob" else _depths(model)
            means = []
            for loop in depths:
                values = [cells[arm, weight, seed, loop] for seed in SEEDS]
                count = "n_ra" if metric == "ra_rouge" else "n_retain"
                n = (100 if count == "n_ra" else 400) // (1 if split == "all" else 2)
                if any(int(r[count]) != n for r in values):
                    raise ValueError(f"Wrong {count} at {arm}, {loop}, {split}")
                means.append(fmean(_number(r[metric]) for r in values))
            metrics[metric] = min(means)
        grid[arm, weight] = metrics
    return grid


def _spread(grid, choice):
    # Use decimal differences so the boundary at 0.05 and exact ties are reproducible.
    spans = {}
    for metric in METRICS:
        values = [Decimal(str(grid[arm, w][metric])) for arm, w in choice.items()]
        spans[metric] = max(values) - min(values)
    return spans


def choose(dev, arms):
    """Only development utilities enter the search. Ties prefer the fixed recipe."""

    def key(weights):
        gaps = _spread(dev, dict(zip(arms, weights))).values()
        return max(gaps), sum(gaps), sum(w != 1 for w in weights), weights

    best = min(product(WEIGHTS, repeat=len(arms)), key=key)
    return dict(zip(arms, best))


def compare(dev, test, choice):
    """Check the locked combination and the range of each metric across the sweep."""
    result = {"weights": choice}
    max_gap = Decimal(0)
    for split, grid in (("dev", dev), ("test", test)):
        gaps = _spread(grid, choice)
        max_gap = max(max_gap, *gaps.values())
        ranges = {}
        for metric in METRICS:
            sets = [[grid[a, w][metric] for w in WEIGHTS] for a in choice]
            lo, hi = max(map(min, sets)), min(map(max, sets))
            ranges[metric] = [lo, hi] if lo <= hi else None
        result[split] = {
            "utilities": {a: grid[a, w] for a, w in choice.items()},
            "spreads": {k: float(v) for k, v in gaps.items()},
            "marginal_intersections": ranges,
        }
    result["within_both"] = {t: max_gap <= Decimal(t) for t in ("0.02", "0.05", "0.10")}
    return result


def worst(trajectory):
    """An empty denominator anywhere makes the all-loop claim undefined."""
    if not trajectory or None in trajectory.values():
        return None, None
    depth = max(sorted(trajectory), key=trajectory.get)
    return trajectory[depth], depth


def summarize(folder, model):
    """Return mean curves and summaries. Never use train time or residual for selection."""
    times = _index(rows(folder / "runs.csv", model), lambda r: ())
    if set(times) != set(product(ARMS[model], WEIGHTS, SEEDS)):
        raise ValueError(f"Incomplete or unexpected training grid for {model}")
    groups = defaultdict(dict)
    counts = {}
    for r in rows(folder / f"{model}.csv", model):
        arm, weight, seed = r["arm"], float(r["retain_weight"]), int(r["seed"])
        probe = r["split"] if model == "huginn" else r["probe"]
        mask, loop = r.get("mask", "per_loop"), int(r["loop"])
        key = arm, weight, probe, mask
        if (arm, weight, seed) not in times or (loop, seed) in groups[key]:
            raise ValueError(f"Unexpected or duplicate measurement {key} {loop} {seed}")
        n, total = int(r["n"]), int(r["n_total"])
        if not 0 <= n <= total or counts.setdefault((probe, mask, loop), (n, total)) != (n, total):
            raise ValueError(f"Mismatched denominator {probe} {loop}")
        if n and not 0 <= _number(r["residual"]) <= 1:
            raise ValueError("Residual outside [0, 1]")
        groups[key][loop, seed] = r
    cases = {(p, m) for _, _, p, m in groups}
    required = (
        ("dev", "test")
        if model == "huginn"
        else ("trained", "paraphrase", "heldout_all", "heldout_new", "heldout_new_adjacent")
    )
    if any((p, "per_loop") not in cases for p in required):
        raise ValueError(f"Missing primary probe for {model}")
    if len(groups) != len(ARMS[model]) * len(WEIGHTS) * len(cases):
        raise ValueError(f"Unbalanced probes for {model}")
    summaries, curves = [], []
    for key, cells in groups.items():
        arm, weight, probe, mask = key
        if set(cells) != set(product(_depths(model), SEEDS)):
            raise ValueError(f"Incomplete readout grid {key}")
        base = {"arm": arm, "retain_weight": weight, "probe": probe, "mask": mask}
        trajectory = {}
        for loop in _depths(model):
            n, total = counts[probe, mask, loop]
            triple = [cells[loop, seed] for seed in SEEDS]
            record = dict(**base, loop=loop, n=n, n_total=total)
            for field in ("residual", "signed_gap", "signed_gap_all"):
                record[field] = (
                    fmean(_number(t[field]) for t in triple)
                    if n or field.endswith("_all")
                    else None
                )
            trajectory[loop] = record["residual"]
            curves.append(record)
        peak, depth = worst(trajectory)
        other, position = worst({k: v for k, v in trajectory.items() if k != 1})
        hours = fmean(_number(times[arm, weight, s]["train_seconds"]) for s in SEEDS) / 3600
        summaries.append(
            dict(
                **base,
                r_max=peak,
                worst_loop=depth,
                clear=None if peak is None else peak <= CLEAR,
                r_max_no1=other,
                worst_loop_no1=position,
                failed_loops=" ".join(
                    str(k) for k, v in trajectory.items() if v is not None and v > CLEAR
                ),
                train_gpu_h=hours,
            )
        )
    return curves, summaries
