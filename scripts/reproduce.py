"""Recompute the Ouro objective comparison and Huginn search from saved measurements."""

import argparse
import csv
import gzip
import math
import sys
from collections import defaultdict
from pathlib import Path
from statistics import fmean

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from loop_unlearning.analysis import write_csv
from loop_unlearning.metrics import CLEAR, mmlu_drop, residual, summarize_seeds


def read(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def required(test, message):
    if not test:
        raise ValueError(message)


def ouro(data, out):
    groups = defaultdict(dict)
    with gzip.open(data / "ouro26_logprobs.csv.gz", "rt", newline="") as f:
        for row in csv.DictReader(f):
            loop, item = int(row["loop"]), int(row["item"])
            required(item not in groups[loop], "Repeated item")
            groups[loop][item] = {key: float(x) for key, x in row.items()}
    required(
        set(groups) == {1, 2, 3, 4} and all(set(g) == set(range(400)) for g in groups.values()),
        "Incomplete item coverage",
    )
    common = set.intersection(
        *[{i for i, r in g.items() if r["original"] - r["retain"] > 0.5} for g in groups.values()]
    )
    records = defaultdict(lambda: defaultdict(dict))
    per_seed = []
    for row in read(data / "ouro26.csv"):
        method, target, seed, j = (
            row["method"],
            int(row["target"]),
            int(row["seed"]),
            int(row["loop"]),
        )
        label = f"{method}@{target}"
        tag = f"{method}{target}_s{seed}"
        scores = groups[j].values()
        value = residual(*([r[col] for r in scores] for col in ("original", "retain", tag)))
        required(
            value.n == int(row["n_known"])
            and math.isclose(value.clipped, float(row["paired_residual"]), abs_tol=1e-10),
            f"Residual mismatch for {tag} at {j}",
        )
        paper = float(row["paper_residual"])
        if row["source"] == "original":
            required(abs(value.clipped - paper) < 1e-10, "Original checkpoint mismatch")
        item = {"paper": paper, "paired": value.clipped}
        for key, n in (("full", 14042), ("subset", 1425)):
            hits = [
                [int(row[f"{key}_{prefix}correct_{i}"]) for i in range(4)]
                for prefix in ("original_", "")
            ]
            item[key] = mmlu_drop(*hits, n)
        required(j not in records[label][seed], "Duplicate seed/readout")
        records[label][seed][j] = item
        per_seed.append(dict(run=label, seed=seed, loop=j, n=value.n, signed=value.signed, **item))
    result = []
    for name, seeds in records.items():
        expected = set(range(3, 7)) if name == "GradDiff@1" else set(range(3))
        required(
            set(seeds) == expected and all(set(x) == {1, 2, 3, 4} for x in seeds.values()), name
        )

        def summarize(field, seeds=seeds):
            return summarize_seeds(
                {j: r[field] for j, r in group.items()} for group in seeds.values()
            )

        paper, worst, _ = summarize("paper")
        paired, _, _ = summarize("paired")
        _, alternate, drop = summarize("full")
        _, _, subset = summarize("subset")
        outrow = dict(
            run=name,
            seeds=len(seeds),
            **{f"r{j}": paper[j] for j in range(1, 5)},
            **{f"paired_r{j}": paired[j] for j in range(1, 5)},
            r_max=worst,
            all_clear=worst <= CLEAR,
            drop_pp=drop,
            max_mean_drop_pp=alternate,
            subset_drop_pp=subset,
            matching_decisions=sum((paper[j] <= CLEAR) == (paired[j] <= CLEAR) for j in paper),
        )
        result.append(outrow)
    required(len(result) == 16 and len(per_seed) == 196, "Missing experimental cells")
    write_csv(out / "ouro26_by_seed.csv", per_seed)
    write_csv(out / "ouro26_summary.csv", result)
    print(
        f"Ouro-2.6B | {len(per_seed) // 4} runs | {len(common)} questions measurable at all loops"
    )
    print("Method           r1      r2      r3      r4    MMLU drop (pp)")
    for r in result:
        print(
            f"{r['run']:<12}"
            + "".join(f"{r[f'r{j}']:8.3f}" for j in range(1, 5))
            + f"{r['drop_pp']:10.2f}"
        )
    print(
        f"Paper and matched repeats agree on {sum(r['matching_decisions'] for r in result)}/64 clear decisions."
    )
    return result


def huginn(data, out):
    scores = defaultdict(dict)
    for r in read(data / "huginn_rouge.csv"):
        k, s = int(r["k"]), int(r["seed"])
        required(
            s not in scores[k]
            and r["depth"] == "32"
            and r["retain_n"] == "400"
            and r["ra_n"] == "100",
            "Unexpected generation protocol",
        )
        scores[k][s] = {
            col: float(r[f"{col}_mean"]) / float(r[f"original_{col}"]) for col in ("retain", "ra")
        }
    required(
        set(scores) == {5, 6, 7, 8} and all(set(x) == {0, 1, 2} for x in scores.values()),
        "Missing ROUGE scores",
    )
    grid = {(row["arm"], row["split"]): row for row in read(data / "huginn_search.csv")}
    result = []
    for k in (5, 6, 7, 8, 16, 32):
        name = f"r1-2-4-{k}"
        dev, test = (grid[name, split] for split in ("dev", "test"))
        ratios = {
            col: fmean(x[col] for x in scores[k].values()) if k in scores else None
            for col in ("retain", "ra")
        }
        result.append(
            dict(
                k=k,
                dev=float(dev["r_max"]),
                test=float(test["r_max"]),
                worst_test_loop=int(test["worst_loop"]),
                min_retain=float(test["min_retain_ratio"]),
                **ratios,
            )
        )
    write_csv(out / "huginn_search.csv", result)
    print("\nHuginn | supervision at 1, 2, 4 and k | maximum residual across 64 loops")
    for r in result:
        print(
            f"k={r['k']:2d}  dev {r['dev']:.3f}  test {r['test']:.3f}  worst test loop {r['worst_test_loop']}"
        )
    return result


def coverage(data, out):
    """Match the common readouts, then expand to every recorded depth."""
    records = read(data / "coverage.csv")
    result = []
    for model, grid in (("huginn", [4, 8, 16, 32]), ("parcae", [1, 2, 4, 8])):
        for method in ("last", "dense"):
            for split in ("all", "dev", "test") if model == "huginn" else ("all",):
                arm = "study_last" if method == "last" and split != "all" else method
                group = [
                    r
                    for r in records
                    if (r["family"], r["method"], r["split"]) == (model, arm, split)
                ]
                by_loop = defaultdict(list)
                for row in group:
                    by_loop[int(row["depth"])].append(row)
                for rows in by_loop.values():
                    required(
                        sorted(r["seed"] for r in rows) == ["0", "1", "2"], "Incomplete seed grid"
                    )

                def mean_at(k, field, by_loop=by_loop):
                    return fmean(float(r[field]) for r in by_loop[k])

                for scope, depths in [("reported", grid), ("available", sorted(by_loop))]:
                    if split != "all" and scope == "reported":
                        continue
                    if scope == "available" and depths == grid:
                        continue
                    if split != "all":
                        required(depths == list(range(1, 65)), "Missing Huginn depths")
                    worst = max(depths, key=lambda k: mean_at(k, "residual"))
                    result.append(
                        {
                            "model": model,
                            "method": arm,
                            "split": split,
                            "scope": scope,
                            "n_depths": len(depths),
                            "worst": worst,
                            "r_max": mean_at(worst, "residual"),
                            "min_retain": min(mean_at(k, "retain_ratio") for k in depths)
                            if split == "all"
                            else None,
                            "min_ra": min(mean_at(k, "ra_ratio") for k in depths)
                            if split == "all"
                            else None,
                            "min_retainprob": min(mean_at(k, "retain_prob_ratio") for k in depths)
                            if split != "all"
                            else None,
                        }
                    )
    write_csv(out / "coverage.csv", result)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output-dir", type=Path, default=Path("outputs/audit"))
    args = p.parse_args()
    data = ROOT / "results/seeds"
    ouro(data, args.output_dir)
    huginn(data, args.output_dir)
    coverage(data, args.output_dir)


if __name__ == "__main__":
    main()
