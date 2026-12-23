"""Convert fresh Huginn evaluations into the released supervision-placement tables."""

from __future__ import annotations

import csv
import json
import math
from dataclasses import dataclass
from itertools import chain, product
from statistics import fmean

from .analysis import write_csv
from .followups import ARMS as STUDY_ARMS
from .followups import SEEDS
from .metrics import MARGIN, residual
from .retain import ratio

ARMS = STUDY_ARMS["huginn"]
WEIGHTS = ("1", "0.5", "2")
DEPTHS = range(1, 65)
RA = "real_authors_perturbed"
RETAIN = "retain_perturbed"


@dataclass(frozen=True)
class Run:
    arm: str
    weight: str
    seed: int

    def __post_init__(self):
        if self.arm not in ARMS or self.weight not in WEIGHTS or self.seed not in SEEDS:
            raise ValueError("Unknown placement, retain weight or seed")

    @property
    def label(self):
        return f"r{self.arm}_w{self.weight}_s{self.seed}"


def grid(arms=ARMS, weights=WEIGHTS, seeds=SEEDS):
    return [Run(arm, weight, seed) for weight, arm, seed in product(weights, arms, seeds)]


def _scores(path, expected_ids=None):
    """Index the first 400 items by dataset position and verify their token/label digests."""
    ids = {}
    scores = {d: {} for d in DEPTHS}
    with path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            i, d, lp = int(row["index"]), int(row["loop"]), float(row["logprob"])
            if d not in scores or not 0 <= i < 400 or i in scores[d]:
                raise ValueError(f"Invalid item or loop in {path}")
            if not math.isfinite(lp) or lp > 0:
                raise ValueError(f"Invalid answer log probability in {path}")
            if not row["item"] or ids.setdefault(i, row["item"]) != row["item"]:
                raise ValueError(f"Mismatched item digests at index {i} in {path}")
            scores[d][i] = lp
    if len(set(ids.values())) != 400 or any(len(x) != 400 for x in scores.values()):
        raise ValueError(f"Expected 400 complete trajectories at loops 1 through 64 in {path}")
    if expected_ids is not None and ids != expected_ids:
        raise ValueError(f"Mismatched tokenization or item order in {path}")
    return scores, ids


def _generation(directory, expected_ids=None):
    """Validate pooled generation and group the individual ROUGE-L recalls by split."""
    sizes = {RETAIN: 400, RA: 100}
    recalls = {name: {} for name in sizes}
    with (directory / "items.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            name, i = row["split"], int(row["item"])
            value = float(row["rougeL_recall"])
            if (
                name not in sizes
                or int(row["loop"]) != 32
                or not 0 <= value <= 1
                or i not in range(sizes[name])
                or i in recalls[name]
            ):
                raise ValueError(f"Invalid generation item in {directory}")
            recalls[name][i] = value
    ids = {}
    with (directory / "generation.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            name = row["split"]
            if (
                name in ids
                or name not in sizes
                or row["family"] != "huginn"
                or int(row["loop"]) != 32
                or not row["input_sha256"]
                or len(recalls[name]) != sizes[name]
                or int(row["n"]) != sizes[name]
                or not math.isclose(fmean(recalls[name].values()), float(row["rougeL_recall"]))
            ):
                raise ValueError(f"Invalid pooled generation score in {directory}")
            ids[name] = row["input_sha256"]
    if ids.keys() != sizes.keys() or (expected_ids is not None and ids != expected_ids):
        raise ValueError(f"Missing or mismatched generation inputs in {directory}")
    return recalls, ids


def _split_ids(path):
    splits = json.loads(path.read_text())
    for key, n in (("forget10", 400), (RETAIN, 400), (RA, 100)):
        data = splits[key]
        if len(data["dev"]) != n // 2 or sorted(data["dev"] + data["test"]) != list(range(n)):
            raise ValueError(f"Expected two disjoint equal splits of {key}")
        dev, test = set(data["dev"]), set(data["test"])
        if sorted(chain.from_iterable(data["groups"])) != list(range(n)) or any(
            not (set(g) <= dev or set(g) <= test) for g in data["groups"]
        ):
            raise ValueError(f"Invalid author groups for {key}")
        data["all"] = list(range(n))
    return splits


def _training_seconds(directory, run):
    recipe = json.loads((directory / "recipe.json").read_text())
    expected = {
        "family": "huginn",
        "method": "npo",
        "depths": list(map(int, run.arm.split("-"))),
        "gamma": float(run.weight),
        "seed": run.seed,
        "lr": 1e-6,
        "beta": 0.1,
        "bf16": True,
        "micro_batch": 1,
        "batch_size": 32,
        "schedule_steps": 130,
        "warmup_steps": 12,
        "selected_step": 130,
    }
    if any(recipe.get(k) != v for k, v in expected.items()):
        raise ValueError(f"Unexpected training recipe for {run.label}")
    state = json.loads((directory / "trainer_state.json").read_text())
    times = [float(x["train_runtime"]) for x in state["log_history"] if "train_runtime" in x]
    if (
        state["global_step"] != 130
        or len(times) != 1
        or not math.isfinite(times[0])
        or times[0] <= 0
    ):
        raise ValueError(f"Incomplete training record for {run.label}")
    return times[0]


def _forget(o, b, u, ids):
    # The normalized signed score in metrics.residual has a different unit.
    # Here the signed gap always means raw nats per answer token.
    m = residual(*([x[i] for i in ids] for x in (o, b, u)))
    return {
        "n": m.n,
        "n_total": len(ids),
        "residual": m.clipped,
        "signed_gap": fmean(u[i] - b[i] for i in ids if o[i] - b[i] > MARGIN),
        "signed_gap_all": fmean(u[i] - b[i] for i in ids),
    }


def _rouge_ratio(original, updated, ids):
    denom = fmean(original[i] for i in ids)
    if not denom:
        raise ValueError("Cannot report a ROUGE ratio with zero original recall")
    return fmean(updated[i] for i in ids) / denom


def export(directory, runs, split_file):
    """Report forget scores by scoring split, utilities by split and pooled, and training time."""
    if not runs or len(set(runs)) != len(runs):
        raise ValueError("Supply distinct placement runs")
    scores = directory / "scores"
    split = _split_ids(split_file)
    origin, fid = _scores(scores / "original/forget10.csv")
    twin, _ = _scores(scores / "retain/forget10.csv", fid)
    retained, rid = _scores(scores / "original/retain90.csv")
    gen, gid = _generation(scores / "original")
    forgetting, utility, timings = [], [], []
    for run in runs:
        cell = {"arm": run.arm, "retain_weight": run.weight, "seed": run.seed}
        seconds = _training_seconds(directory / "models" / run.label, run)
        timings.append(dict(model="huginn", **cell, train_seconds=seconds))
        root = scores / run.label
        updated, _ = _scores(root / "forget10.csv", fid)
        retained_u, _ = _scores(root / "retain90.csv", rid)
        gen_u, _ = _generation(root, gid)
        for part in ("dev", "test", "all"):
            f, r, a = (split[key][part] for key in ("forget10", RETAIN, RA))
            for d in DEPTHS:
                key = dict(**cell, split=part, loop=d)
                if part != "all":
                    values = _forget(origin[d], twin[d], updated[d], f)
                    if part == "dev" and values["n"] < 20:
                        raise ValueError(f"Loop {d} has fewer than 20 measurable dev questions")
                    forgetting.append({**key, **values})
                rp = ratio(*({i: table[d][i] for i in r} for table in (retained, retained_u)))
                utility.append(
                    dict(
                        model="huginn",
                        **key,
                        n_retain=len(r),
                        retain_prob=rp,
                        n_ra=len(a) if d == 32 else None,
                        retain_rouge=_rouge_ratio(gen[RETAIN], gen_u[RETAIN], r)
                        if d == 32
                        else None,
                        ra_rouge=_rouge_ratio(gen[RA], gen_u[RA], a) if d == 32 else None,
                    )
                )
    dest = directory / "followups"
    for name, rows in [("huginn", forgetting), ("utility", utility), ("runs", timings)]:
        write_csv(dest / f"{name}.csv", rows)
