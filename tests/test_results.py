"""Regression checks against the paper, independent of the plotting code."""

import csv
import itertools
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

import pytest

RESULTS = Path(__file__).resolve().parents[1] / "results"


def rows(name):
    with (RESULTS / f"{name}.csv").open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def groups(name, *keys):
    grouped = defaultdict(list)
    for r in rows(name):
        grouped[tuple(r[k] for k in keys)].append(r)
    return grouped


def average(records, field="residual"):
    return mean(float(r[field]) for r in records)


@pytest.mark.parametrize(
    ("name", "label", "loops"),
    [
        ("objectives", "method", dict.fromkeys(["NPO", "SimNPO", "GradDiff", "RMU"], (1, 2, 3, 4))),
        (
            "families",
            "model",
            {
                "Huginn": (4, 8, 16, 32),
                "Parcae": (1, 2, 4, 8),
                "Dory": (1, 2, 3, 4),
                "Inkling": (1, 2, 3, 4, 5),
            },
        ),
    ],
)
def test_complete_transfer_matrices(name, label, loops):
    cells = groups(name, label, "target", "readout")
    assert set(cells) == {
        (key, str(k), str(j))
        for key, depths in loops.items()
        for k, j in itertools.product(depths, repeat=2)
    }
    for (key, k, _), records in cells.items():
        seeds = [1001, 1002, 1003] if key == "Inkling" else [0, 1, 2]
        if (key, k) == ("GradDiff", "1"):
            seeds = [3, 4, 5, 6]
        assert sorted(int(r["seed"]) for r in records) == seeds
        assert all(0 <= float(r["residual"]) <= 1 for r in records)


def test_npo_overview():
    cells = groups("objectives", "method", "target", "readout")
    assert [[round(average(cells["NPO", k, j]), 2) for j in "1234"] for k in "1234"] == [
        [0, 0.21, 0.29, 0.33],
        [0.24, 0.03, 0.20, 0.25],
        [0.29, 0.12, 0.03, 0.05],
        [0.38, 0.26, 0.10, 0.04],
    ]
    joint = groups("loopnpo", "method", "readout")
    mixture = {r["method"]: r for r in rows("mixture")}
    for j in "1234":
        assert average(joint["LoopNPO", j]) <= 0.1
        assert average(joint["Mixture NPO", j]) == pytest.approx(
            float(mixture["Mixture NPO"]["residual_" + j])
        )


def test_printed_ouro_scores_round_once():
    cells = groups("objectives", "method", "target", "readout")
    full = [r for r in rows("tables/09_ouro_objectives") if r["mmlu_n"] == "14042"]
    assert len(full) == 16
    for r in full:
        method, target = r["method"].split("@")
        for j in "1234":
            assert r["r" + j] == f"{average(cells[method, target, j]):.2f}"


def test_full_mmlu_and_wmdp():
    cells = groups("wmdp", "target", "readout", "task")
    assert len(cells) == 5 * 4 * 2
    for (_, _, task), records in cells.items():
        assert sorted(r["seed"] for r in records) == ["0", "1", "2"]
        assert {int(r["questions"]) for r in records} == {{"MMLU": 14042, "WMDP-bio": 1273}[task]}
    printed = {r["loops"]: r for r in rows("tables/10_wmdp_aggregates") if r["lr"] == "2×10^-5"}
    runs = groups("wmdp", "target", "task", "seed")

    def drop(r):
        return float(r["original_pct"]) - float(r["unlearned_pct"])

    for target in ["1", "2", "3", "4", "all"]:
        row = printed["1,2,3,4" if target == "all" else target]
        for j in "1234":
            acc = average(cells[target, j, "WMDP-bio"], "unlearned_pct")
            assert row["acc" + j] == f"{acc:.1f}"
        # Table B.4 takes the worst loop per seed before averaging seeds.
        worst_acc = [
            max(float(r["unlearned_pct"]) for r in runs[target, "WMDP-bio", seed]) for seed in "012"
        ]
        worst_drop = [max(map(drop, runs[target, "MMLU", seed])) for seed in "012"]
        assert row["max_acc"] == f"{mean(worst_acc):.1f}"
        assert row["max_drop_pp"] == f"{mean(worst_drop):.1f}"
        assert row["drop4_pp"] == f"{mean(map(drop, cells[target, '4', 'MMLU'])):.1f}"


def test_tying_and_substitution():
    trajectories = groups("weight_tying", "setting", "step")
    assert len(trajectories) == 24
    assert all(len(r) == 3 for r in trajectories.values())
    for setting, records in groups("update_norm", "setting").items():
        if setting != ("matched",):
            for j in "14":
                assert average(records, "residual_" + j) == pytest.approx(
                    average(trajectories[setting[0], "130"], "residual_" + j)
                )
    replay = groups("block_replay", "model", "route")
    trans = groups("state_transplant", "method", "route")
    assert round(average(replay["Dory", "UUUO"], "residual_4"), 3) == 0.997
    assert round(average(replay["Ouro", "UUUO"], "residual_4"), 3) == 0.519
    assert round(average(trans["RMU@1", "UUOO"], "residual_4"), 2) == 0.30
    assert round(average(trans["NPO@4", "UUOO"], "residual_4"), 2) == 0.76


def test_reinjection():
    data = groups("reinjection", "kappa")
    assert len(data) == 20
    for records in data.values():
        assert len(records) == 3
        # The pre-unlearning gain is measured only once at a given kappa.
        assert len({r["gain_1_to_2"] for r in records}) == 1
    assert round(average(data["1.0",], "gain_1_to_2"), 2) == 0.69
    assert round(average(data["2.0",], "gain_1_to_2"), 2) == 0.35


def test_huginn_held_out_coverage():
    grid = groups("huginn", "supervised")
    assert len(grid) == 9
    expected = Counter(itertools.product(range(3), range(1, 65)))
    for records in grid.values():
        assert Counter((int(r["seed"]), int(r["readout"])) for r in records) == expected
    cells = groups("huginn", "supervised", "readout")
    worst = [max(average(cells[f"1-2-4-{k}", str(j)]) for j in range(1, 65)) for k in range(5, 9)]
    assert [round(x, 3) for x in worst] == [0.457, 0.261, 0.140, 0.083]


def test_table_retention_and_utility():
    cells = groups("mixture_retain", "method", "readout")
    printed = {r["method"]: r["retain"] for r in rows("tables/01_weighted_output")}
    for r in rows("mixture"):
        method = r["method"]
        assert r["printed_retain"] == printed[method] == f"{float(r['retain_ratio']):.2f}"
        if method in {"Mixture SimNPO", "Mixture GradDiff"}:
            minimum = min(average(cells[method, j], "retain_ratio") for j in "1234")
            assert float(r["retain_ratio"]) == pytest.approx(minimum)
    assert len(rows("injection")) == 10
    assert [round(float(r["delta_mmlu_pp"]), 1) for r in rows("scaling")] == [
        -0.4,
        -1.1,
        -2.3,
        -4.8,
        -7.2,
        -11.1,
    ]
    dense = [r for r in rows("coverage") if r["supervision"] == "dense"]
    assert len(dense) == 4
    assert max(float(r["max_residual"]) for r in dense) < 0.04
