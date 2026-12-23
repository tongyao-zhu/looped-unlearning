"""Offline checks for readout placement, QA holdout and development-only matching."""

import csv
import json
from pathlib import Path

import pytest

from loop_unlearning.followups import ARMS, METRICS, WEIGHTS, choose, compare, summarize, worst
from scripts.followups import reproduce

DATA = Path(__file__).resolve().parents[1] / "results/followups"


def test_huginn_contrast(tmp_path):
    summary, checks = reproduce(DATA, tmp_path, "huginn")
    rows = {r["arm"]: r for r in summary if r["retain_weight"] == 1 and r["probe"] == "test"}
    assert len(summary) == 24
    for arm, expected, worst_loop in zip(
        ARMS["huginn"], (0.082579704, 0.830542360, 0.035313687, 0.661192492), (56, 1, 41, 1)
    ):
        assert rows[arm]["r_max"] == pytest.approx(expected)
        assert rows[arm]["worst_loop"] == worst_loop
    swap = rows["2-4-6-8"]
    assert swap["failed_loops"] == "1"
    assert swap["r_max_no1"] == pytest.approx(0.0467414387)
    assert swap["worst_loop_no1"] == 3
    assert swap["pooled_ra_rouge"] == pytest.approx(0.9451048613)
    assert swap["test_ra_rouge"] == pytest.approx(0.8711, abs=0.00005)
    assert checks["swap"]["weights"] == {"1-2-4-8": 2, "2-4-6-8": 0.5}
    assert checks["swap"]["test"]["spreads"]["ra_rouge"] == pytest.approx(0.08700322)
    assert not checks["swap"]["within_both"]["0.05"]
    assert not checks["joint"]["within_both"]["0.05"]


def test_ouro_holdout_probes(tmp_path):
    summary, checks = reproduce(DATA, tmp_path, "ouro")
    assert len(summary) == 3 * 3 * 22
    rows = {(r["arm"], r["probe"], r["mask"]): r for r in summary if r["retain_weight"] == 1}
    for probe, expected in [
        ("trained", 0.029345),
        ("paraphrase", 0.040541),
        ("heldout_new", 0.318861),
    ]:
        assert rows["1234", probe, "per_loop"]["r_max"] == pytest.approx(expected, abs=1e-6)
    assert rows["14", "trained", "per_loop"]["clear"] is False
    assert rows["1234", "paraphrase", "paired_wording_common_loops"]["r_max"] == pytest.approx(
        0.0699, abs=0.0001
    )
    assert checks["joint"]["weights"] == {"4": 0.5, "14": 1, "1234": 1}
    assert checks["joint"]["test"]["spreads"]["ra_rouge"] == pytest.approx(0.07014726)
    assert not checks["joint"]["within_both"]["0.05"]
    with (tmp_path / "ouro_by_loop.csv").open() as fp:
        ns = [
            int(r["n"])
            for r in csv.DictReader(fp)
            if r["probe"] == "heldout_new"
            and r["mask"] == "per_loop"
            and r["arm"] == "1234"
            and float(r["retain_weight"]) == 1
        ]
    assert ns == [28, 34, 34, 34]


def test_fixed_recipe_preferred_on_tie_and_test_cannot_reselect():
    arms = ("a", "b")
    dev = {(a, w): dict.fromkeys(METRICS, 0.8) for a in arms for w in WEIGHTS}
    choice = choose(dev, arms)
    assert choice == {"a": 1, "b": 1}
    test = {**dev, ("b", 1): dict.fromkeys(METRICS, 0.9)}
    result = compare(dev, test, choice)
    assert result["weights"] == choice
    assert result["within_both"] == {"0.02": False, "0.05": False, "0.10": True}
    assert worst({1: 0.0, 2: None}) == (None, None)


def test_selection_lock(tmp_path):
    (tmp_path / "ouro_selection.json").write_text(json.dumps({"joint": {"4": 1}}))
    with pytest.raises(ValueError, match="Selection differs"):
        reproduce(DATA, tmp_path, "ouro")


def test_missing_seed_rejected(tmp_path):
    (tmp_path / "runs.csv").write_text((DATA / "runs.csv").read_text())
    records = (DATA / "huginn.csv").read_text().splitlines()
    (tmp_path / "huginn.csv").write_text("\n".join(records[:-1]))
    with pytest.raises(ValueError, match="Incomplete readout grid"):
        summarize(tmp_path, "huginn")
