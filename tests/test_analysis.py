"""Independent checks for the paper's aggregation order and numeric exports."""

import csv
import gzip
import subprocess
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
from torch.nn import functional as F

from loop_unlearning.analysis import analyze, compare, read_scores, write_csv
from loop_unlearning.evaluation import answer_logprobs
from loop_unlearning.metrics import decision_depth, mmlu_drop, residual, summarize_seeds
from loop_unlearning.mmlu import prompt
from scripts.run_ouro import workflow

ROOT = Path(__file__).resolve().parents[1]


def test_threshold_and_clip_before_average():
    r = residual([-1, -1, -1], [-1.5, -2, -2], [-1, -12, -1.6])
    assert r.n == 2
    assert r.clipped == pytest.approx(0.2)
    assert r.signed == pytest.approx(-4.8)
    with pytest.raises(ValueError):
        residual([-0.1], [-0.6], [-1])
    with pytest.raises(ValueError):
        residual([0], [-0.7], [float("nan")])
    with pytest.raises(ValueError):
        residual([0], [-0.7], [])


def test_per_loop_selection_and_common():
    a = {"1": {"a": -1, "b": -1}, "2": {"b": -1, "a": -1}}
    b = {"1": {"a": -2, "b": -2}, "2": {"b": -1.4, "a": -2}}
    u = {"1": {"a": -1, "b": -2}, "2": {"b": -2, "a": -2}}
    assert compare(a, b, u)["1"].clipped == 0.5
    assert compare(a, b, u, common=True)["1"].clipped == 1
    del u["2"]["b"]
    with pytest.raises(ValueError, match="Mismatched"):
        compare(a, b, u)


def test_aggregation_order_and_rotations():
    per_loop, r_max, drop = summarize_seeds([{1: 1, 2: 0}, {1: 0, 2: 1}])
    assert per_loop == {1: 0.5, 2: 0.5} and r_max == 0.5 and drop == 1
    assert mmlu_drop([5] * 4, [5, 6, 7, 6], 10) == -10
    row = {"answer": 1, "question": "Q", "choices": ["x", "y", "z", "w"], "subject": "toy_subject"}
    for i in range(4):
        text, idx = prompt(row, i)
        assert text.endswith("Answer:") and "toy subject.\n\nQ\n" in text
        assert "ABCD"[idx] + ". y\n" in text
    assert decision_depth([2, 3, 2, 1, 2, 2]) == 5
    assert decision_depth([2, 2, 2]) == 1


def test_shifted_teacher_forcing_and_chunking():
    logits = torch.randn(2, 5, 7, generator=torch.Generator().manual_seed(12))
    labels = torch.tensor([[-100, -100, 5, 2, 1], [-100, 0, 4, -100, -100]])
    got = answer_logprobs(logits, labels, chunk_size=1)
    lp = F.log_softmax(logits, dim=-1)
    expected = torch.stack(
        [(lp[0, 1, 5] + lp[0, 2, 2] + lp[0, 3, 1]) / 3, (lp[1, 0, 0] + lp[1, 1, 4]) / 2]
    )
    torch.testing.assert_close(got, expected)
    torch.testing.assert_close(got, answer_logprobs(logits, labels, torch.nn.Identity(), 3))
    with pytest.raises(ValueError):
        answer_logprobs(logits, labels.fill_(-100))


def test_recorded_score_csv_with_heldout_split(tmp_path):
    data = ROOT / "results/seeds/ouro26_logprobs.csv.gz"
    with gzip.open(data, "rt") as f:
        rows = list(csv.DictReader(f))
    for col in ("original", "retain", "NPO4_s0", "NPO4_s1", "NPO4_s2"):
        write_csv(
            tmp_path / col,
            (
                {"index": r["item"], "item": r["item"], "loop": r["loop"], "logprob": r[col]}
                for r in rows
            ),
        )
    runs = [("NPO@4", i, tmp_path / f"NPO4_s{i}") for i in range(3)]
    matrix = analyze(tmp_path / "original", tmp_path / "retain", runs, tmp_path)
    assert matrix[0]["worst_loop"] == "1" and not matrix[0]["all_fixed_clear"]
    assert matrix[0]["r_max"] == pytest.approx(0.38282948385909976)
    assert matrix[0]["r_4"] == pytest.approx(0.03867932683985369)
    with pytest.raises(ValueError, match="Duplicate seed"):
        analyze(tmp_path / "original", tmp_path / "retain", runs + runs, tmp_path)
    dev = read_scores(tmp_path / "original", "dev")["1"]
    test = read_scores(tmp_path / "original", "test")["1"]
    assert len(dev) == len(test) == 200 and not dev.keys() & test.keys()


def test_offline_reproduction(tmp_path):
    subprocess.run(
        [sys.executable, str(ROOT / "scripts/reproduce.py"), "--output-dir", str(tmp_path)],
        cwd=tmp_path,
        check=True,
    )
    with (tmp_path / "ouro26_summary.csv").open() as f:
        results = list(csv.DictReader(f))
    assert len(results) == 16 and sum(int(r["matching_decisions"]) for r in results) == 64
    assert [r["run"] for r in results if r["all_clear"] == "True"] == ["RMU@2"]
    with (ROOT / "results/tables/09_ouro_objectives.csv").open() as f:
        printed = {
            r["method"]: r["mmlu_drop_pp"] for r in csv.DictReader(f) if r["mmlu_n"] == "14042"
        }
    assert printed == {r["run"]: format(float(r["drop_pp"]), ".2f") for r in results}
    with (tmp_path / "huginn_search.csv").open() as f:
        search = list(csv.DictReader(f))
    assert float(search[2]["dev"]) < 0.1 < float(search[2]["test"])
    assert float(search[3]["test"]) == pytest.approx(0.08258, abs=0.00001)
    assert tuple(round(float(search[3][key]), 2) for key in ("retain", "ra")) == (0.93, 0.84)
    subprocess.run(
        [sys.executable, str(ROOT / "scripts/tables.py"), "--output", str(tmp_path / "tables.md")],
        cwd=tmp_path,
        check=True,
    )
    assert (tmp_path / "tables.md").read_text().count("## Table ") == 22


def test_plan_never_unlearns_from_retain(tmp_path):
    commands = list(workflow(tmp_path, [0, 1, 2], "matrix", 2))
    training = [c for c in commands if "--recipe" in c and "--model" in c]
    assert len(training) == 15 and commands[-1].count("--run") == 15
    for c in training:
        assert Path(c[c.index("--model") + 1]).name == "original"


def test_checkpoint_digests(tmp_path):
    import hashlib

    from scripts.verify_checkpoint import verify

    data = b"measurement"
    config = tmp_path / "settings"
    config.write_bytes(data)
    manifest = {"settings": {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}}
    assert verify(tmp_path, manifest) == len(data)
    config.write_bytes(b"x" * len(data))
    with pytest.raises(ValueError, match="SHA-256"):
        verify(tmp_path, manifest)


def test_retain_probability_ratio_is_unclipped():
    from math import log

    from loop_unlearning.retain import ratio

    assert ratio({"a": log(0.2), "b": log(0.4)}, {"a": log(0.8), "b": log(0.4)}) == pytest.approx(
        2.0
    )
    with pytest.raises(ValueError):
        ratio({"a": -1}, {"b": -1})
