"""Offline checks of Huginn placement commands, splits and per-seed measurements."""

import csv
import json
import math
from pathlib import Path

import pytest

from loop_unlearning import placement as p
from loop_unlearning.analysis import write_csv
from scripts import run_placement as launch

ROOT = Path(__file__).resolve().parents[1]


def option(cmd, name):
    return cmd[cmd.index(name) + 1]


def test_full_plan_uses_physical_loops_and_a_common_start(tmp_path):
    runs = p.grid()
    assert len(runs) == len(set(runs)) == len({r.label for r in runs}) == 36
    cmds = list(launch.workflow(tmp_path, runs, (Path("source"), Path("control"))))
    train = [c for c in cmds if c[2] == "loop_unlearning.training"]
    tf = [c for c in cmds if c[2] == "loop_unlearning.evaluation"]
    gen = [c for c in cmds if c[2] == "loop_unlearning.utility"]
    assert (len(train), len(tf), len(gen)) == (36, 75, 37)
    for run, cmd in zip(runs, train, strict=True):
        depths = cmd[cmd.index("--depths") + 1 : cmd.index("--output")]
        assert depths == run.arm.split("-") and depths[-1] == "8"
        assert option(cmd, "--model") == "source"
        assert option(cmd, "--recipe") == "loopnpo-" + run.weight
        assert int(option(cmd, "--seed")) == run.seed
        assert Path(option(cmd, "--output")).name == run.label
    assert all(
        c[c.index("--depths") + 1 : c.index("--split")] == list(map(str, range(1, 65))) for c in tf
    )
    assert all(option(c, "--limit") == "400" for c in tf)
    assert all(option(c, "--depths") == "32" and "--items-output" in c for c in gen)
    assert "--original" not in gen[0]
    assert all(option(c, "--original") == option(gen[0], "--output") for c in gen[1:])
    assert not list(tmp_path.iterdir())


def test_plan_and_validation(tmp_path, capsys):
    out = tmp_path / "new run"
    launch.main(
        ["--output-dir", str(out), "--arms", "2-4-6-8", "--retain-weights", "1", "--seeds", "0"]
    )
    text = capsys.readouterr().out
    assert "--recipe original" in text and "--recipe retain" in text
    assert "--depths 2 4 6 8" in text and "Plan only. 1 unlearning" in text
    assert not out.exists()
    for invalid in (["--seeds", "1", "1"], ["--references", "a", "a"], ["--arms", "1-8"]):
        with pytest.raises(SystemExit):
            launch.main(invalid)


def test_placement_hyperparameters():
    yaml = pytest.importorskip("yaml")
    pytest.importorskip("torch")
    from loop_unlearning.training import resolve_recipe

    cfg = yaml.safe_load((ROOT / "configs/huginn_placement.yaml").read_text())
    base = yaml.safe_load((ROOT / "configs/huginn.yaml").read_text())
    for k in ("pretrained", "revision", "family", "finetune"):
        assert cfg[k] == base[k]
    for r in p.grid():
        depths = list(map(int, r.arm.split("-")))
        recipe = resolve_recipe(cfg, f"loopnpo-{r.weight}", seed=r.seed, depths=depths)
        assert recipe.family == "huginn" and recipe.method == "npo"
        assert recipe.depths == depths and recipe.seed == r.seed
        assert recipe.gamma == float(r.weight) and recipe.forget_weight == 1.0
        assert recipe.lr == 1e-6 and recipe.beta == 0.1 and recipe.bf16
        assert (recipe.micro_batch, recipe.steps, recipe.warmup) == (1, 130, 12)


def test_gap_units_and_boundary():
    # Two measurable questions, one exactly at the excluded 0.5 margin.
    row = p._forget([-1, -1, -1], [-3, -2, -1.5], [-2, -2.5, -1], range(3))
    assert (row["n"], row["n_total"]) == (2, 3)
    assert row["residual"] == 0.25
    assert row["signed_gap"] == 0.25 and row["signed_gap_all"] == pytest.approx(1 / 3)
    with pytest.raises(ValueError, match="zero original"):
        p._rouge_ratio([0, 0], [0.1, 0.2], range(2))


def test_rebuild_one_run_from_per_item_files(tmp_path):
    run = p.Run("2-4-6-8", "1", 1)
    (tmp_path / "placement.json").write_text(json.dumps([vars(run)]))
    model = tmp_path / "models" / run.label
    model.mkdir(parents=True)
    recipe = {
        "family": "huginn",
        "method": "npo",
        "depths": [2, 4, 6, 8],
        "gamma": 1,
        "seed": 1,
        "lr": 1e-6,
        "beta": 0.1,
        "bf16": True,
        "micro_batch": 1,
        "batch_size": 32,
        "schedule_steps": 130,
        "warmup_steps": 12,
        "selected_step": 130,
    }
    (model / "recipe.json").write_text(json.dumps(recipe))
    (model / "trainer_state.json").write_text(
        json.dumps({"global_step": 130, "log_history": [{"train_runtime": 123.45}]})
    )

    def scores(name, file, value):
        write_csv(
            tmp_path / "scores" / name / file,
            (
                {"index": i, "item": f"id{i}", "loop": d, "logprob": value(d)}
                for d in range(1, 65)
                for i in range(400)
            ),
        )

    scores("original", "forget10.csv", lambda d: -1)
    scores("retain", "forget10.csv", lambda d: -3)
    scores(run.label, "forget10.csv", lambda d: -1.5 if d == 1 else -3.2)
    scores("original", "retain90.csv", lambda d: -1)
    scores(run.label, "retain90.csv", lambda d: -1 - math.log(2))

    splits = json.loads((ROOT / "results/followups/splits.json").read_text())
    for label in ("original", run.label):
        rows = []
        pooled = []
        for split, n in [(p.RETAIN, 400), (p.RA, 100)]:
            dev = set(splits[split]["dev"])
            for i in range(n):
                val = 1.0 if label == "original" else 0.6 if i in dev else 0.8
                rows.append({"split": split, "item": i, "loop": 32, "rougeL_recall": val})
            pooled.append(
                {
                    "split": split,
                    "loop": 32,
                    "family": "huginn",
                    "n": n,
                    "input_sha256": split,
                    "rougeL_recall": 1 if label == "original" else 0.7,
                }
            )
        write_csv(tmp_path / "scores" / label / "items.csv", rows)
        write_csv(tmp_path / "scores" / label / "generation.csv", pooled)

    launch.main(["--export-only", "--output-dir", str(tmp_path)])

    def table(name):
        with (tmp_path / "followups" / f"{name}.csv").open(newline="") as f:
            return list(csv.DictReader(f))

    forget, util, timing = table("huginn"), table("utility"), table("runs")
    assert (len(forget), len(util), len(timing)) == (128, 192, 1)
    assert {float(r["residual"]) for r in forget if r["loop"] == "1"} == {0.75}
    assert all(float(r["residual"]) == 0 for r in forget if r["loop"] != "1")
    assert all(float(r["retain_prob"]) == pytest.approx(0.5) for r in util)
    assert all(not r["ra_rouge"] for r in util if r["loop"] != "32")
    for split, target in [("dev", 0.6), ("test", 0.8), ("all", 0.7)]:
        row = next(r for r in util if r["loop"] == "32" and r["split"] == split)
        assert float(row["retain_rouge"]) == pytest.approx(target)
        assert float(row["ra_rouge"]) == pytest.approx(target)
    assert float(timing[0]["train_seconds"]) == 123.45
    tf = tmp_path / "scores" / run.label / "forget10.csv"
    with pytest.raises(ValueError, match="tokenization"):
        p._scores(tf, {})
    with tf.open("a") as f:
        f.write("0,id0,1,-1\n")
    with pytest.raises(ValueError, match="Invalid item"):
        p._scores(tf)
