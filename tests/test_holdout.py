"""Synthetic CPU checks for the within-author split, scoring and exports."""

import csv
import itertools
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("torch")
pytest.importorskip("yaml")
pytest.importorskip("rouge_score")

from loop_unlearning import holdout as h
from loop_unlearning import utility

PROTOCOL = Path(__file__).resolve().parents[1] / "results" / "followups"


def mock_data():
    def rows(prefix, n):
        return [{"question": f"{prefix}{i}", "answer": f"Answer {i}"} for i in range(n)]

    f, r = rows("f", 400), rows("r", 3600)
    r[440]["question"] = r[100]["question"]
    return {
        "full": r + f,
        "forget10": f,
        "retain90": r,
        h.FORGET: [
            {**x, "paraphrased_question": f"p{i}", "paraphrased_answer": "unused"}
            for i, x in enumerate(f)
        ],
        h.RETAIN: r[:400],
        h.RA: rows("a", 100),
    }


def test_split_and_alternative_wording(monkeypatch):
    d = mock_data()
    indices = h.checked_split(d)
    assert indices == [*range(400, 440), *range(460, 3600)]
    monkeypatch.setattr(h, "encode_qa", lambda tokenizer, question, answer: (question, answer))
    ds = h.training_set(None, d, indices)
    assert len(ds) == 240 and len(ds.retain) == 3180
    assert [q for q, a in ds.examples] == [f"f{i}" for i in range(400) if i % 20 < 12]
    assert h.encode(None, d[h.FORGET][14], "paraphrased_question") == ("p14", "Answer 14")
    d[h.FORGET].reverse()
    with pytest.raises(ValueError, match="order"):
        h.checked_split(d)


def test_registered_schedule(capsys):
    h.main(["train", "--dry-run", "--arm", "14", "--retain-weight", "0.5", "--seed", "1"])
    s = json.loads(capsys.readouterr().out)
    assert s["depths"] == [1, 4] and s["schedule_steps"] == 80 and s["warmup_steps"] == 7
    assert s["bf16"] and s["retain_weight"] == "0.5" and s["seed"] == 1
    for arm, weight, seed in itertools.product(h.ARMS, h.WEIGHTS, h.SEEDS):
        p = h.recipe(arm, weight, seed)
        assert p.depths == list(map(int, arm)) and p.gamma == float(weight)
        assert p.lr == 1e-5 and p.micro_batch == 1 and p.beta == 0.1 and p.seed == seed


def test_utility_item_order(tmp_path, monkeypatch):
    summary = tmp_path / "summary.csv"
    items = tmp_path / "items.csv"
    fake = SimpleNamespace(config=SimpleNamespace(eos_token_id=0))
    monkeypatch.setattr(utility, "prepare", lambda x: (fake, None))
    monkeypatch.setattr(utility, "load_tofu", lambda s, **kw: [None] * 2)
    monkeypatch.setattr(utility, "examples", lambda *a, **kw: ([0, 1], "dummy"))
    monkeypatch.setattr(utility, "score_items", lambda *a: [0.125, 0.625])
    utility.main(
        [
            "--model",
            "dummy",
            "--limit",
            "2",
            "--output",
            str(summary),
            "--depths",
            "4",
            "--items-output",
            str(items),
        ]
    )
    with items.open() as stream:
        rows = list(csv.DictReader(stream))
    assert [(r["split"], r["loop"], r["item"]) for r in rows] == [
        (s, "4", str(i)) for s in (h.RETAIN, h.RA) for i in (0, 1)
    ]
    with summary.open() as stream:
        assert [float(r["rougeL_recall"]) for r in csv.DictReader(stream)] == [0.375, 0.375]


def scores(lp):
    return {k: {"forget_lp": [lp] * 400, "paraphrase_lp": [lp] * 400} for k in h.LOOPS}


def test_reference_masks_and_gaps():
    orig, ref, out = scores(-1), scores(-2), scores(-1.8)
    orig[1]["forget_lp"][0] = -1.5
    orig[1]["paraphrase_lp"][1] = -1.5
    out[1]["forget_lp"][0] = -6
    orig[4]["forget_lp"][12] = -1.95
    rows = {
        (r["probe"], r["loop"], r["mask"]): r
        for r in h.residual_rows(orig, ref, out, {"trained": h.TRAIN, "heldout": [12]})
    }
    assert rows["trained", 1, "per_loop"]["n"] == 239
    assert rows["trained", 2, "common_loops"]["n"] == 239
    assert rows["trained", 2, "paired_wording"]["n"] == 240
    assert rows["trained", 2, "paired_wording_common_loops"]["n"] == 238
    assert rows["trained", 1, "per_loop"]["residual"] == pytest.approx(0.2)
    assert rows["trained", 1, "per_loop"]["signed_gap"] == pytest.approx(0.2)
    assert rows["trained", 1, "per_loop"]["signed_gap_all"] == pytest.approx((239 * 0.2 - 4) / 240)
    assert rows["heldout", 4, "per_loop"]["residual"] is None


def test_export_full_grid(tmp_path):
    scores_root = tmp_path / "scores"
    table = tmp_path / "tables"

    def write_model(name, role, lp, **info):
        path = scores_root / name
        path.mkdir(parents=True)
        data = scores(lp)
        if role != "retain":
            for row in data.values():
                row.update(retain_lp=[-1.0] * 400, retain_rouge=[0.2] * 400, ra_rouge=[0.25] * 100)
        h.save(
            path / "metadata.json",
            {"role": role, "inputs": dict.fromkeys(data[1], "dummy"), "batch_size": 32, **info},
        )
        h.save(path / "scores.json", data)

    write_model("original", "original", -1)
    write_model("retain", "retain", -2)
    for a, w, s in itertools.product(h.ARMS, h.WEIGHTS, h.SEEDS):
        write_model(
            f"{a}-{w}-{s}", "updated", -1.9, arm=a, retain_weight=w, seed=s, train_seconds=10
        )
    args = [
        "aggregate",
        "--scores",
        str(scores_root),
        "--protocol",
        str(PROTOCOL),
        "--output",
        str(table),
    ]
    h.main(args)
    for filename, total in (("runs", 27), ("utility", 324), ("ouro", 2376)):
        with (table / f"{filename}.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        assert len(rows) == total
        with (PROTOCOL / f"{filename}.csv").open() as stream:
            assert list(rows[0]) == next(csv.reader(stream))
    path = scores_root / "retain/metadata.json"
    meta = h.read(path)
    meta["inputs"]["forget_lp"] = "different"
    h.save(path, meta)
    with pytest.raises(ValueError, match="Input mismatch"):
        h.main([*args[:-1], str(tmp_path / "bad")])
