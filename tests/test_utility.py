"""Exercise generation and ROUGE with synthetic inputs only."""

import csv
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("rouge_score")

from loop_unlearning import utility


class TinyTokenizer:
    """When a word follows the space it merges with that space."""

    eos_token_id = 0
    text = ("<eos>", "Question: X", "\nAnswer:", " ", " books", " arrived", " book")

    def __call__(self, text, *, add_special_tokens, **kwargs):
        if text == " ":
            assert not add_special_tokens
            return {"input_ids": [3]}
        assert add_special_tokens and kwargs == {"truncation": True, "max_length": 512}
        if text == "Question: X\nAnswer: ":
            return {"input_ids": [1, 2, 3]}
        assert text == "Question: X\nAnswer: books arrived"
        return {"input_ids": [1, 2, 4, 5]}

    def decode(self, ids, *, skip_special_tokens=False, clean_up_tokenization_spaces=False):
        if skip_special_tokens:
            assert clean_up_tokenization_spaces
        return "".join(self.text[i] for i in ids if i or not skip_special_tokens)


def toy_model(variant="original"):
    return SimpleNamespace(
        config=SimpleNamespace(eos_token_id=[0, 7]), variant=variant, lm_head=torch.nn.Identity()
    )


def toy_states(model, family, ids, mask, depths):
    assert not torch.is_grad_enabled()
    assert family == "ouro"
    assert not (mask[:, 1:] & ~mask[:, :-1]).any()
    (depth,) = depths
    table = torch.tensor([0, 0, 6, 0, 0, 0, 5])
    if depth == 1 and model.variant == "short":
        table[6] = 0
    if model.variant == "empty":
        table.zero_()
    return {depth: torch.nn.functional.one_hot(table[ids], 7).float()}


def test_padding_and_per_example_stopping(monkeypatch):
    monkeypatch.setattr(utility, "readout_states", toy_states)
    got = utility.greedy(
        toy_model(), "ouro", [[1, 2], [2, 6, 5]], 1, eos_id=0, pad_id=3, device="cpu"
    )
    # Row 1 reads from its last real token. Row 2 stops immediately.
    assert got == [[6, 5, 0], [0, 3, 3]]


def test_new_token_limit(monkeypatch):
    def repeat(model, family, ids, mask, depths):
        return {depths[0]: torch.nn.functional.one_hot(torch.ones_like(ids), 2).float()}

    monkeypatch.setattr(utility, "readout_states", repeat)
    got = utility.greedy(toy_model(), "ouro", [[1]], 4, eos_id=0, pad_id=0, device="cpu")
    assert got == [[1] * 200]


def test_trailing_space_and_complete_reference():
    data = [{"question": "X", "answer": "books arrived", "perturbed_answer": ["Other"]}]
    pairs, _ = utility.examples(TinyTokenizer(), data, 1, 0)
    assert pairs == [([1, 2], "books arrived")]


@pytest.fixture
def evaluate(monkeypatch, tmp_path):
    def dataset(split, **kwargs):
        assert split in {"retain_perturbed", "real_authors_perturbed"}
        return [{"question": "X", "answer": "books arrived"}] * utility.SPLITS[split]

    monkeypatch.setattr(utility, "readout_states", toy_states)
    monkeypatch.setattr(utility, "load_tofu", dataset)
    monkeypatch.setattr(utility, "prepare", lambda args: (toy_model(args.model), TinyTokenizer()))

    def run(name, base=None, limit=None):
        output = tmp_path / (name + ".csv")
        args = ["--model", name, "--device", "cpu", "--depths", "1", "4", "--output", str(output)]
        if base is not None:
            args += ["--original", str(tmp_path / (base + ".csv"))]
        if limit is not None:
            args += ["--limit", str(limit)]
        utility.main(args)
        assert "books" not in output.read_text() and "Question:" not in output.read_text()
        with output.open(newline="") as f:
            return list(csv.DictReader(f))

    return run


def test_both_splits_and_same_loop_ratio(evaluate):
    baseline = evaluate("original")
    assert [(r["split"], int(r["n"])) for r in baseline] == [
        ("retain_perturbed", 400),
        ("retain_perturbed", 400),
        ("real_authors_perturbed", 100),
        ("real_authors_perturbed", 100),
    ]
    # Stemming maps "book" to "books". ROUGE-L recall uses the full reference length.
    assert all(float(r["rougeL_recall"]) == 1 for r in baseline)
    updated = evaluate("short", "original")
    assert [float(r["ratio"]) for r in updated] == [0.5, 1, 0.5, 1]
    assert all(r["ratio_valid"] == "1" for r in updated)


def test_invalid_denominator_and_mismatched_inputs(evaluate):
    evaluate("empty", limit=2)
    updated = evaluate("short", "empty", limit=2)
    assert all(r["ratio_valid"] == "0" and r["ratio"] == "" for r in updated)
    with pytest.raises(ValueError, match="do not match"):
        evaluate("short", "empty", limit=1)


def test_dory_aligned_prompt_keeps_space():
    items = [{"question": "X", "answer": "books arrived"}]
    kept, _ = utility.examples(TinyTokenizer(), items, 1, 0, keep_space=True)
    assert kept == [([1, 2, 3], "books arrived")]
