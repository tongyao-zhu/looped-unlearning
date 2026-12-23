"""Plan or run paired TOFU reference training, unlearning, scoring and aggregation."""

import argparse
import shlex
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def workflow(directory, seeds, model, batch, references=None):
    train = [
        sys.executable,
        "-m",
        "loop_unlearning.training",
        "--config",
        str(ROOT / "configs/ouro26.yaml"),
        "--trust-remote-code",
    ]
    evaluate = [
        sys.executable,
        "-m",
        "loop_unlearning.evaluation",
        "--family",
        "ouro",
        "--trust-remote-code",
        "--depths",
        "1",
        "2",
        "3",
        "4",
        "--batch-size",
        str(batch),
    ]

    def csv(name):
        return str(directory / "scores" / (name + ".csv"))

    def score(name, source):
        return [*evaluate, "--model", str(source), "--output", csv(name)]

    refs = references or [directory / "original", directory / "retain"]
    for name, source in zip(("original", "retain"), refs, strict=True):
        if not references:
            yield [*train, "--recipe", name, "--output", str(source)]
        yield score(name, source)
    analysis = [
        sys.executable,
        "-m",
        "loop_unlearning.analysis",
        "--original",
        csv("original"),
        "--retain",
        csv("retain"),
        "--output-dir",
        str(directory / "transfer"),
    ]
    recipes = [f"npo@{k}" for k in range(1, 5)] if model == "matrix" else ["npo@4"]
    recipes.append("loopnpo")
    for recipe in recipes:
        for seed in seeds:
            name = f"{recipe}_s{seed}"
            path = directory / name
            yield [
                *train,
                "--recipe",
                recipe,
                "--model",
                str(refs[0]),
                "--seed",
                str(seed),
                "--output",
                str(path),
            ]
            yield score(name, path)
            analysis.extend(["--run", recipe, str(seed), csv(name)])
    yield analysis


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output-dir", type=Path, default=Path("runs/ouro26"))
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    p.add_argument("--comparison", choices=["last", "matrix"], default="last")
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument(
        "--references",
        nargs=2,
        type=Path,
        metavar=("ORIGINAL", "RETAIN"),
        help="Reuse two local TOFU references and skip both fine-tunes",
    )
    p.add_argument(
        "--execute",
        action="store_true",
        help="Run on one visible GPU and allow pinned custom model code",
    )
    a = p.parse_args()
    if a.batch_size < 1 or len(set(a.seeds)) != len(a.seeds) or min(a.seeds) < 0:
        p.error("Specify a positive batch size and distinct nonnegative seeds")
    if a.references and a.references[0].resolve() == a.references[1].resolve():
        p.error("The original and retain references must differ")
    if a.execute:
        if a.references and not all(x.is_dir() for x in a.references):
            p.error("Missing local reference")
        a.output_dir.mkdir(parents=True, exist_ok=False)
    commands = list(workflow(a.output_dir, a.seeds, a.comparison, a.batch_size, a.references))
    for command in commands:
        print(shlex.join(command), flush=True)
        if a.execute:
            subprocess.run(command, check=True)
    if not a.execute:
        print(f"Plan only ({len(commands)} commands). Run with --execute to train and score.")


if __name__ == "__main__":
    main()
