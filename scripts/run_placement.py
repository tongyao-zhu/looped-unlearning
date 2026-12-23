"""Plan or run the Huginn supervision-placement study on a single visible GPU."""

import argparse
import json
import shlex
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from loop_unlearning.placement import ARMS, SEEDS, WEIGHTS, Run, export, grid


def workflow(directory, runs, references=None, dataset=None):
    """Construct commands in dependency order. All runs start from the same original."""
    options = ["--trust-remote-code"]
    if dataset:
        options += ["--dataset", str(dataset)]
    train = [
        sys.executable,
        "-m",
        "loop_unlearning.training",
        *options,
        "--config",
        str(ROOT / "configs/huginn_placement.yaml"),
    ]
    scores = directory / "scores"
    models = directory / "models"
    refs = references or [models / "original", models / "retain"]

    def evaluate(label, model):
        dest = scores / label
        common = [*options, "--family", "huginn", "--model", str(model), "--dtype", "bfloat16"]
        # One forward trajectory yields all 64 physical readouts on a fixed prefix.
        for split in ("forget10", "retain90"):
            if split == "retain90" and label == "retain":
                continue
            yield [
                sys.executable,
                "-m",
                "loop_unlearning.evaluation",
                *common,
                "--batch-size",
                "1",
                "--depths",
                *map(str, range(1, 65)),
                "--split",
                split,
                "--limit",
                "400",
                "--output",
                str(dest / f"{split}.csv"),
            ]
        if label == "retain":
            return
        original = ["--original", str(scores / "original/generation.csv")]
        yield [
            sys.executable,
            "-m",
            "loop_unlearning.utility",
            *common,
            "--batch-size",
            "32",
            "--depths",
            "32",
            "--output",
            str(dest / "generation.csv"),
            "--items-output",
            str(dest / "items.csv"),
            *(original if label != "original" else []),
        ]

    for name, path in zip(("original", "retain"), refs, strict=True):
        if not references:
            yield [*train, "--recipe", name, "--output", str(path)]
        yield from evaluate(name, path)
    for run in runs:
        path = models / run.label
        yield [
            *train,
            "--recipe",
            f"loopnpo-{run.weight}",
            "--model",
            str(refs[0]),
            "--seed",
            str(run.seed),
            "--depths",
            *run.arm.split("-"),
            "--output",
            str(path),
        ]
        yield from evaluate(run.label, path)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output-dir", type=Path, default=Path("runs/placement"))
    p.add_argument("--references", nargs=2, type=Path, metavar=("ORIGINAL", "RETAIN"))
    p.add_argument("--dataset", type=Path, help="Optional local TOFU directory in dataset order")
    p.add_argument("--arms", nargs="+", choices=ARMS)
    p.add_argument("--retain-weights", nargs="+", choices=WEIGHTS)
    p.add_argument("--seeds", nargs="+", type=int, choices=SEEDS)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="Print the plan only (default)")
    mode.add_argument(
        "--execute", action="store_true", help="Train and score with custom model code"
    )
    mode.add_argument("--export-only", action="store_true", help="Rebuild tables from saved scores")
    args = p.parse_args(argv)
    directory = args.output_dir
    manifest = directory / "placement.json"
    if args.export_only:
        if any((args.references, args.dataset, args.arms, args.retain_weights, args.seeds)):
            p.error("--export-only uses the saved grid. Specify only --output-dir.")
        runs = [Run(**entry) for entry in json.loads(manifest.read_text())]
    else:
        for values in (args.arms, args.seeds, args.retain_weights):
            if values and len(set(values)) != len(values):
                p.error("Specify each arm, weight and seed only once")
        if args.references and args.references[0].resolve() == args.references[1].resolve():
            p.error("The two references must differ")
        runs = grid(args.arms or ARMS, args.retain_weights or WEIGHTS, args.seeds or SEEDS)
        if args.execute:
            if args.references and not all(x.is_dir() for x in args.references):
                p.error("Both local Huginn references must exist")
            if args.dataset:
                names = (
                    "full",
                    "forget10",
                    "retain90",
                    "retain_perturbed",
                    "real_authors_perturbed",
                )
                if not all((args.dataset / f"{n}.jsonl").is_file() for n in names):
                    p.error("The local TOFU directory must contain all five split files")
            directory.mkdir(parents=True, exist_ok=False)
            manifest.write_text(json.dumps([vars(run) for run in runs], indent=2) + "\n")
        for command in workflow(directory, runs, args.references, args.dataset):
            print(shlex.join(command), flush=True)
            if args.execute:
                subprocess.run(command, check=True)
        if not args.execute:
            print(f"Plan only. {len(runs)} unlearning runs. Use --execute to train and score.")
            return
    export(directory, runs, ROOT / "results/followups/splits.json")
    print(f"Wrote per-seed tables to {directory / 'followups'}")


if __name__ == "__main__":
    main()
