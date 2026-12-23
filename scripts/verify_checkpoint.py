"""Verify an existing local snapshot against the archived FP32 checkpoint digests."""

import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def verify(directory, manifest):
    total = 0
    for name, record in manifest.items():
        path = directory / name
        if Path(name).name != name or not path.is_file() or path.stat().st_size != record["bytes"]:
            raise ValueError(f"Missing file or size mismatch for {name}")
        with path.open("rb") as f:
            digest = hashlib.file_digest(f, "sha256").hexdigest()
        if digest != record["sha256"]:
            raise ValueError(f"SHA-256 mismatch for {name}")
        total += record["bytes"]
    return total


def main():
    manifest = json.loads((ROOT / "results/checkpoint_files.json").read_text())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=manifest)
    parser.add_argument("directory", type=Path)
    a = parser.parse_args()
    checked = verify(a.directory, manifest[a.role])
    print(f"{a.role} matches {len(manifest[a.role])} files ({checked:,} bytes).")


if __name__ == "__main__":
    main()
