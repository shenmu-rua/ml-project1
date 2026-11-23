"""Python entry point for DVC that also works in an unactivated Windows venv.

    python -m src.manage_data build
    python -m src.manage_data status
    python -m src.manage_data verify-splits

Generated CSVs can also be recreated without the DVC CLI wrapper:
``python -m src.data_pipeline all``.
"""

import argparse
import csv
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def verify_splits(data_dir):
    """Check saved CSV headers and hashes without regenerating data."""
    from src.data_pipeline import sha256
    from src.features import INPUT_COLUMNS, TARGET_COLUMN

    required = {*INPUT_COLUMNS, TARGET_COLUMN}
    paths = [data_dir / "splits" / f"{name}.csv" for name in ("train", "val", "test")]
    for path in paths:
        with path.open(encoding="utf-8-sig", newline="") as stream:
            missing = sorted(required.difference(next(csv.reader(stream), [])))
        if missing:
            raise ValueError(
                f"{path.name} is missing {len(missing)} model columns "
                f"(e.g. {', '.join(missing[:3])}). Obtain the matching cleaned snapshot."
            )

    report_path = data_dir / "split_report.json"
    if not report_path.is_file():
        raise ValueError("Missing data/split_report.json from the cleaned snapshot.")
    report = json.loads(report_path.read_text(encoding="utf-8"))
    for path in paths:
        if sha256(path) != report["splits"][path.stem]["sha256"]:
            raise ValueError(f"{path.name} does not match split_report.json.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["build", "status", "push", "verify-splits"])
    args = parser.parse_args()
    if args.action == "verify-splits":
        try:
            verify_splits(ROOT / "data")
        except (OSError, ValueError, KeyError) as error:
            parser.exit(1, f"{error}\n")
        print("train.csv, val.csv and test.csv match the model columns and split report.")
        return

    commands = {"build": ["repro"], "status": ["status"], "push": ["push"]}
    environment = os.environ.copy()
    environment.setdefault("DVC_SITE_CACHE_DIR", str(ROOT / ".dvc/site-cache"))
    environment["PATH"] = (
        str(Path(sys.executable).parent) + os.pathsep + environment.get("PATH", "")
    )
    subprocess.run(
        [sys.executable, "-m", "dvc", *commands[args.action]],
        cwd=ROOT,
        env=environment,
        check=True,
    )


if __name__ == "__main__":
    main()
