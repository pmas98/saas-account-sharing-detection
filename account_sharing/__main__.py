"""Run with python -m account_sharing train|predict."""

import argparse
import json
from pathlib import Path

import pandas as pd

from .model import AccountSharingDetector


def main() -> None:
    parser = argparse.ArgumentParser(description="Batch SaaS account-sharing detection (RBA CSV schema)")
    commands = parser.add_subparsers(dest="command", required=True)
    for command in ["train", "predict"]:
        sub = commands.add_parser(command)
        sub.add_argument("--input", required=True, type=Path, help="RBA CSV or ZIP containing a single CSV")
        sub.add_argument("--model", required=True, type=Path, help="Trusted joblib model artifact")
        sub.add_argument("--output-dir", required=True, type=Path)
        sub.add_argument("--rows", type=int, help="Read only the first N input events")
        if command == "train":
            sub.add_argument("--random-state", type=int, default=42)
    args = parser.parse_args()
    if args.rows is not None and args.rows < 1:
        parser.error("--rows must be positive")
    try:
        events = pd.read_csv(args.input, nrows=args.rows, dtype={"User ID": "string"})
        if args.command == "train":
            model = AccountSharingDetector(random_state=args.random_state).fit(events)
        else:
            model = AccountSharingDetector.load(args.model)
        result = model.predict(events)
        args.output_dir.mkdir(parents=True, exist_ok=True)
        if args.command == "train":
            args.model.parent.mkdir(parents=True, exist_ok=True)
            model.save(args.model)
        result.accounts.to_csv(args.output_dir / "accounts.csv")
        result.contexts.to_csv(args.output_dir / "contexts.csv")
        report = {
            "command": args.command, "input_events": len(events),
            "scored_accounts": len(result.accounts), "scored_contexts": len(result.contexts),
            "training_metrics": model.metrics_,
            "sharing_thresholds": {"medium": model.medium_threshold_, "high": model.high_threshold_},
        }
        (args.output_dir / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    except (OSError, ValueError, EOFError) as error:
        parser.exit(2, f"error: {error}\n")
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
