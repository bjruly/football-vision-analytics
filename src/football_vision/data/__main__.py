"""CLI entrypoint for validating dataset manifests and assigning group splits."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
from typing import Sequence

from football_vision.data.manifest import (
    assign_splits_by_group,
    load_manifest_csv,
    load_sources_csv,
    save_manifest_csv,
    validate_manifest,
)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for dataset manifest validation and splitting."""
    parser = argparse.ArgumentParser(
        prog="python -m football_vision.data",
        description="Validate dataset manifest integrity, group splits, and YOLO labels.",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        required=True,
        help="Path to the input dataset manifest CSV file.",
    )
    parser.add_argument(
        "--assign-splits",
        action="store_true",
        help="Assign train/val/test splits by linked match/video groups and write to --output.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output CSV path when --assign-splits is used (must differ from --manifest).",
    )
    parser.add_argument(
        "--train-ratio",
        type=float,
        default=0.70,
        help="Target train ratio when --assign-splits is enabled (default: 0.70).",
    )
    parser.add_argument(
        "--val-ratio",
        type=float,
        default=0.15,
        help="Target validation ratio when --assign-splits is enabled (default: 0.15).",
    )
    parser.add_argument(
        "--test-ratio",
        type=float,
        default=0.15,
        help="Target test ratio when --assign-splits is enabled (default: 0.15).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for group-based splitting (default: 42).",
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=None,
        help="Optional root directory for resolving relative image/label paths.",
    )
    parser.add_argument(
        "--sources",
        type=Path,
        default=None,
        help="Optional path to sources.csv to verify rights_verified and pitch_types.",
    )
    parser.add_argument(
        "--skip-files",
        action="store_true",
        help="Validate metadata and split isolation without checking image/label files on disk.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Output validation report as JSON.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """Run manifest validation (and optional split assignment) and return exit code."""
    args = parse_args(argv)
    records = load_manifest_csv(args.manifest)
    sources = load_sources_csv(args.sources) if args.sources else None

    if args.assign_splits:
        if args.output is None:
            print("ERROR: --output is required when --assign-splits is enabled.")
            return 1
        if args.output.resolve() == args.manifest.resolve():
            print("ERROR: --output must not overwrite the input --manifest file.")
            return 1
        assigned = assign_splits_by_group(
            records,
            train_ratio=args.train_ratio,
            val_ratio=args.val_ratio,
            test_ratio=args.test_ratio,
            seed=args.seed,
        )
        save_manifest_csv(assigned, args.output)
        records_to_validate = load_manifest_csv(args.output)
        allow_unassigned = False
    else:
        records_to_validate = records
        allow_unassigned = True

    report = validate_manifest(
        records_to_validate,
        data_root=args.data_root,
        check_files=not args.skip_files,
        sources=sources,
        allow_unassigned=allow_unassigned,
    )

    if args.json:
        payload = asdict(report)
        payload["is_valid"] = report.is_valid
        print(json.dumps(payload, indent=2, ensure_ascii=False))
    else:
        print(f"Records: {report.total_records}")
        print(f"Splits: {report.split_counts}")
        print(f"Pitch types: {report.pitch_type_counts}")
        if report.class_counts:
            print(f"Classes: {report.class_counts}")
        for warning in report.warnings:
            print(f"WARNING: {warning}")
        for error in report.errors:
            print(f"ERROR: {error}")

    return 0 if report.is_valid else 1


if __name__ == "__main__":
    raise SystemExit(main())
