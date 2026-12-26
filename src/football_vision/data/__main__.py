"""CLI entrypoint for validating dataset manifests."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
from typing import Sequence

from football_vision.data.manifest import (
    load_manifest_csv,
    load_source_ids_csv,
    validate_manifest,
)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for dataset manifest validation."""
    parser = argparse.ArgumentParser(
        prog="python -m football_vision.data",
        description="Validate dataset manifest integrity, group splits, and YOLO labels.",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        required=True,
        help="Path to the dataset manifest CSV file.",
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
        help="Optional path to sources.csv to verify registered source_id values.",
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
    """Run manifest validation and return 0 on success or 1 on validation error."""
    args = parse_args(argv)
    records = load_manifest_csv(args.manifest)
    known_sources = load_source_ids_csv(args.sources) if args.sources else None
    report = validate_manifest(
        records,
        data_root=args.data_root,
        check_files=not args.skip_files,
        known_sources=known_sources,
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
