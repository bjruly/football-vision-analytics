"""CLI entrypoint for Phase 3 detection preflight checks."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
from typing import Sequence

from football_vision.detection.preflight import prepare_detection_run


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for detection preflight verification."""
    parser = argparse.ArgumentParser(
        prog="python -m football_vision.detection",
        description="Verify YOLO11n experiment config, manifest splits, and source rights.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        required=True,
        help="Path to the experiment YAML configuration file.",
    )
    parser.add_argument(
        "--sources",
        type=Path,
        default=None,
        help="Optional path to sources.csv to enforce rights_verified and pitch_types.",
    )
    parser.add_argument(
        "--project-root",
        type=Path,
        default=None,
        help="Optional project root directory for resolving relative config paths.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Output preflight result as JSON.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """Run detection preflight checks and return 0 when ready or 1 on error."""
    args = parse_args(argv)
    result = prepare_detection_run(
        experiment_config_path=args.config,
        sources_path=args.sources,
        project_root=args.project_root,
    )

    if args.json:
        print(json.dumps(asdict(result), indent=2, ensure_ascii=False))
    else:
        print(f"Experiment: {result.experiment_name or 'unknown'}")
        print(f"Model: {result.model_name or 'unknown'}")
        print(f"Ready: {result.is_ready}")
        if result.split_counts:
            print(f"Splits: {result.split_counts}")
        if result.pitch_type_counts:
            print(f"Pitch types: {result.pitch_type_counts}")
        for warning in result.warnings:
            print(f"WARNING: {warning}")
        for error in result.errors:
            print(f"ERROR: {error}")

    return 0 if result.is_ready else 1


if __name__ == "__main__":
    raise SystemExit(main())
