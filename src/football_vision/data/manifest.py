"""Dataset manifest loading, group-based splitting, and leakage validation."""

from __future__ import annotations

import csv
from collections import Counter, defaultdict
from dataclasses import dataclass, field, replace
from pathlib import Path
import random
from typing import Sequence

CLASS_NAMES: tuple[str, ...] = ("player", "goalkeeper", "referee", "ball")
PITCH_TYPES: tuple[str, ...] = ("5v5", "7v7", "11v11")
VALID_SPLITS: tuple[str, ...] = ("train", "val", "test")
MANIFEST_FIELDNAMES: tuple[str, ...] = (
    "sample_id",
    "image_path",
    "label_path",
    "source_id",
    "match_id",
    "source_video_id",
    "pitch_type",
    "split",
    "label_version",
)


@dataclass(frozen=True)
class DatasetRecord:
    """Single labeled frame entry in a dataset manifest."""

    sample_id: str
    image_path: str
    label_path: str
    source_id: str
    match_id: str
    source_video_id: str
    pitch_type: str
    split: str
    label_version: str

    def group_key(self) -> str:
        """Return the primary grouping key used to prevent data leakage."""
        if self.match_id:
            return f"match:{self.match_id}"
        if self.source_video_id:
            return f"video:{self.source_video_id}"
        return f"sample:{self.sample_id}"


@dataclass
class ValidationReport:
    """Summary and diagnostic findings for a dataset manifest."""

    total_records: int
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    split_counts: dict[str, int] = field(default_factory=dict)
    pitch_type_counts: dict[str, int] = field(default_factory=dict)
    class_counts: dict[str, int] = field(default_factory=dict)
    class_counts_by_pitch: dict[str, dict[str, int]] = field(default_factory=dict)

    @property
    def is_valid(self) -> bool:
        """Return True when no validation errors were found."""
        return len(self.errors) == 0


def load_manifest_csv(path: Path) -> list[DatasetRecord]:
    """Load dataset manifest records from a UTF-8 CSV file."""
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"Manifest CSV is empty: {path}")
        missing = [name for name in MANIFEST_FIELDNAMES if name not in reader.fieldnames]
        if missing:
            raise ValueError(f"Manifest CSV missing required columns: {', '.join(missing)}")

        records: list[DatasetRecord] = []
        for row in reader:
            records.append(
                DatasetRecord(
                    sample_id=(row["sample_id"] or "").strip(),
                    image_path=(row["image_path"] or "").strip(),
                    label_path=(row["label_path"] or "").strip(),
                    source_id=(row["source_id"] or "").strip(),
                    match_id=(row["match_id"] or "").strip(),
                    source_video_id=(row["source_video_id"] or "").strip(),
                    pitch_type=(row["pitch_type"] or "").strip(),
                    split=(row["split"] or "").strip(),
                    label_version=(row["label_version"] or "").strip(),
                )
            )
    return records


def save_manifest_csv(records: Sequence[DatasetRecord], path: Path) -> None:
    """Write dataset manifest records to a UTF-8 CSV file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(MANIFEST_FIELDNAMES))
        writer.writeheader()
        for record in records:
            writer.writerow(
                {
                    "sample_id": record.sample_id,
                    "image_path": record.image_path,
                    "label_path": record.label_path,
                    "source_id": record.source_id,
                    "match_id": record.match_id,
                    "source_video_id": record.source_video_id,
                    "pitch_type": record.pitch_type,
                    "split": record.split,
                    "label_version": record.label_version,
                }
            )


def load_source_ids_csv(path: Path) -> set[str]:
    """Load registered source_id values from a sources metadata CSV file."""
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None or "source_id" not in reader.fieldnames:
            raise ValueError(f"Sources CSV must contain a 'source_id' column: {path}")
        return {
            (row["source_id"] or "").strip()
            for row in reader
            if (row["source_id"] or "").strip()
        }


def _merge_linked_groups(records: Sequence[DatasetRecord]) -> list[list[int]]:
    """Group record indices so shared match_id or source_video_id stay together."""
    parent = list(range(len(records)))

    def find(idx: int) -> int:
        while parent[idx] != idx:
            parent[idx] = parent[parent[idx]]
            idx = parent[idx]
        return idx

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    by_match: dict[str, int] = {}
    by_video: dict[str, int] = {}
    for idx, record in enumerate(records):
        if record.match_id:
            if record.match_id in by_match:
                union(idx, by_match[record.match_id])
            else:
                by_match[record.match_id] = idx
        if record.source_video_id:
            if record.source_video_id in by_video:
                union(idx, by_video[record.source_video_id])
            else:
                by_video[record.source_video_id] = idx

    grouped: dict[int, list[int]] = defaultdict(list)
    for idx in range(len(records)):
        grouped[find(idx)].append(idx)
    return list(grouped.values())


def assign_splits_by_group(
    records: Sequence[DatasetRecord],
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> list[DatasetRecord]:
    """Assign train/val/test splits while keeping each match and source video intact."""
    ratios = (train_ratio, val_ratio, test_ratio)
    if any(r < 0.0 for r in ratios):
        raise ValueError("Split ratios must be non-negative.")
    if abs(sum(ratios) - 1.0) > 1e-6:
        raise ValueError(f"Split ratios must sum to 1.0, got {sum(ratios):.6f}.")
    if not records:
        return []

    groups = _merge_linked_groups(records)
    rng = random.Random(seed)

    # Stratify loosely by the dominant pitch_type in each group for balanced evaluation.
    buckets: dict[str, list[list[int]]] = defaultdict(list)
    for group in groups:
        pitch_counts = Counter(records[i].pitch_type for i in group)
        dominant_pitch = pitch_counts.most_common(1)[0][0]
        buckets[dominant_pitch].append(group)

    assigned_splits: dict[int, str] = {}
    for bucket_groups in buckets.values():
        rng.shuffle(bucket_groups)
        total_items = sum(len(g) for g in bucket_groups)
        targets = {
            "train": train_ratio * total_items,
            "val": val_ratio * total_items,
            "test": test_ratio * total_items,
        }
        current = {"train": 0, "val": 0, "test": 0}

        for group in bucket_groups:
            # Pick the split with the largest remaining deficit relative to target size.
            best_split = max(
                VALID_SPLITS,
                key=lambda name: (targets[name] - current[name], targets[name]),
            )
            current[best_split] += len(group)
            for idx in group:
                assigned_splits[idx] = best_split

    return [
        replace(record, split=assigned_splits[idx])
        for idx, record in enumerate(records)
    ]


def validate_yolo_label_file(label_path: Path) -> tuple[list[int], list[str]]:
    """Validate a YOLO detection .txt label file and return parsed class IDs and errors."""
    if not label_path.is_file():
        return [], [f"Missing label file: {label_path}"]

    class_ids: list[int] = []
    errors: list[str] = []
    lines = label_path.read_text(encoding="utf-8").splitlines()
    for line_no, raw_line in enumerate(lines, start=1):
        stripped = raw_line.strip()
        if not stripped:
            continue
        parts = stripped.split()
        if len(parts) != 5:
            errors.append(
                f"{label_path}:{line_no}: expected 5 fields (class x y w h), got {len(parts)}"
            )
            continue
        try:
            class_id = int(parts[0])
        except ValueError:
            errors.append(f"{label_path}:{line_no}: invalid integer class_id '{parts[0]}'")
            continue
        if class_id < 0 or class_id >= len(CLASS_NAMES):
            errors.append(
                f"{label_path}:{line_no}: class_id {class_id} out of range [0, {len(CLASS_NAMES) - 1}]"
            )
            continue

        try:
            x_center, y_center, width, height = (float(value) for value in parts[1:])
        except ValueError:
            errors.append(f"{label_path}:{line_no}: non-numeric bounding box coordinate")
            continue

        if not (0.0 <= x_center <= 1.0 and 0.0 <= y_center <= 1.0):
            errors.append(
                f"{label_path}:{line_no}: center ({x_center}, {y_center}) outside [0, 1]"
            )
            continue
        if not (0.0 < width <= 1.0 and 0.0 < height <= 1.0):
            errors.append(
                f"{label_path}:{line_no}: size ({width}, {height}) must be in (0, 1]"
            )
            continue

        class_ids.append(class_id)

    return class_ids, errors


def _resolve_path(raw_path: str, data_root: Path | None) -> Path:
    path = Path(raw_path)
    if path.is_absolute() or data_root is None:
        return path
    return data_root / path


def validate_manifest(
    records: Sequence[DatasetRecord],
    data_root: Path | None = None,
    check_files: bool = True,
    known_sources: set[str] | None = None,
) -> ValidationReport:
    """Validate manifest integrity, group isolation across splits, and YOLO labels."""
    errors: list[str] = []
    warnings: list[str] = []
    split_counts: Counter[str] = Counter()
    pitch_type_counts: Counter[str] = Counter()
    class_counts: Counter[str] = Counter()
    class_counts_by_pitch: dict[str, Counter[str]] = defaultdict(Counter)

    seen_sample_ids: set[str] = set()
    seen_image_paths: set[str] = set()
    seen_label_paths: set[str] = set()
    match_splits: dict[str, set[str]] = defaultdict(set)
    video_splits: dict[str, set[str]] = defaultdict(set)

    for index, record in enumerate(records, start=1):
        prefix = f"Row {index} ({record.sample_id or 'unknown'})"

        if not record.sample_id:
            errors.append(f"{prefix}: missing sample_id")
        elif record.sample_id in seen_sample_ids:
            errors.append(f"{prefix}: duplicate sample_id '{record.sample_id}'")
        seen_sample_ids.add(record.sample_id)

        if not record.image_path:
            errors.append(f"{prefix}: missing image_path")
        elif record.image_path in seen_image_paths:
            errors.append(f"{prefix}: duplicate image_path '{record.image_path}'")
        seen_image_paths.add(record.image_path)

        if not record.label_path:
            errors.append(f"{prefix}: missing label_path")
        elif record.label_path in seen_label_paths:
            errors.append(f"{prefix}: duplicate label_path '{record.label_path}'")
        seen_label_paths.add(record.label_path)

        if not record.match_id and not record.source_video_id:
            errors.append(f"{prefix}: both match_id and source_video_id are empty")

        if record.pitch_type not in PITCH_TYPES:
            errors.append(
                f"{prefix}: invalid pitch_type '{record.pitch_type}' (expected one of {PITCH_TYPES})"
            )
        else:
            pitch_type_counts[record.pitch_type] += 1

        if record.split not in VALID_SPLITS:
            errors.append(
                f"{prefix}: invalid split '{record.split}' (expected one of {VALID_SPLITS})"
            )
        else:
            split_counts[record.split] += 1

        if known_sources is not None and record.source_id not in known_sources:
            warnings.append(f"{prefix}: unregistered source_id '{record.source_id}'")

        if record.match_id and record.split in VALID_SPLITS:
            match_splits[record.match_id].add(record.split)
        if record.source_video_id and record.split in VALID_SPLITS:
            video_splits[record.source_video_id].add(record.split)

        if check_files and record.image_path and record.label_path:
            image_file = _resolve_path(record.image_path, data_root)
            label_file = _resolve_path(record.label_path, data_root)
            if not image_file.is_file():
                errors.append(f"{prefix}: missing image file: {image_file}")
            class_ids, label_errors = validate_yolo_label_file(label_file)
            errors.extend(label_errors)
            for class_id in class_ids:
                class_name = CLASS_NAMES[class_id]
                class_counts[class_name] += 1
                if record.pitch_type in PITCH_TYPES:
                    class_counts_by_pitch[record.pitch_type][class_name] += 1

    for match_id, splits in sorted(match_splits.items()):
        if len(splits) > 1:
            errors.append(
                f"Data leakage: match_id '{match_id}' appears in multiple splits: {sorted(splits)}"
            )

    for video_id, splits in sorted(video_splits.items()):
        if len(splits) > 1:
            errors.append(
                f"Data leakage: source_video_id '{video_id}' appears in multiple splits: {sorted(splits)}"
            )

    if check_files and records and class_counts.get("ball", 0) == 0:
        warnings.append("No 'ball' annotations found across checked label files.")

    return ValidationReport(
        total_records=len(records),
        errors=errors,
        warnings=warnings,
        split_counts=dict(split_counts),
        pitch_type_counts=dict(pitch_type_counts),
        class_counts=dict(class_counts),
        class_counts_by_pitch={
            pitch: dict(counts) for pitch, counts in class_counts_by_pitch.items()
        },
    )
