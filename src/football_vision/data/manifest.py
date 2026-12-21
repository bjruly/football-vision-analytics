"""Dataset manifest loading, group-based splitting, and leakage validation."""

from __future__ import annotations

import csv
from collections import Counter, defaultdict
from dataclasses import dataclass, field, replace
from pathlib import Path
import random
import re
from typing import Mapping, Sequence

CLASS_NAMES: tuple[str, ...] = ("player", "goalkeeper", "referee", "ball")
PITCH_TYPES: tuple[str, ...] = ("5v5", "7v7", "11v11")
VALID_SPLITS: tuple[str, ...] = ("train", "val", "test")
UNASSIGNED_SPLIT: str = "unassigned"
ALLOWED_MANIFEST_SPLITS: tuple[str, ...] = VALID_SPLITS + (UNASSIGNED_SPLIT,)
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
_BOUNDARY_EPSILON: float = 1e-9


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


@dataclass(frozen=True)
class SourceMetadata:
    """License and pitch metadata for a registered data source."""

    source_id: str
    pitch_types: tuple[str, ...]
    rights_verified: bool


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


def _normalize_group_id(value: str) -> str:
    """Normalize match_id or source_video_id for grouping and leakage checks."""
    return value.strip().casefold()


def load_manifest_csv(path: Path) -> list[DatasetRecord]:
    """Load dataset manifest records from a UTF-8 (or UTF-8 BOM) CSV file."""
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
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


def load_sources_csv(path: Path) -> dict[str, SourceMetadata]:
    """Load source metadata (pitch_types and rights_verified) from sources.csv."""
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"source_id", "pitch_types", "rights_verified"}
        if reader.fieldnames is None or not required.issubset(reader.fieldnames):
            raise ValueError(
                f"Sources CSV must contain columns {sorted(required)}: {path}"
            )

        sources: dict[str, SourceMetadata] = {}
        for row in reader:
            source_id = (row["source_id"] or "").strip()
            if not source_id:
                continue
            raw_pitches = (row["pitch_types"] or "").strip()
            pitch_types = tuple(
                part.strip()
                for part in re.split(r"[,;|]", raw_pitches)
                if part.strip()
            )
            rights_verified = (row["rights_verified"] or "").strip().casefold() == "true"
            sources[source_id] = SourceMetadata(
                source_id=source_id,
                pitch_types=pitch_types,
                rights_verified=rights_verified,
            )
        return sources


def load_source_ids_csv(path: Path) -> set[str]:
    """Load registered source_id values from a sources metadata CSV file."""
    return set(load_sources_csv(path).keys())


def _merge_linked_groups(records: Sequence[DatasetRecord]) -> list[list[int]]:
    """Group record indices via union-find on normalized match_id and source_video_id."""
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
        norm_match = _normalize_group_id(record.match_id)
        norm_video = _normalize_group_id(record.source_video_id)
        if norm_match:
            if norm_match in by_match:
                union(idx, by_match[norm_match])
            else:
                by_match[norm_match] = idx
        if norm_video:
            if norm_video in by_video:
                union(idx, by_video[norm_video])
            else:
                by_video[norm_video] = idx

    grouped: dict[int, list[int]] = defaultdict(list)
    for idx in range(len(records)):
        grouped[find(idx)].append(idx)
    return list(grouped.values())


def assign_splits_by_group(
    records: Sequence[DatasetRecord],
    train_ratio: float = 0.70,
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

    for index, record in enumerate(records, start=1):
        if not _normalize_group_id(record.match_id) and not _normalize_group_id(
            record.source_video_id
        ):
            raise ValueError(
                f"Row {index} ({record.sample_id or 'unknown'}): "
                "cannot assign split without match_id or source_video_id."
            )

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

        x_min = x_center - width / 2.0
        x_max = x_center + width / 2.0
        y_min = y_center - height / 2.0
        y_max = y_center + height / 2.0
        if (
            x_min < -_BOUNDARY_EPSILON
            or x_max > 1.0 + _BOUNDARY_EPSILON
            or y_min < -_BOUNDARY_EPSILON
            or y_max > 1.0 + _BOUNDARY_EPSILON
        ):
            errors.append(
                f"{label_path}:{line_no}: box edges ({x_min:.4f}, {y_min:.4f}, "
                f"{x_max:.4f}, {y_max:.4f}) exceed [0, 1]"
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
    sources: Mapping[str, SourceMetadata] | None = None,
    allow_unassigned: bool = True,
) -> ValidationReport:
    """Validate manifest integrity, group isolation across splits, sources, and YOLO labels."""
    errors: list[str] = []
    warnings: list[str] = []
    split_counts: Counter[str] = Counter()
    pitch_type_counts: Counter[str] = Counter()
    class_counts: Counter[str] = Counter()
    class_counts_by_pitch: dict[str, Counter[str]] = defaultdict(Counter)
    splits_by_pitch: dict[str, set[str]] = defaultdict(set)

    seen_sample_ids: set[str] = set()
    seen_image_paths: set[str] = set()
    seen_label_paths: set[str] = set()
    match_splits: dict[str, set[str]] = defaultdict(set)
    video_splits: dict[str, set[str]] = defaultdict(set)
    match_sources: dict[str, set[str]] = defaultdict(set)
    video_sources: dict[str, set[str]] = defaultdict(set)

    allowed_splits = ALLOWED_MANIFEST_SPLITS if allow_unassigned else VALID_SPLITS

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

        norm_match = _normalize_group_id(record.match_id)
        norm_video = _normalize_group_id(record.source_video_id)
        if not norm_match and not norm_video:
            errors.append(f"{prefix}: both match_id and source_video_id are empty")

        if record.pitch_type not in PITCH_TYPES:
            errors.append(
                f"{prefix}: invalid pitch_type '{record.pitch_type}' (expected one of {PITCH_TYPES})"
            )
        else:
            pitch_type_counts[record.pitch_type] += 1

        if record.split not in allowed_splits:
            errors.append(
                f"{prefix}: invalid split '{record.split}' (expected one of {allowed_splits})"
            )
        else:
            split_counts[record.split] += 1
            if record.pitch_type in PITCH_TYPES and record.split in VALID_SPLITS:
                splits_by_pitch[record.pitch_type].add(record.split)

        if sources is not None:
            source_meta = sources.get(record.source_id)
            if source_meta is None:
                errors.append(f"{prefix}: unregistered source_id '{record.source_id}'")
            else:
                if not source_meta.rights_verified:
                    errors.append(
                        f"{prefix}: source_id '{record.source_id}' has rights_verified=false"
                    )
                if (
                    record.pitch_type in PITCH_TYPES
                    and record.pitch_type not in source_meta.pitch_types
                ):
                    errors.append(
                        f"{prefix}: pitch_type '{record.pitch_type}' is not allowed for "
                        f"source_id '{record.source_id}' ({source_meta.pitch_types})"
                    )

        if record.split in ALLOWED_MANIFEST_SPLITS:
            if norm_match:
                match_splits[norm_match].add(record.split)
            if norm_video:
                video_splits[norm_video].add(record.split)

        if record.source_id:
            if norm_match:
                match_sources[norm_match].add(record.source_id)
            if norm_video:
                video_sources[norm_video].add(record.source_id)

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

    for norm_match, splits in sorted(match_splits.items()):
        if len(splits) > 1:
            errors.append(
                f"Data leakage: match_id '{norm_match}' appears in multiple splits: {sorted(splits)}"
            )

    for norm_video, splits in sorted(video_splits.items()):
        if len(splits) > 1:
            errors.append(
                f"Data leakage: source_video_id '{norm_video}' appears in multiple splits: {sorted(splits)}"
            )

    # Catch transitive leakage across linked match_id and source_video_id chains.
    for group in _merge_linked_groups(records):
        group_splits = {
            records[idx].split
            for idx in group
            if records[idx].split in ALLOWED_MANIFEST_SPLITS
        }
        if len(group_splits) > 1:
            sample_ids = sorted(records[idx].sample_id or f"row_{idx + 1}" for idx in group)
            errors.append(
                "Data leakage: linked match/video group "
                f"({', '.join(sample_ids[:5])}) spans multiple splits: {sorted(group_splits)}"
            )

    for norm_match, source_ids in sorted(match_sources.items()):
        if len(source_ids) > 1:
            warnings.append(
                f"Cross-source match: match_id '{norm_match}' appears across multiple "
                f"source_id values: {sorted(source_ids)}"
            )

    for norm_video, source_ids in sorted(video_sources.items()):
        if len(source_ids) > 1:
            warnings.append(
                f"Cross-source video: source_video_id '{norm_video}' appears across multiple "
                f"source_id values: {sorted(source_ids)}"
            )

    if any(split_counts.get(s, 0) > 0 for s in VALID_SPLITS):
        for pitch_type in sorted(pitch_type_counts):
            present = splits_by_pitch.get(pitch_type, set())
            missing_splits = [s for s in VALID_SPLITS if s not in present]
            if missing_splits:
                warnings.append(
                    f"Distribution warning: pitch_type '{pitch_type}' is absent from "
                    f"split(s): {missing_splits}"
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
