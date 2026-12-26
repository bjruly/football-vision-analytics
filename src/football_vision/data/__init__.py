"""Data manifest, group splitting, and leakage validation utilities."""

from football_vision.data.manifest import (
    CLASS_NAMES,
    MANIFEST_FIELDNAMES,
    PITCH_TYPES,
    VALID_SPLITS,
    DatasetRecord,
    ValidationReport,
    assign_splits_by_group,
    load_manifest_csv,
    load_source_ids_csv,
    save_manifest_csv,
    validate_manifest,
    validate_yolo_label_file,
)

__all__ = [
    "CLASS_NAMES",
    "MANIFEST_FIELDNAMES",
    "PITCH_TYPES",
    "VALID_SPLITS",
    "DatasetRecord",
    "ValidationReport",
    "assign_splits_by_group",
    "load_manifest_csv",
    "load_source_ids_csv",
    "save_manifest_csv",
    "validate_manifest",
    "validate_yolo_label_file",
]
