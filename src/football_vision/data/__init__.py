"""Data manifest, group splitting, and leakage validation utilities."""

from football_vision.data.manifest import (
    ALLOWED_MANIFEST_SPLITS,
    CLASS_NAMES,
    MANIFEST_FIELDNAMES,
    PITCH_TYPES,
    UNASSIGNED_SPLIT,
    VALID_SPLITS,
    DatasetRecord,
    SourceMetadata,
    ValidationReport,
    assign_splits_by_group,
    load_manifest_csv,
    load_source_ids_csv,
    load_sources_csv,
    save_manifest_csv,
    validate_manifest,
    validate_yolo_label_file,
)

__all__ = [
    "ALLOWED_MANIFEST_SPLITS",
    "CLASS_NAMES",
    "MANIFEST_FIELDNAMES",
    "PITCH_TYPES",
    "UNASSIGNED_SPLIT",
    "VALID_SPLITS",
    "DatasetRecord",
    "SourceMetadata",
    "ValidationReport",
    "assign_splits_by_group",
    "load_manifest_csv",
    "load_source_ids_csv",
    "load_sources_csv",
    "save_manifest_csv",
    "validate_manifest",
    "validate_yolo_label_file",
]
