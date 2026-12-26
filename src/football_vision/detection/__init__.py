"""Detection preflight checks for Phase 3 without network or training dependencies."""

from football_vision.detection.preflight import (
    ALLOWED_MODEL_NAME,
    EXPECTED_CLASS_NAMES,
    DetectionPreflightResult,
    load_simple_yaml,
    prepare_detection_run,
)

__all__ = [
    "ALLOWED_MODEL_NAME",
    "EXPECTED_CLASS_NAMES",
    "DetectionPreflightResult",
    "load_simple_yaml",
    "prepare_detection_run",
]
