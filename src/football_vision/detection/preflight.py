"""Preflight validation gate before running YOLO11n detection experiments."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from football_vision.data.manifest import (
    CLASS_NAMES,
    load_manifest_csv,
    load_sources_csv,
    validate_manifest,
)

ALLOWED_MODEL_NAME: str = "YOLO11n"
EXPECTED_CLASS_NAMES: tuple[str, ...] = CLASS_NAMES


@dataclass
class DetectionPreflightResult:
    """Outcome of preflight checks before launching a detection run."""

    is_ready: bool
    experiment_name: str = ""
    model_name: str = ""
    manifest_path: str = ""
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    split_counts: dict[str, int] = field(default_factory=dict)
    pitch_type_counts: dict[str, int] = field(default_factory=dict)


def _strip_yaml_comment(line: str) -> str:
    """Remove trailing YAML comments outside single/double quotes."""
    in_single = False
    in_double = False
    for idx, ch in enumerate(line):
        if ch == "'" and not in_double:
            in_single = not in_single
        elif ch == '"' and not in_single:
            in_double = not in_double
        elif ch == "#" and not in_single and not in_double:
            if idx == 0 or line[idx - 1].isspace():
                return line[:idx]
    return line


def _parse_scalar(raw: str) -> Any:
    """Parse a basic YAML scalar value using the Python standard library."""
    text = raw.strip()
    if not text:
        return ""
    if (text.startswith('"') and text.endswith('"')) or (
        text.startswith("'") and text.endswith("'")
    ):
        return text[1:-1]
    lowered = text.casefold()
    if lowered in {"null", "none", "~"}:
        return None
    if lowered == "true":
        return True
    if lowered == "false":
        return False
    try:
        return int(text)
    except ValueError:
        pass
    try:
        return float(text)
    except ValueError:
        return text


def load_simple_yaml(path: Path) -> dict[str, Any]:
    """Parse a simple indentation-based YAML mapping without external packages."""
    raw_lines = path.read_text(encoding="utf-8-sig").splitlines()
    tokens: list[tuple[int, str]] = []
    for raw_line in raw_lines:
        cleaned = _strip_yaml_comment(raw_line).rstrip()
        if not cleaned.strip():
            continue
        indent = len(cleaned) - len(cleaned.lstrip(" "))
        tokens.append((indent, cleaned.strip()))

    if not tokens:
        return {}

    root: dict[str, Any] = {}
    # Stack entries: (indent, container, parent_container, parent_key)
    stack: list[tuple[int, dict[str, Any] | list[Any], dict[str, Any] | None, str | None]] = [
        (-1, root, None, None)
    ]

    for idx, (indent, text) in enumerate(tokens):
        while len(stack) > 1 and indent <= stack[-1][0]:
            stack.pop()

        current = stack[-1][1]

        if text.startswith("- "):
            item_value = _parse_scalar(text[2:])
            if isinstance(current, dict) and len(current) == 0 and stack[-1][2] is not None:
                # Convert placeholder empty dict to list when first list item appears.
                parent_dict = stack[-1][2]
                parent_key = stack[-1][3]
                new_list: list[Any] = [item_value]
                if parent_dict is not None and parent_key is not None:
                    parent_dict[parent_key] = new_list
                stack[-1] = (stack[-1][0], new_list, parent_dict, parent_key)
            elif isinstance(current, list):
                current.append(item_value)
            else:
                raise ValueError(f"Unexpected YAML list item '{text}' in {path}")
            continue

        if ":" not in text:
            raise ValueError(f"Invalid YAML line '{text}' in {path}")

        raw_key, raw_val = text.split(":", 1)
        key = _parse_scalar(raw_key)
        val_text = raw_val.strip()

        if not isinstance(current, dict):
            raise ValueError(f"Expected YAML mapping for key '{key}' in {path}")

        if val_text == "":
            # Peek next token to see whether this key introduces a nested block.
            if idx + 1 < len(tokens) and tokens[idx + 1][0] > indent:
                placeholder: dict[str, Any] = {}
                current[key] = placeholder
                stack.append((indent, placeholder, current, key))
            else:
                current[key] = None
        else:
            current[key] = _parse_scalar(val_text)

    return root


def _resolve_project_path(raw_path: str, project_root: Path | None) -> Path:
    path = Path(raw_path)
    if path.is_absolute() or project_root is None:
        return path
    return project_root / path


def _validate_model_config(
    model_config_path: Path,
    errors: list[str],
) -> None:
    """Validate that model config defines YOLO11n with the expected 4 classes."""
    if not model_config_path.is_file():
        errors.append(f"Missing model config file: {model_config_path}")
        return

    try:
        model_cfg = load_simple_yaml(model_config_path)
    except ValueError as exc:
        errors.append(f"Invalid model config YAML ({model_config_path}): {exc}")
        return

    cfg_model_name = str(model_cfg.get("model_name") or "").strip()
    if cfg_model_name.casefold() != ALLOWED_MODEL_NAME.casefold():
        errors.append(
            f"Unsupported model_name '{cfg_model_name}' in {model_config_path}: "
            f"only {ALLOWED_MODEL_NAME} is allowed in Phase 3 baseline."
        )

    nc = model_cfg.get("nc")
    if nc != len(EXPECTED_CLASS_NAMES):
        errors.append(
            f"Model config {model_config_path} must set nc={len(EXPECTED_CLASS_NAMES)}, got {nc!r}."
        )

    names = model_cfg.get("names")
    if not isinstance(names, dict):
        errors.append(f"Model config {model_config_path} must define a 'names' mapping.")
        return

    for class_id, expected_name in enumerate(EXPECTED_CLASS_NAMES):
        actual_name = names.get(str(class_id), names.get(class_id))
        if actual_name != expected_name:
            errors.append(
                f"Model config {model_config_path} class {class_id} must be "
                f"'{expected_name}', got {actual_name!r}."
            )


def prepare_detection_run(
    experiment_config_path: Path,
    sources_path: Path | None = None,
    project_root: Path | None = None,
) -> DetectionPreflightResult:
    """Validate experiment config, YOLO11n model config, manifest, and source rights."""
    errors: list[str] = []
    warnings: list[str] = []

    if not experiment_config_path.is_file():
        return DetectionPreflightResult(
            is_ready=False,
            errors=[f"Missing experiment config file: {experiment_config_path}"],
        )

    try:
        exp_cfg = load_simple_yaml(experiment_config_path)
    except ValueError as exc:
        return DetectionPreflightResult(
            is_ready=False,
            errors=[f"Invalid experiment config YAML ({experiment_config_path}): {exc}"],
        )

    experiment_name = str(exp_cfg.get("experiment_name") or "").strip()
    model_name = str(exp_cfg.get("model_name") or "").strip()
    raw_model_config = str(exp_cfg.get("model_config") or "").strip()
    raw_manifest_path = str(exp_cfg.get("manifest_path") or "").strip()

    if not experiment_name:
        errors.append("Experiment config missing required field: experiment_name")
    if model_name.casefold() != ALLOWED_MODEL_NAME.casefold():
        errors.append(
            f"Unsupported model_name '{model_name}': only {ALLOWED_MODEL_NAME} is allowed "
            "before VRAM and speed benchmarking."
        )

    for required_key in ("seed", "imgsz", "batch"):
        value = exp_cfg.get(required_key)
        if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
            if required_key == "seed" and isinstance(value, int) and not isinstance(value, bool) and value >= 0:
                continue
            errors.append(
                f"Experiment config field '{required_key}' must be a valid integer, got {value!r}."
            )

    if not raw_model_config:
        errors.append("Experiment config missing required field: model_config")
    else:
        _validate_model_config(_resolve_project_path(raw_model_config, project_root), errors)

    if not raw_manifest_path:
        errors.append("Experiment config missing required field: manifest_path")
        return DetectionPreflightResult(
            is_ready=False,
            experiment_name=experiment_name,
            model_name=model_name,
            manifest_path=raw_manifest_path,
            errors=errors,
            warnings=warnings,
        )

    manifest_file = _resolve_project_path(raw_manifest_path, project_root)
    if not manifest_file.is_file():
        errors.append(f"Missing manifest file: {manifest_file}")
        return DetectionPreflightResult(
            is_ready=False,
            experiment_name=experiment_name,
            model_name=model_name,
            manifest_path=str(manifest_file),
            errors=errors,
            warnings=warnings,
        )

    sources = None
    if sources_path is not None:
        if not sources_path.is_file():
            errors.append(f"Missing sources file: {sources_path}")
        else:
            try:
                sources = load_sources_csv(sources_path)
            except ValueError as exc:
                errors.append(str(exc))

    split_counts: dict[str, int] = {}
    pitch_type_counts: dict[str, int] = {}
    try:
        records = load_manifest_csv(manifest_file)
    except ValueError as exc:
        errors.append(str(exc))
    else:
        if not records:
            errors.append(f"Manifest contains no records: {manifest_file}")
        report = validate_manifest(
            records,
            check_files=False,
            sources=sources,
            allow_unassigned=False,
        )
        errors.extend(report.errors)
        warnings.extend(report.warnings)
        split_counts = report.split_counts
        pitch_type_counts = report.pitch_type_counts

    return DetectionPreflightResult(
        is_ready=len(errors) == 0,
        experiment_name=experiment_name,
        model_name=model_name,
        manifest_path=str(manifest_file),
        errors=errors,
        warnings=warnings,
        split_counts=split_counts,
        pitch_type_counts=pitch_type_counts,
    )
