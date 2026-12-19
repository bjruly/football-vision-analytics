"""CPU unit tests for dataset manifest loading, splitting, and leakage checks."""

from __future__ import annotations

import contextlib
import io
from pathlib import Path
import tempfile
import unittest

from football_vision.data import (
    DatasetRecord,
    assign_splits_by_group,
    load_manifest_csv,
    load_source_ids_csv,
    save_manifest_csv,
    validate_manifest,
    validate_yolo_label_file,
)
from football_vision.data.__main__ import main as cli_main


def _make_record(
    sample_id: str,
    match_id: str,
    source_video_id: str,
    pitch_type: str = "11v11",
    split: str = "train",
    source_id: str = "self_5v5_amateur",
) -> DatasetRecord:
    return DatasetRecord(
        sample_id=sample_id,
        image_path=f"images/{sample_id}.jpg",
        label_path=f"labels/{sample_id}.txt",
        source_id=source_id,
        match_id=match_id,
        source_video_id=source_video_id,
        pitch_type=pitch_type,
        split=split,
        label_version="v1",
    )


class ManifestTests(unittest.TestCase):
    """Tests for manifest persistence, group splitting, and validation."""

    def test_load_and_save_manifest_roundtrip(self) -> None:
        records = [
            _make_record("s1", "m1", "v1", pitch_type="5v5", split="train"),
            _make_record("s2", "m2", "v2", pitch_type="7v7", split="val"),
        ]
        with tempfile.TemporaryDirectory() as tmp_dir:
            manifest_path = Path(tmp_dir) / "manifest.csv"
            save_manifest_csv(records, manifest_path)
            loaded = load_manifest_csv(manifest_path)
        self.assertEqual(loaded, records)

    def test_assign_splits_keeps_match_and_video_groups_intact(self) -> None:
        records: list[DatasetRecord] = []
        for match_idx in range(6):
            for frame_idx in range(3):
                records.append(
                    _make_record(
                        sample_id=f"m{match_idx}_f{frame_idx}",
                        match_id=f"match_{match_idx}",
                        source_video_id=f"video_{match_idx}",
                        pitch_type="5v5" if match_idx < 3 else "11v11",
                        split="unassigned",
                    )
                )
        # Link a record with a different match_id to video_0 to test transitive grouping.
        records.append(
            _make_record(
                sample_id="shared_video_frame",
                match_id="match_extra",
                source_video_id="video_0",
                pitch_type="5v5",
                split="unassigned",
            )
        )

        assigned = assign_splits_by_group(records, train_ratio=0.6, val_ratio=0.2, test_ratio=0.2, seed=7)
        report = validate_manifest(assigned, check_files=False)
        self.assertTrue(report.is_valid, msg=f"Unexpected errors: {report.errors}")

        video0_splits = {r.split for r in assigned if r.source_video_id == "video_0"}
        self.assertEqual(len(video0_splits), 1)

    def test_validate_manifest_detects_match_leakage(self) -> None:
        records = [
            _make_record("s1", "match_a", "video_1", split="train"),
            _make_record("s2", "match_a", "video_2", split="val"),
        ]
        report = validate_manifest(records, check_files=False)
        self.assertFalse(report.is_valid)
        self.assertTrue(any("match_id 'match_a'" in err for err in report.errors))

    def test_validate_manifest_detects_video_leakage(self) -> None:
        records = [
            _make_record("s1", "match_a", "shared_cam", split="train"),
            _make_record("s2", "match_b", "shared_cam", split="test"),
        ]
        report = validate_manifest(records, check_files=False)
        self.assertFalse(report.is_valid)
        self.assertTrue(any("source_video_id 'shared_cam'" in err for err in report.errors))

    def test_validate_manifest_checks_yolo_labels_and_counts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            (root / "images").mkdir()
            (root / "labels").mkdir()

            records = [
                _make_record("f1", "m1", "v1", pitch_type="5v5", split="train"),
                _make_record("f2", "m2", "v2", pitch_type="7v7", split="val"),
            ]
            for rec in records:
                (root / rec.image_path).write_bytes(b"fake-jpg")

            (root / records[0].label_path).write_text(
                "0 0.5 0.5 0.1 0.2\n1 0.2 0.3 0.08 0.18\n3 0.6 0.7 0.02 0.02\n",
                encoding="utf-8",
            )
            (root / records[1].label_path).write_text(
                "0 0.4 0.4 0.1 0.2\n2 0.7 0.5 0.09 0.19\n",
                encoding="utf-8",
            )

            report = validate_manifest(
                records,
                data_root=root,
                check_files=True,
                known_sources={"self_5v5_amateur"},
            )
            self.assertTrue(report.is_valid, msg=f"Unexpected errors: {report.errors}")
            self.assertEqual(report.warnings, [])
            self.assertEqual(report.class_counts, {"player": 2, "goalkeeper": 1, "ball": 1, "referee": 1})
            self.assertEqual(report.class_counts_by_pitch["5v5"], {"player": 1, "goalkeeper": 1, "ball": 1})
            self.assertEqual(report.class_counts_by_pitch["7v7"], {"player": 1, "referee": 1})

    def test_validate_yolo_label_rejects_invalid_class_and_bounds(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            label_path = Path(tmp_dir) / "bad.txt"
            label_path.write_text(
                "4 0.5 0.5 0.1 0.1\n"
                "0 1.2 0.5 0.1 0.1\n"
                "3 0.5 0.5 0.0 0.1\n",
                encoding="utf-8",
            )
            class_ids, errors = validate_yolo_label_file(label_path)
            self.assertEqual(class_ids, [])
            self.assertEqual(len(errors), 3)

    def test_cli_and_sources_csv(self) -> None:
        sources_csv = Path(__file__).resolve().parents[1] / "datasets" / "metadata" / "sources.csv"
        source_ids = load_source_ids_csv(sources_csv)
        self.assertIn("self_5v5_amateur", source_ids)

        with tempfile.TemporaryDirectory() as tmp_dir:
            manifest_path = Path(tmp_dir) / "manifest.csv"
            save_manifest_csv(
                [
                    _make_record("s1", "m1", "v1", split="train"),
                    _make_record("s2", "m1", "v1", split="val"),
                ],
                manifest_path,
            )
            stdout = io.StringIO()
            with contextlib.redirect_stdout(stdout):
                exit_code = cli_main(["--manifest", str(manifest_path), "--skip-files", "--json"])
            self.assertEqual(exit_code, 1)
            self.assertIn('"is_valid": false', stdout.getvalue())


if __name__ == "__main__":
    unittest.main()
