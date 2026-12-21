"""CPU unit tests for dataset manifest loading, splitting, and leakage checks."""

from __future__ import annotations

import contextlib
import io
from pathlib import Path
import tempfile
import unittest

from football_vision.data import (
    DatasetRecord,
    SourceMetadata,
    assign_splits_by_group,
    load_manifest_csv,
    load_source_ids_csv,
    load_sources_csv,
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

    def test_load_manifest_csv_handles_utf8_bom(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            manifest_path = Path(tmp_dir) / "bom_manifest.csv"
            csv_text = (
                "sample_id,image_path,label_path,source_id,match_id,source_video_id,"
                "pitch_type,split,label_version\n"
                "s1,images/s1.jpg,labels/s1.txt,src1,Match_A,Video_1,5v5,unassigned,v1\n"
            )
            manifest_path.write_bytes(b"\xef\xbb\xbf" + csv_text.encode("utf-8"))
            loaded = load_manifest_csv(manifest_path)
        self.assertEqual(len(loaded), 1)
        self.assertEqual(loaded[0].sample_id, "s1")
        self.assertEqual(loaded[0].match_id, "Match_A")

    def test_transitive_chain_through_video_and_match_stays_in_same_split(self) -> None:
        records = [
            _make_record("a", "M1", "V1", split="unassigned"),
            _make_record("b", "M2", "V1", split="unassigned"),
            _make_record("c", "M2", "V2", split="unassigned"),
            _make_record("d", "M3", "V3", split="unassigned"),
            _make_record("e", "M4", "V4", split="unassigned"),
        ]
        assigned = assign_splits_by_group(records, train_ratio=0.6, val_ratio=0.2, test_ratio=0.2, seed=42)
        chain_splits = {assigned[0].split, assigned[1].split, assigned[2].split}
        self.assertEqual(len(chain_splits), 1)

        # Transitive leakage across the same chain must also be caught by validator.
        leaked = [
            _make_record("a", "M1", "V1", split="train"),
            _make_record("b", "M2", "V1", split="train"),
            _make_record("c", "M2", "V2", split="test"),
        ]
        report = validate_manifest(leaked, check_files=False)
        self.assertFalse(report.is_valid)
        self.assertTrue(any("linked match/video group" in err for err in report.errors))

    def test_casefold_match_id_not_split_and_preserves_original_case(self) -> None:
        records = [
            _make_record("s1", "Match_A", "v1", split="unassigned"),
            _make_record("s2", " match_a ", "v2", split="unassigned"),
            _make_record("s3", "Match_B", "v3", split="unassigned"),
            _make_record("s4", "Match_C", "v4", split="unassigned"),
        ]
        assigned = assign_splits_by_group(records, seed=11)
        self.assertEqual(assigned[0].split, assigned[1].split)
        self.assertEqual(assigned[0].match_id, "Match_A")
        self.assertEqual(assigned[1].match_id, " match_a ")

        leaked = [
            _make_record("s1", "Match_A", "v1", split="train"),
            _make_record("s2", "match_a", "v2", split="val"),
        ]
        report = validate_manifest(leaked, check_files=False)
        self.assertFalse(report.is_valid)
        self.assertTrue(any("match_id 'match_a'" in err for err in report.errors))

    def test_assign_splits_rejects_record_missing_both_ids(self) -> None:
        records = [
            _make_record("s1", "", "", split="unassigned"),
        ]
        with self.assertRaises(ValueError):
            assign_splits_by_group(records)

    def test_unassigned_mixed_with_train_for_same_match_is_error(self) -> None:
        records = [
            _make_record("s1", "match_1", "v1", split="unassigned"),
            _make_record("s2", "match_1", "v2", split="train"),
        ]
        report = validate_manifest(records, check_files=False, allow_unassigned=True)
        self.assertFalse(report.is_valid)
        self.assertTrue(any("match_id 'match_1'" in err for err in report.errors))

        pure_unassigned = [_make_record("s1", "match_1", "v1", split="unassigned")]
        self.assertTrue(validate_manifest(pure_unassigned, check_files=False, allow_unassigned=True).is_valid)
        self.assertFalse(validate_manifest(pure_unassigned, check_files=False, allow_unassigned=False).is_valid)

    def test_validate_manifest_detects_match_and_video_leakage(self) -> None:
        match_leak = [
            _make_record("s1", "match_a", "video_1", split="train"),
            _make_record("s2", "match_a", "video_2", split="val"),
        ]
        self.assertFalse(validate_manifest(match_leak, check_files=False).is_valid)

        video_leak = [
            _make_record("s1", "match_a", "shared_cam", split="train"),
            _make_record("s2", "match_b", "shared_cam", split="test"),
        ]
        self.assertFalse(validate_manifest(video_leak, check_files=False).is_valid)

    def test_cross_source_same_match_warns_without_splitting_group(self) -> None:
        records = [
            _make_record("s1", "Match_X", "v1", split="train", source_id="src_1"),
            _make_record("s2", "match_x", "v2", split="train", source_id="src_2"),
        ]
        report = validate_manifest(records, check_files=False)
        self.assertTrue(report.is_valid)
        self.assertTrue(any("Cross-source match" in w for w in report.warnings))

    def test_validate_yolo_label_rejects_out_of_bounds_edges(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            label_path = Path(tmp_dir) / "overflow.txt"
            label_path.write_text(
                "0 0.95 0.50 0.20 0.20\n"
                "1 0.05 0.50 0.20 0.20\n"
                "2 0.50 0.95 0.20 0.20\n"
                "3 0.50 0.05 0.02 0.20\n",
                encoding="utf-8",
            )
            class_ids, errors = validate_yolo_label_file(label_path)
        self.assertEqual(class_ids, [])
        self.assertEqual(len(errors), 4)
        self.assertTrue(all("box edges" in err for err in errors))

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

    def test_validate_manifest_checks_yolo_labels_and_sources(self) -> None:
        sources = {
            "src_5v5": SourceMetadata("src_5v5", ("5v5",), rights_verified=True),
            "src_7v7": SourceMetadata("src_7v7", ("7v7",), rights_verified=True),
        }
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            (root / "images").mkdir()
            (root / "labels").mkdir()

            records = [
                _make_record("f1", "m1", "v1", pitch_type="5v5", split="train", source_id="src_5v5"),
                _make_record("f2", "m2", "v2", pitch_type="7v7", split="val", source_id="src_7v7"),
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
                sources=sources,
            )
            self.assertTrue(report.is_valid, msg=f"Unexpected errors: {report.errors}")
            self.assertEqual(report.class_counts, {"player": 2, "goalkeeper": 1, "ball": 1, "referee": 1})
            self.assertEqual(report.class_counts_by_pitch["5v5"], {"player": 1, "goalkeeper": 1, "ball": 1})
            self.assertEqual(report.class_counts_by_pitch["7v7"], {"player": 1, "referee": 1})
            self.assertTrue(any("Distribution warning" in w for w in report.warnings))

    def test_sources_unverified_and_mismatched_pitch_type_are_errors(self) -> None:
        sources_csv = Path(__file__).resolve().parents[1] / "datasets" / "metadata" / "sources.csv"
        repo_sources = load_sources_csv(sources_csv)
        self.assertIn("self_5v5_amateur", load_source_ids_csv(sources_csv))
        self.assertFalse(repo_sources["self_5v5_amateur"].rights_verified)

        unverified_record = [
            _make_record("s1", "m1", "v1", pitch_type="5v5", split="train", source_id="self_5v5_amateur")
        ]
        report_unverified = validate_manifest(
            unverified_record, check_files=False, sources=repo_sources
        )
        self.assertFalse(report_unverified.is_valid)
        self.assertTrue(any("rights_verified=false" in err for err in report_unverified.errors))

        verified_sources = {
            "src_5v5_only": SourceMetadata("src_5v5_only", ("5v5",), rights_verified=True),
        }
        wrong_pitch = [
            _make_record("s2", "m2", "v2", pitch_type="11v11", split="train", source_id="src_5v5_only")
        ]
        report_pitch = validate_manifest(wrong_pitch, check_files=False, sources=verified_sources)
        self.assertFalse(report_pitch.is_valid)
        self.assertTrue(any("not allowed for source_id" in err for err in report_pitch.errors))

    def test_cli_assign_splits_writes_new_file_without_modifying_input(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            input_manifest = root / "input_manifest.csv"
            output_manifest = root / "assigned_manifest.csv"

            records = [
                _make_record(f"s{i}", f"m{i}", f"v{i}", pitch_type="5v5", split="unassigned")
                for i in range(6)
            ]
            save_manifest_csv(records, input_manifest)
            original_bytes = input_manifest.read_bytes()

            stdout = io.StringIO()
            with contextlib.redirect_stdout(stdout):
                exit_code = cli_main(
                    [
                        "--manifest",
                        str(input_manifest),
                        "--assign-splits",
                        "--output",
                        str(output_manifest),
                        "--skip-files",
                        "--json",
                    ]
                )

            self.assertEqual(exit_code, 0)
            self.assertEqual(input_manifest.read_bytes(), original_bytes)
            self.assertTrue(output_manifest.is_file())
            assigned = load_manifest_csv(output_manifest)
            self.assertTrue(all(r.split in {"train", "val", "test"} for r in assigned))

            # Refusing to overwrite the input manifest.
            with contextlib.redirect_stdout(io.StringIO()):
                overwrite_code = cli_main(
                    [
                        "--manifest",
                        str(input_manifest),
                        "--assign-splits",
                        "--output",
                        str(input_manifest),
                        "--skip-files",
                    ]
                )
            self.assertEqual(overwrite_code, 1)


if __name__ == "__main__":
    unittest.main()
