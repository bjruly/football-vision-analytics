"""CPU unit tests for Phase 3 detection preflight gate."""

from __future__ import annotations

import contextlib
import io
from pathlib import Path
import tempfile
import unittest

from football_vision.data import DatasetRecord, save_manifest_csv
from football_vision.detection import load_simple_yaml, prepare_detection_run
from football_vision.detection.__main__ import main as cli_main


def _write_sources_csv(path: Path, rights_verified: str = "true") -> None:
    path.write_text(
        "source_id,name,kind,pitch_types,license,commercial_ok,attribution_required,"
        "rights_verified,url_or_origin,notes\n"
        f"verified_5v5,Sample 5v5,self_recorded,\"5v5,7v7,11v11\",Internal,true,false,{rights_verified},local,test\n",
        encoding="utf-8",
    )


def _write_model_yaml(path: Path, model_name: str = "YOLO11n") -> None:
    path.write_text(
        f"model_name: {model_name}\n"
        "architecture: yolo11n\n"
        "task: detect\n"
        "nc: 4\n"
        "names:\n"
        "  0: player\n"
        "  1: goalkeeper\n"
        "  2: referee\n"
        "  3: ball\n",
        encoding="utf-8",
    )


def _write_experiment_yaml(
    path: Path,
    model_config_path: Path,
    manifest_path: Path,
    model_name: str = "YOLO11n",
) -> None:
    path.write_text(
        "experiment_name: test_yolo11n_baseline\n"
        f"model_name: {model_name}\n"
        f"model_config: {model_config_path}\n"
        f"manifest_path: {manifest_path}\n"
        "seed: 42\n"
        "imgsz: 640\n"
        "batch: 16\n",
        encoding="utf-8",
    )


def _clean_records() -> list[DatasetRecord]:
    return [
        DatasetRecord("s1", "img/1.jpg", "lbl/1.txt", "verified_5v5", "m1", "v1", "5v5", "train", "v1"),
        DatasetRecord("s2", "img/2.jpg", "lbl/2.txt", "verified_5v5", "m2", "v2", "5v5", "val", "v1"),
        DatasetRecord("s3", "img/3.jpg", "lbl/3.txt", "verified_5v5", "m3", "v3", "5v5", "test", "v1"),
    ]


class DetectionPreflightTests(unittest.TestCase):
    """Tests for Phase 3 preflight checks without network or ultralytics."""

    def test_repo_yaml_configs_parse_correctly(self) -> None:
        repo_root = Path(__file__).resolve().parents[1]
        model_cfg = load_simple_yaml(repo_root / "configs" / "models" / "yolo11n.yaml")
        exp_cfg = load_simple_yaml(repo_root / "configs" / "experiments" / "yolo11n_baseline.yaml")

        self.assertEqual(model_cfg["model_name"], "YOLO11n")
        self.assertEqual(model_cfg["nc"], 4)
        self.assertEqual(
            model_cfg["names"],
            {0: "player", 1: "goalkeeper", 2: "referee", 3: "ball"},
        )
        self.assertEqual(exp_cfg["model_name"], "YOLO11n")
        self.assertEqual(exp_cfg["seed"], 42)
        self.assertEqual(exp_cfg["imgsz"], 640)
        self.assertEqual(exp_cfg["batch"], 16)
        self.assertIsNone(exp_cfg["results"])

    def test_prepare_detection_run_passes_with_verified_source_and_clean_splits(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            sources_path = root / "sources.csv"
            manifest_path = root / "manifest.csv"
            model_cfg = root / "yolo11n.yaml"
            exp_cfg = root / "exp.yaml"

            _write_sources_csv(sources_path, rights_verified="true")
            save_manifest_csv(_clean_records(), manifest_path)
            _write_model_yaml(model_cfg, "YOLO11n")
            _write_experiment_yaml(exp_cfg, model_cfg, manifest_path, "YOLO11n")

            result = prepare_detection_run(exp_cfg, sources_path=sources_path)
            self.assertTrue(result.is_ready, msg=f"Unexpected errors: {result.errors}")
            self.assertEqual(result.split_counts, {"train": 1, "val": 1, "test": 1})

    def test_prepare_detection_run_fails_when_rights_unverified(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            sources_path = root / "sources.csv"
            manifest_path = root / "manifest.csv"
            model_cfg = root / "yolo11n.yaml"
            exp_cfg = root / "exp.yaml"

            _write_sources_csv(sources_path, rights_verified="false")
            save_manifest_csv(_clean_records(), manifest_path)
            _write_model_yaml(model_cfg)
            _write_experiment_yaml(exp_cfg, model_cfg, manifest_path)

            result = prepare_detection_run(exp_cfg, sources_path=sources_path)
            self.assertFalse(result.is_ready)
            self.assertTrue(any("rights_verified=false" in err for err in result.errors))

    def test_prepare_detection_run_fails_with_unassigned_split(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            sources_path = root / "sources.csv"
            manifest_path = root / "manifest.csv"
            model_cfg = root / "yolo11n.yaml"
            exp_cfg = root / "exp.yaml"

            _write_sources_csv(sources_path, rights_verified="true")
            records = _clean_records() + [
                DatasetRecord("s4", "img/4.jpg", "lbl/4.txt", "verified_5v5", "m4", "v4", "5v5", "unassigned", "v1")
            ]
            save_manifest_csv(records, manifest_path)
            _write_model_yaml(model_cfg)
            _write_experiment_yaml(exp_cfg, model_cfg, manifest_path)

            result = prepare_detection_run(exp_cfg, sources_path=sources_path)
            self.assertFalse(result.is_ready)
            self.assertTrue(any("unassigned" in err for err in result.errors))

    def test_prepare_detection_run_fails_on_group_leakage(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            sources_path = root / "sources.csv"
            manifest_path = root / "manifest.csv"
            model_cfg = root / "yolo11n.yaml"
            exp_cfg = root / "exp.yaml"

            _write_sources_csv(sources_path, rights_verified="true")
            records = [
                DatasetRecord("s1", "img/1.jpg", "lbl/1.txt", "verified_5v5", "m1", "v1", "5v5", "train", "v1"),
                DatasetRecord("s2", "img/2.jpg", "lbl/2.txt", "verified_5v5", "m1", "v2", "5v5", "val", "v1"),
            ]
            save_manifest_csv(records, manifest_path)
            _write_model_yaml(model_cfg)
            _write_experiment_yaml(exp_cfg, model_cfg, manifest_path)

            result = prepare_detection_run(exp_cfg, sources_path=sources_path)
            self.assertFalse(result.is_ready)
            self.assertTrue(any("Data leakage" in err for err in result.errors))

    def test_prepare_detection_run_fails_for_non_yolo11n_model(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            sources_path = root / "sources.csv"
            manifest_path = root / "manifest.csv"
            model_cfg = root / "yolo11s.yaml"
            exp_cfg = root / "exp.yaml"

            _write_sources_csv(sources_path, rights_verified="true")
            save_manifest_csv(_clean_records(), manifest_path)
            _write_model_yaml(model_cfg, model_name="YOLO11s")
            _write_experiment_yaml(exp_cfg, model_cfg, manifest_path, model_name="YOLO11s")

            result = prepare_detection_run(exp_cfg, sources_path=sources_path)
            self.assertFalse(result.is_ready)
            self.assertTrue(any("YOLO11s" in err for err in result.errors))

    def test_cli_returns_zero_on_ready_and_one_on_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            sources_path = root / "sources.csv"
            manifest_path = root / "manifest.csv"
            model_cfg = root / "yolo11n.yaml"
            exp_cfg = root / "exp.yaml"

            _write_sources_csv(sources_path, rights_verified="true")
            save_manifest_csv(_clean_records(), manifest_path)
            _write_model_yaml(model_cfg)
            _write_experiment_yaml(exp_cfg, model_cfg, manifest_path)

            stdout = io.StringIO()
            with contextlib.redirect_stdout(stdout):
                ok_code = cli_main(["--config", str(exp_cfg), "--sources", str(sources_path), "--json"])
            self.assertEqual(ok_code, 0)
            self.assertIn('"is_ready": true', stdout.getvalue())

            _write_sources_csv(sources_path, rights_verified="false")
            with contextlib.redirect_stdout(io.StringIO()):
                err_code = cli_main(["--config", str(exp_cfg), "--sources", str(sources_path)])
            self.assertEqual(err_code, 1)


if __name__ == "__main__":
    unittest.main()
