import csv
import json
from pathlib import Path
import tempfile
import unittest

from research.video_evaluation.prepare_test_manifest import (
    EXPECTED_YUNET_SHA256,
    PROTOCOL_VERSION,
    audit_sealed_test_metadata,
    prepare_sealed_test_evaluation,
    validate_test_manifest_and_protocol,
)
from research.video_evaluation.prepare_val_manifest import (
    EXPECTED_CHECKPOINT_SHA256,
    compute_sha256,
    load_original_ff_labels,
    read_csv_rows,
)


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _component_rows(id_a: str, id_b: str, split: str) -> list[dict]:
    comp = f"{id_a}_{id_b}"
    return [
        {
            "file_path": f"original/{id_a}.mp4",
            "category": "original",
            "label": "REAL",
            "split": split,
            "component_id": comp,
            "frame_count": "300",
            "file_size_mb": "1.2",
        },
        {
            "file_path": f"original/{id_b}.mp4",
            "category": "original",
            "label": "REAL",
            "split": split,
            "component_id": comp,
            "frame_count": "310",
            "file_size_mb": "1.3",
        },
        {
            "file_path": f"Deepfakes/{id_a}_{id_b}.mp4",
            "category": "Deepfakes",
            "label": "FAKE",
            "split": split,
            "component_id": comp,
            "frame_count": "300",
            "file_size_mb": "1.2",
        },
        {
            "file_path": f"Deepfakes/{id_b}_{id_a}.mp4",
            "category": "Deepfakes",
            "label": "FAKE",
            "split": split,
            "component_id": comp,
            "frame_count": "310",
            "file_size_mb": "1.3",
        },
        {
            "file_path": f"FaceShifter/{id_a}_{id_b}.mp4",
            "category": "FaceShifter",
            "label": "FAKE",
            "split": split,
            "component_id": comp,
            "frame_count": "300",
            "file_size_mb": "1.2",
        },
        {
            "file_path": f"FaceShifter/{id_b}_{id_a}.mp4",
            "category": "FaceShifter",
            "label": "FAKE",
            "split": split,
            "component_id": comp,
            "frame_count": "310",
            "file_size_mb": "1.3",
        },
        {
            "file_path": f"FaceSwap/{id_a}_{id_b}.mp4",
            "category": "FaceSwap",
            "label": "FAKE",
            "split": split,
            "component_id": comp,
            "frame_count": "300",
            "file_size_mb": "1.2",
        },
        {
            "file_path": f"FaceSwap/{id_b}_{id_a}.mp4",
            "category": "FaceSwap",
            "label": "FAKE",
            "split": split,
            "component_id": comp,
            "frame_count": "310",
            "file_size_mb": "1.3",
        },
    ]


class VideoEvalPhase3ATests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.root = Path(self.temp_dir.name)

        ckpt = self.root / "models" / "efficientnet_b0_experiment9_best.pth"
        ckpt.parent.mkdir(parents=True, exist_ok=True)
        ckpt.write_bytes(b"e9-weights")
        self.ckpt_sha = compute_sha256(ckpt)

        yunet = self.root / "models" / "face_detection" / "yunet.onnx"
        yunet.parent.mkdir(parents=True, exist_ok=True)
        yunet.write_bytes(b"yunet-weights")
        self.yunet_sha = compute_sha256(yunet)

        self.splits_rows = []
        self.splits_rows.extend(_component_rows("000", "001", "train"))
        self.splits_rows.extend(_component_rows("002", "003", "val"))
        for idx in range(5):
            a = f"{100 + idx * 2:03d}"
            b = f"{101 + idx * 2:03d}"
            self.splits_rows.extend(_component_rows(a, b, "test"))

        self.splits_csv = self.root / "data" / "ff_c23_metadata" / "experiment7_splits.csv"
        _write_csv(
            self.splits_csv,
            ["file_path", "category", "label", "split", "component_id", "frame_count", "file_size_mb"],
            self.splits_rows,
        )

        self.download_manifest_csv = (
            self.root / "data" / "ff_c23_metadata" / "experiment7_download_manifest.csv"
        )
        _write_csv(
            self.download_manifest_csv,
            ["file_path", "category", "label", "split", "component_id", "frame_count", "file_size_mb", "kaggle_path"],
            [
                dict(r, kaggle_path=f"FaceForensics++_C23/{r['file_path']}")
                for r in self.splits_rows
                if r["split"] in {"train", "val"}
            ],
        )

        self.original_csv_dir = (
            self.root / "data" / "ff_c23_metadata" / "FaceForensics++_C23" / "csv"
        )
        for cat, lbl in (
            ("original", "REAL"),
            ("Deepfakes", "FAKE"),
            ("FaceShifter", "FAKE"),
            ("FaceSwap", "FAKE"),
        ):
            _write_csv(
                self.original_csv_dir / f"{cat}.csv",
                ["File Path", "Label"],
                [
                    {"File Path": r["file_path"], "Label": lbl}
                    for r in self.splits_rows
                    if r["category"] == cat
                ],
            )

        self.ff_faces_csv = self.root / "data" / "ff_c23_metadata" / "experiment7_faces.csv"
        _write_csv(
            self.ff_faces_csv,
            ["split", "component_id"],
            [{"split": "train", "component_id": "000_001"}],
        )

        self.v4_csv = self.root / "data" / "dataset_v4_draft" / "manifest.csv"
        _write_csv(
            self.v4_csv,
            ["component_id"],
            [{"component_id": "002_003"}],
        )

        self.out_manifest = (
            self.root / "research" / "video_evaluation" / "manifests" / "ff_c23_test_subset_manifest.csv"
        )
        self.out_protocol = (
            self.root / "research" / "video_evaluation" / "configs" / f"{PROTOCOL_VERSION}.json"
        )
        self.out_audit = (
            self.root / "research" / "video_evaluation" / "results" / "phase3a_test_preparation_audit.json"
        )

    def _prepare(self, component_count=3):
        return prepare_sealed_test_evaluation(
            repo_root=self.root,
            splits_csv=self.splits_csv,
            download_manifest_csv=self.download_manifest_csv,
            original_csv_dir=self.original_csv_dir,
            ff_faces_csv=self.ff_faces_csv,
            dataset_v4_manifest=self.v4_csv,
            output_manifest_path=self.out_manifest,
            output_protocol_path=self.out_protocol,
            output_audit_path=self.out_audit,
            component_count=component_count,
            seed=42,
            verify_binary_hashes=False,
        )

    def test_deterministic_subset_selection_and_component_grouping(self):
        rows1, proto1, audit1 = self._prepare(component_count=3)
        bytes1 = self.out_manifest.read_bytes()

        rows2, proto2, _ = self._prepare(component_count=3)
        bytes2 = self.out_manifest.read_bytes()

        self.assertEqual(bytes1, bytes2)
        self.assertEqual(proto1["dataset_manifest"]["sha256"], proto2["dataset_manifest"]["sha256"])
        self.assertEqual(len(rows1), 24)
        self.assertEqual(
            audit1["selected_subset"]["class_distribution"],
            {"fake": 18, "real": 6},
        )
        self.assertEqual(
            audit1["selected_subset"]["manipulation_method_distribution"],
            {"Deepfakes": 6, "FaceShifter": 6, "FaceSwap": 6, "original": 6},
        )
        self.assertEqual(
            audit1["selected_subset"]["availability_distribution"],
            {"not_downloaded": 24},
        )
        self.assertTrue(audit1["validation"]["passed"])

    def test_incomplete_components_are_excluded_without_splitting_groups(self):
        # Drop one FaceSwap row from component 100_101 -> only 4 complete components remain.
        filtered = [
            r for r in self.splits_rows
            if r["file_path"] != "FaceSwap/100_101.mp4"
        ]
        _write_csv(
            self.splits_csv,
            ["file_path", "category", "label", "split", "component_id", "frame_count", "file_size_mb"],
            filtered,
        )
        audit = audit_sealed_test_metadata(
            splits_rows=filtered,
            download_rows=read_csv_rows(self.download_manifest_csv),
            original_labels=load_original_ff_labels(self.original_csv_dir),
        )
        self.assertEqual(audit["total_test_components"], 5)
        self.assertEqual(audit["complete_test_components"], 4)
        self.assertEqual(audit["incomplete_test_components"], ["100_101"])

        with self.assertRaisesRegex(ValueError, "only 4 available"):
            self._prepare(component_count=5)

    def test_isolation_rejects_train_val_or_faces_overlap(self):
        # Introduce overlap in experiment7_faces.csv with a test component.
        _write_csv(
            self.ff_faces_csv,
            ["split", "component_id"],
            [{"split": "train", "component_id": "100_101"}],
        )
        with self.assertRaisesRegex(ValueError, "isolation/metadata check failed"):
            self._prepare(component_count=3)

    def test_validation_rejects_protocol_and_manifest_tampering(self):
        rows, protocol, _ = self._prepare(component_count=3)
        original_labels = load_original_ff_labels(self.original_csv_dir)

        # 1. Tamper frozen protocol threshold and checkpoint SHA-256.
        bad_proto = json.loads(json.dumps(protocol))
        bad_proto["aggregation"]["decision_threshold"] = 0.6
        bad_proto["checkpoint_sha256"] = "0" * 64
        res_proto = validate_test_manifest_and_protocol(
            rows,
            bad_proto,
            manifest_path=self.out_manifest,
            splits_rows=self.splits_rows,
            original_labels=original_labels,
            repo_root=self.root,
            verify_binary_hashes=True,
        )
        self.assertFalse(res_proto["passed"])
        self.assertTrue(any("aggregation" in i for i in res_proto["issues"]))
        self.assertTrue(any("checkpoint" in i.lower() for i in res_proto["issues"]))

        # 2. Tamper manifest label & inject duplicate row.
        bad_rows = [dict(r) for r in rows]
        bad_rows[0]["binary_label"] = 1
        bad_rows.append(dict(rows[1]))
        res_rows = validate_test_manifest_and_protocol(
            bad_rows,
            protocol,
            manifest_path=self.out_manifest,
            splits_rows=self.splits_rows,
            original_labels=original_labels,
            repo_root=self.root,
            verify_binary_hashes=True,
        )
        self.assertFalse(res_rows["passed"])
        self.assertTrue(any("Label mismatch" in i for i in res_rows["issues"]))
        self.assertTrue(any("Duplicate" in i for i in res_rows["issues"]))

    def test_real_repo_frozen_test_subset_and_protocol_integrity(self):
        repo_root = Path(__file__).resolve().parents[1]
        manifest_path = (
            repo_root / "research" / "video_evaluation" / "manifests" / "ff_c23_test_subset_manifest.csv"
        )
        protocol_path = (
            repo_root / "research" / "video_evaluation" / "configs" / f"{PROTOCOL_VERSION}.json"
        )
        if not manifest_path.is_file() or not protocol_path.is_file():
            self.skipTest("Phase 3A artifacts not generated yet")

        manifest_rows = read_csv_rows(manifest_path)
        protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
        splits_rows = read_csv_rows(
            repo_root / "data" / "ff_c23_metadata" / "experiment7_splits.csv"
        )
        original_labels = load_original_ff_labels(
            repo_root / "data" / "ff_c23_metadata" / "FaceForensics++_C23" / "csv"
        )
        result = validate_test_manifest_and_protocol(
            manifest_rows,
            protocol,
            manifest_path=manifest_path,
            splits_rows=splits_rows,
            original_labels=original_labels,
            repo_root=repo_root,
            verify_binary_hashes=True,
        )
        self.assertTrue(result["passed"], msg=result["issues"])
        self.assertEqual(result["manifest_video_count"], 240)
        self.assertEqual(result["manifest_component_count"], 30)
        self.assertEqual(protocol["checkpoint_sha256"], EXPECTED_CHECKPOINT_SHA256)
        self.assertEqual(protocol["face_detection"]["model_sha256"], EXPECTED_YUNET_SHA256)


if __name__ == "__main__":
    unittest.main()
