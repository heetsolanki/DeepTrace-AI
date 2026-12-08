import os
import tempfile
from threading import Lock
import unittest
from pathlib import Path
from unittest import mock

import torch
from PIL import Image
from torch import nn

from backend.services.detector import FaceDetection, FaceDetectionError
from backend.services.inference import (
    CLASS_TO_IDX,
    EXPERIMENT8_MODEL_PATH,
    EXPERIMENT9_MODEL_PATH,
    DeepfakeDetector,
)


ROOT = Path(__file__).resolve().parents[1]


class FixedLogits(nn.Module):
    def __init__(self, outputs):
        super().__init__()
        self.outputs = outputs
        self.calls = 0

    def forward(self, tensor):
        index = min(self.calls, len(self.outputs) - 1)
        self.calls += 1
        output = torch.tensor(
            self.outputs[index],
            dtype=torch.float32,
            device=tensor.device,
        )
        return output.unsqueeze(0).repeat(tensor.shape[0], 1)


class InferenceServiceTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.image_path = Path(self.temp_dir.name) / "sample.png"
        Image.new("RGB", (96, 96), color=(120, 80, 60)).save(self.image_path)
        self.face = Image.new("RGB", (48, 64), color=(80, 100, 120))

    @staticmethod
    def make_detector(outputs):
        detector = DeepfakeDetector.__new__(DeepfakeDetector)
        detector.device = torch.device("cpu")
        detector.class_to_idx = CLASS_TO_IDX.copy()
        detector.idx_to_class = {
            index: label for label, index in CLASS_TO_IDX.items()
        }
        detector.model_name = "test-model"
        detector.model = FixedLogits(outputs)
        detector._inference_lock = Lock()
        return detector

    def test_default_e9_and_explicit_e8_checkpoints_load(self):
        e9 = DeepfakeDetector()
        e8 = DeepfakeDetector(model_path=EXPERIMENT8_MODEL_PATH)

        self.assertEqual(e9.checkpoint_path, EXPERIMENT9_MODEL_PATH)
        self.assertEqual(e9.model_name, "experiment9")
        self.assertEqual(e8.checkpoint_path, EXPERIMENT8_MODEL_PATH)
        self.assertEqual(e8.model_name, "experiment8")
        self.assertEqual(e9.class_to_idx, {"fake": 0, "real": 1})
        self.assertEqual(e8.class_to_idx, {"fake": 0, "real": 1})
        self.assertFalse(e9.model.training)
        self.assertFalse(e8.model.training)

    def test_relative_checkpoint_path_is_root_relative(self):
        original_directory = Path.cwd()
        try:
            os.chdir(self.temp_dir.name)
            detector = DeepfakeDetector(
                Path("models") / "efficientnet_b0_experiment8_best.pth"
            )
        finally:
            os.chdir(original_directory)
        self.assertEqual(detector.checkpoint_path, EXPERIMENT8_MODEL_PATH)

    def test_cpu_compatibility_with_real_e9_checkpoint(self):
        with mock.patch("torch.cuda.is_available", return_value=False):
            detector = DeepfakeDetector()
        self.assertEqual(detector.device, torch.device("cpu"))
        with mock.patch(
            "backend.services.inference.detect_largest_face",
            return_value=FaceDetection(None, 0, None, None),
        ):
            result = detector.predict_dual_view(self.image_path)
        self.assertEqual(result["device"], "cpu")

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is not available")
    def test_cuda_inference_when_available(self):
        detector = DeepfakeDetector()
        self.assertEqual(detector.device, torch.device("cuda"))
        with mock.patch(
            "backend.services.inference.detect_largest_face",
            return_value=FaceDetection(None, 0, None, None),
        ):
            result = detector.predict_dual_view(self.image_path)
        self.assertEqual(result["status"], "success")

    def test_missing_checkpoint_fails_without_fallback(self):
        missing = Path(self.temp_dir.name) / "missing-e9.pth"
        with self.assertRaisesRegex(FileNotFoundError, "Model checkpoint"):
            DeepfakeDetector(model_path=missing)

        with mock.patch(
            "backend.services.inference.torch.load",
            side_effect=RuntimeError("checkpoint load failure"),
        ) as load:
            with self.assertRaisesRegex(RuntimeError, "Unable to safely load"):
                DeepfakeDetector()
        load.assert_called_once()
        self.assertEqual(load.call_args.args[0], EXPERIMENT9_MODEL_PATH)

    def test_checkpoint_class_mapping_is_validated(self):
        with mock.patch(
            "backend.services.inference.torch.load",
            return_value={
                "class_to_idx": {"real": 0, "fake": 1},
                "model_state_dict": {},
            },
        ):
            with self.assertRaisesRegex(ValueError, "Unexpected class mapping"):
                DeepfakeDetector(model_path=EXPERIMENT9_MODEL_PATH)

    def test_corrupted_checkpoint_has_clear_initialization_error(self):
        checkpoint = Path(self.temp_dir.name) / "corrupt.pth"
        checkpoint.write_bytes(b"not a PyTorch checkpoint")
        with self.assertRaisesRegex(RuntimeError, "Unable to safely load"):
            DeepfakeDetector(model_path=checkpoint)

    def test_full_image_and_face_predictions_agree(self):
        detector = self.make_detector([[2.0, 0.0], [1.0, 0.0]])
        with mock.patch(
            "backend.services.inference.detect_largest_face",
            return_value=FaceDetection(self.face, 1, (0, 0, 48, 64), 0),
        ) as extract:
            result = detector.predict_dual_view(self.image_path)

        extract.assert_called_once()
        self.assertEqual(result["status"], "success")
        self.assertEqual(result["model"], "test-model")
        self.assertEqual(result["probability_type"], "uncalibrated_softmax")
        self.assertIn("Uncalibrated softmax", result["probability_note"])
        self.assertEqual(result["full_image"]["prediction"], "fake")
        self.assertEqual(result["face_analysis"]["prediction"], "fake")
        self.assertTrue(result["face_analysis"]["face_detected"])
        self.assertTrue(result["agreement"])

    def test_full_image_and_face_predictions_can_disagree(self):
        detector = self.make_detector([[0.0, 2.0], [2.0, 0.0]])
        with mock.patch(
            "backend.services.inference.detect_largest_face",
            return_value=FaceDetection(self.face, 1, (0, 0, 48, 64), 0),
        ):
            result = detector.predict_dual_view(self.image_path)
        self.assertEqual(result["full_image"]["prediction"], "real")
        self.assertEqual(result["face_analysis"]["prediction"], "fake")
        self.assertFalse(result["agreement"])

    def test_api_image_views_report_largest_face_and_both_predictions(self):
        detector = self.make_detector([[0.0, 2.0], [2.0, 0.0]])
        detection = FaceDetection(
            self.face,
            face_count=2,
            face_box=(4, 8, 48, 64),
            face_index=1,
        )
        with mock.patch(
            "backend.services.inference.detect_largest_face",
            return_value=detection,
        ):
            result = detector.predict_image_views(self.face)

        self.assertEqual(result["prediction"], "real")
        self.assertEqual(result["full_image"]["prediction"], "real")
        self.assertEqual(result["face_analysis"]["prediction"], "fake")
        self.assertEqual(result["face_detection"]["face_count"], 2)
        self.assertEqual(result["face_detection"]["face_box"], (4, 8, 48, 64))
        self.assertFalse(result["agreement"])
        self.assertEqual(detector.model.calls, 2)

    def test_api_image_views_keep_full_prediction_when_no_face_is_found(self):
        detector = self.make_detector([[0.0, 2.0]])
        with mock.patch(
            "backend.services.inference.detect_largest_face",
            return_value=FaceDetection(None, 0, None, None),
        ):
            result = detector.predict_image_views(self.face)

        self.assertEqual(result["prediction"], "real")
        self.assertFalse(result["face_analysis"]["face_detected"])
        self.assertIsNone(result["face_analysis"]["prediction"])
        self.assertEqual(result["face_detection"]["face_count"], 0)
        self.assertIsNone(result["agreement"])
        self.assertEqual(detector.model.calls, 1)

    def test_api_image_views_preserve_full_prediction_when_yunet_fails(self):
        detector = self.make_detector([[0.0, 2.0]])
        with mock.patch(
            "backend.services.inference.detect_largest_face",
            side_effect=FaceDetectionError("missing YuNet asset"),
        ):
            with self.assertLogs("backend.services.inference", level="WARNING"):
                result = detector.predict_image_views(self.face)

        self.assertEqual(result["status"], "partial")
        self.assertEqual(result["prediction"], "real")
        self.assertEqual(result["full_image"]["prediction"], "real")
        self.assertEqual(result["face_analysis"]["status"], "unavailable")
        self.assertIsNone(result["face_analysis"]["face_detected"])
        self.assertIsNone(result["face_analysis"]["face_count"])
        self.assertEqual(
            result["face_analysis"]["error_code"],
            "face_detection_unavailable",
        )
        self.assertEqual(result["warning_codes"], ["face_detection_unavailable"])
        self.assertIsNone(result["agreement"])

    def test_no_face_keeps_full_result_and_nulls_face_fields(self):
        detector = self.make_detector([[0.0, 2.0]])
        with mock.patch(
            "backend.services.inference.detect_largest_face",
            return_value=FaceDetection(None, 0, None, None),
        ):
            result = detector.predict_dual_view(self.image_path)
        self.assertEqual(result["full_image"]["prediction"], "real")
        self.assertEqual(
            result["face_analysis"],
            {
                "face_detected": False,
                "prediction": None,
                "fake_probability": None,
                "real_probability": None,
            },
        )
        self.assertIsNone(result["agreement"])
        self.assertEqual(detector.model.calls, 1)

    def test_dual_view_probabilities_are_finite_bounded_and_sum_to_one(self):
        detector = self.make_detector([[0.4, 0.7], [0.2, 0.8]])
        with mock.patch(
            "backend.services.inference.detect_largest_face",
            return_value=FaceDetection(self.face, 1, (0, 0, 48, 64), 0),
        ):
            result = detector.predict_dual_view(self.image_path)
        for view in (result["full_image"], result["face_analysis"]):
            self.assertTrue(0.0 <= view["fake_probability"] <= 1.0)
            self.assertTrue(0.0 <= view["real_probability"] <= 1.0)
            self.assertAlmostEqual(
                view["fake_probability"] + view["real_probability"],
                1.0,
            )

    def test_non_finite_model_output_is_rejected(self):
        detector = self.make_detector([[float("nan"), 0.0]])
        with mock.patch(
            "backend.services.inference.detect_largest_face",
            return_value=FaceDetection(None, 0, None, None),
        ):
            with self.assertRaisesRegex(RuntimeError, "non-finite"):
                detector.predict_dual_view(self.image_path)

    def test_corrupted_image_is_rejected(self):
        corrupted = Path(self.temp_dir.name) / "corrupted.jpg"
        corrupted.write_bytes(b"not an image")
        detector = self.make_detector([[1.0, 0.0]])
        with self.assertRaisesRegex(ValueError, "Invalid or corrupted image"):
            detector.predict_dual_view(corrupted)

    def test_unsupported_image_format_is_rejected(self):
        unsupported = Path(self.temp_dir.name) / "sample.gif"
        unsupported.write_bytes(b"GIF89a")
        detector = self.make_detector([[1.0, 0.0]])
        with self.assertRaisesRegex(ValueError, "Unsupported image format"):
            detector.predict_dual_view(unsupported)

    def test_missing_image_is_rejected(self):
        missing = Path(self.temp_dir.name) / "missing.jpg"
        detector = self.make_detector([[1.0, 0.0]])
        with self.assertRaisesRegex(FileNotFoundError, "Image file not found"):
            detector.predict_dual_view(missing)

    def test_existing_predict_return_format_is_preserved(self):
        detector = self.make_detector([[2.0, 0.0]])
        result = detector.predict(self.face)
        self.assertEqual(
            set(result),
            {"prediction", "confidence", "class_probabilities", "device"},
        )
        self.assertEqual(result["prediction"], "fake")
        self.assertEqual(result["class_probabilities"]["fake"], 88.08)
        self.assertEqual(result["class_probabilities"]["real"], 11.92)

    def test_file_and_upload_face_detection_use_same_visible_pixels(self):
        image = Image.new("RGBA", (8, 6), (190, 10, 30, 0))
        image.putpixel((0, 0), (10, 20, 30, 255))
        image.save(self.image_path)
        detector = self.make_detector([[0.0, 1.0]])
        with mock.patch("backend.services.detector.cv2.FaceDetectorYN.create") as create:
            detect = create.return_value.detect
            detect.return_value = (1, None)
            detector.predict_image_views(image)
            detector.predict_from_path(self.image_path)
            detector.predict_dual_view(self.image_path)
        uploaded, crop_path, dual_path = [call.args[0] for call in detect.call_args_list]
        self.assertEqual(uploaded[0, 0].tolist(), [30, 20, 10])
        self.assertEqual(uploaded[0, 1].tolist(), [255, 255, 255])
        self.assertTrue((crop_path == uploaded).all())
        self.assertTrue((dual_path == uploaded).all())

    def test_existing_predict_from_path_return_format_is_preserved(self):
        detector = self.make_detector([[0.0, 2.0]])
        with mock.patch(
            "backend.services.inference.detect_largest_face",
            return_value=FaceDetection(self.face, 1, (0, 0, 48, 64), 0),
        ):
            result = detector.predict_from_path(self.image_path)
        self.assertEqual(
            set(result),
            {
                "prediction",
                "confidence",
                "class_probabilities",
                "device",
                "face_detected",
                "face_size",
            },
        )
        self.assertTrue(result["face_detected"])
        self.assertEqual(result["face_size"], {"width": 48, "height": 64})
        self.assertEqual(result["prediction"], "real")

    def test_existing_predict_from_path_no_face_format_is_preserved(self):
        detector = self.make_detector([[0.0, 2.0]])
        with mock.patch(
            "backend.services.inference.detect_largest_face",
            return_value=FaceDetection(None, 0, None, None),
        ):
            result = detector.predict_from_path(self.image_path)
        self.assertEqual(
            set(result),
            {
                "prediction",
                "confidence",
                "class_probabilities",
                "face_detected",
                "device",
                "message",
            },
        )
        self.assertFalse(result["face_detected"])


if __name__ == "__main__":
    unittest.main()
