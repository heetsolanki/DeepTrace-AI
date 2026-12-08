import asyncio
from io import BytesIO
import unittest
from unittest import mock

import numpy as np
from fastapi import HTTPException
from PIL import Image
from starlette.datastructures import Headers, UploadFile

from backend import main
from backend.services.detector import FaceDetectionError, detect_largest_face


def encode_image(image, image_format="PNG", **save_options):
    output = BytesIO()
    image.save(output, format=image_format, **save_options)
    return output.getvalue()


class FakeDetector:
    model_name = "test-model"
    device = "cpu"

    def __init__(self, face_detected=False):
        self.face_detected = face_detected
        self.images = []

    def predict_image_views(self, image):
        self.images.append(image.copy())
        prediction = {
            "status": "success",
            "model": self.model_name,
            "device": self.device,
            "inference_strategy": "full_image_and_largest_yunet_crop",
            "probability_type": "uncalibrated_softmax",
            "probability_note": "Uncalibrated softmax probabilities.",
            "prediction": "fake",
            "confidence": 80.0,
            "class_probabilities": {"fake": 80.0, "real": 20.0},
            "full_image": {
                "prediction": "fake",
                "fake_probability": 0.8,
                "real_probability": 0.2,
            },
            "face_analysis": {
                "status": "detected" if self.face_detected else "no_face",
                "face_detected": self.face_detected,
                "face_count": 1 if self.face_detected else 0,
                "prediction": "real" if self.face_detected else None,
                "fake_probability": 0.1 if self.face_detected else None,
                "real_probability": 0.9 if self.face_detected else None,
                "error_code": None,
            },
            "face_detection": {
                "status": "detected" if self.face_detected else "no_face",
                "face_detected": self.face_detected,
                "face_count": 1 if self.face_detected else 0,
                "face_index": 0 if self.face_detected else None,
                "face_box": (1, 2, 20, 20) if self.face_detected else None,
                "selection_policy": "largest_valid_area_then_detector_order",
                "error_code": None,
            },
            "agreement": False if self.face_detected else None,
        }
        return prediction


class ImageApiTests(unittest.TestCase):
    def test_boundary_distance_uses_unrounded_full_score(self):
        upload = self.make_upload(encode_image(Image.new("RGB", (2, 2))))
        response = main.ImagePredictionResponse(**self.invoke_with_detector(upload, FakeDetector()))
        for score, distance in ((0.0, 0.5), (0.4999, 0.0001), (0.5, 0.0), (0.56, 0.06), (1.0, 0.5)):
            with self.subTest(score=score):
                response.full_image.fake_probability = score
                self.assertAlmostEqual(response.model_dump()["full_image_boundary_distance"], distance)

    def make_upload(self, content, content_type="image/png", filename="sample.png"):
        return UploadFile(
            filename=filename,
            file=BytesIO(content),
            headers=Headers({"content-type": content_type}),
        )

    def invoke(self, upload):
        return asyncio.run(main.predict_image(upload))

    def invoke_with_detector(self, upload, detector):
        with mock.patch.object(main, "detector", detector):
            return self.invoke(upload)

    def assert_http_error(self, upload, expected_status):
        with self.assertRaises(HTTPException) as raised:
            self.invoke(upload)
        self.assertEqual(raised.exception.status_code, expected_status)
        self.assertIsInstance(raised.exception.detail, dict)
        self.assertIn("code", raised.exception.detail)
        self.assertTrue(upload.file.closed)

    def test_image_endpoint_returns_full_and_face_views(self):
        detector = FakeDetector(face_detected=True)
        content = encode_image(Image.new("RGB", (32, 24), (25, 50, 75)))
        result = self.invoke_with_detector(
            self.make_upload(content),
            detector,
        )

        self.assertEqual(result["prediction"], "fake")
        self.assertEqual(result["model"], "test-model")
        self.assertEqual(result["class_probabilities"], {"fake": 80.0, "real": 20.0})
        self.assertEqual(result["full_image"]["prediction"], "fake")
        self.assertAlmostEqual(
            result["full_image"]["fake_probability"]
            + result["full_image"]["real_probability"],
            1.0,
        )
        self.assertEqual(result["face_analysis"]["prediction"], "real")
        self.assertAlmostEqual(
            result["face_analysis"]["fake_probability"]
            + result["face_analysis"]["real_probability"],
            1.0,
        )
        self.assertFalse(result["agreement"])
        self.assertEqual(result["warning_codes"], [])
        self.assertEqual(result["filename"], "sample.png")
        self.assertEqual(detector.images[0].mode, "RGB")

    def test_image_endpoint_reports_no_face_without_dropping_full_result(self):
        detector = FakeDetector()
        content = encode_image(Image.new("RGB", (32, 24), (25, 50, 75)))
        result = self.invoke_with_detector(
            self.make_upload(content),
            detector,
        )

        self.assertEqual(result["prediction"], "fake")
        self.assertFalse(result["face_analysis"]["face_detected"])
        self.assertIsNone(result["face_analysis"]["prediction"])
        self.assertIsNone(result["agreement"])
        self.assertEqual(result["warning_codes"], ["no_face_detected"])

    def test_image_endpoint_applies_exif_orientation(self):
        image = Image.new("RGB", (2, 3), (20, 30, 40))
        exif = image.getexif()
        exif[274] = 6
        content = encode_image(image, "JPEG", exif=exif.tobytes())
        detector = FakeDetector()
        self.invoke_with_detector(
            self.make_upload(content, "image/jpeg", "rotated.jpg"),
            detector,
        )
        self.assertEqual(detector.images[0].size, (3, 2))

    def test_image_endpoint_composites_transparency_on_white(self):
        image = Image.new("RGBA", (1, 1), (255, 0, 0, 0))
        detector = FakeDetector()
        self.invoke_with_detector(
            self.make_upload(encode_image(image)),
            detector,
        )
        self.assertEqual(detector.images[0].getpixel((0, 0)), (255, 255, 255))

    def test_image_endpoint_rejects_unsupported_media_type(self):
        upload = self.make_upload(b"not an image", "text/plain", "sample.txt")
        self.assert_http_error(upload, 415)

    def test_image_endpoint_rejects_mismatched_media_type(self):
        jpeg = encode_image(Image.new("RGB", (2, 2)), "JPEG")
        upload = self.make_upload(jpeg, "image/png")
        self.assert_http_error(upload, 415)

    def test_image_endpoint_rejects_corrupted_image(self):
        upload = self.make_upload(b"not an image")
        self.assert_http_error(upload, 400)

    def test_image_endpoint_rejects_empty_file(self):
        upload = self.make_upload(b"")
        self.assert_http_error(upload, 400)

    def test_image_endpoint_accepts_webp(self):
        content = encode_image(Image.new("RGB", (4, 3), (10, 20, 30)), "WEBP")
        detector = FakeDetector()
        result = self.invoke_with_detector(
            self.make_upload(content, "image/webp", "sample.webp"),
            detector,
        )
        self.assertEqual(result["status"], "success")
        self.assertEqual(result["filename"], "sample.webp")

    def test_image_endpoint_enforces_upload_size(self):
        content = encode_image(Image.new("RGB", (2, 2)))
        upload = self.make_upload(content)
        with mock.patch.object(main, "MAX_FILE_SIZE", 4):
            self.assert_http_error(upload, 413)

    def test_image_endpoint_enforces_decoded_pixel_limit(self):
        content = encode_image(Image.new("RGB", (3, 2)))
        upload = self.make_upload(content)
        with mock.patch.object(main, "MAX_DECODED_PIXELS", 5):
            self.assert_http_error(upload, 413)

    def test_image_endpoint_requires_a_loaded_model(self):
        content = encode_image(Image.new("RGB", (2, 2)))
        upload = self.make_upload(content)
        with mock.patch.object(main, "detector", None):
            with self.assertRaises(HTTPException) as raised:
                self.invoke(upload)
        self.assertEqual(raised.exception.status_code, 503)
        self.assertTrue(upload.file.closed)

    def test_image_endpoint_reports_face_detector_failure(self):
        content = encode_image(Image.new("RGB", (2, 2)))
        detector = mock.Mock()
        detector.predict_image_views.side_effect = FaceDetectionError(
            "missing YuNet asset"
        )
        with self.assertLogs("backend.main", level="ERROR"):
            with mock.patch.object(main, "detector", detector):
                self.assert_http_error(self.make_upload(content), 503)

    def test_image_endpoint_reports_model_inference_failure(self):
        content = encode_image(Image.new("RGB", (2, 2)))
        detector = mock.Mock()
        detector.predict_image_views.side_effect = RuntimeError("model failed")
        with self.assertLogs("backend.main", level="ERROR"):
            with mock.patch.object(main, "detector", detector):
                self.assert_http_error(self.make_upload(content), 500)

    def test_model_initialization_failure_propagates_from_lifespan(self):
        async def start_application():
            with mock.patch.object(
                main,
                "DeepfakeDetector",
                side_effect=RuntimeError("checkpoint initialization failed"),
            ):
                async with main.lifespan(main.app):
                    self.fail("Lifespan should not start without a model")

        with mock.patch.object(main, "detector", None):
            with self.assertRaisesRegex(
                RuntimeError,
                "checkpoint initialization failed",
            ):
                asyncio.run(start_application())


class FaceDetectionTests(unittest.TestCase):
    @staticmethod
    def make_detector(faces):
        detector = mock.Mock()
        detector.detect.return_value = (None, faces)
        return detector

    def test_no_detections_are_reported_without_a_crop(self):
        for faces in (None, np.empty((0, 15), dtype=np.float32)):
            with self.subTest(faces=faces is None):
                with mock.patch(
                    "backend.services.detector.cv2.FaceDetectorYN.create",
                    return_value=self.make_detector(faces),
                ):
                    result = detect_largest_face(Image.new("RGB", (40, 30)))

                self.assertIsNone(result.face)
                self.assertEqual(result.face_count, 0)
                self.assertIsNone(result.face_box)

    def test_largest_face_uses_stable_detector_order_for_ties(self):
        detections = np.zeros((3, 15), dtype=np.float32)
        detections[:, 4] = 0.95
        detections[0, :4] = (10, 10, 20, 20)
        detections[1, :4] = (50, 40, 40, 30)
        detections[2, :4] = (0, 0, 40, 30)
        fake_detector = self.make_detector(detections)

        with mock.patch(
            "backend.services.detector.cv2.FaceDetectorYN.create",
            return_value=fake_detector,
        ):
            result = detect_largest_face(Image.new("RGB", (100, 100)))

        self.assertEqual(result.face_count, 3)
        self.assertEqual(result.face_index, 1)
        self.assertEqual(result.face_box, (50, 40, 40, 30))
        self.assertEqual(result.face.size, (40, 30))

    def test_invalid_face_detections_fail_explicitly(self):
        detections = np.zeros((1, 15), dtype=np.float32)
        with mock.patch(
            "backend.services.detector.cv2.FaceDetectorYN.create",
            return_value=self.make_detector(detections),
        ):
            with self.assertRaises(FaceDetectionError):
                detect_largest_face(Image.new("RGB", (40, 30)))


if __name__ == "__main__":
    unittest.main()
