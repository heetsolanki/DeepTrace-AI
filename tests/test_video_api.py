import asyncio
from io import BytesIO
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import cv2
import numpy as np
from fastapi import HTTPException
from PIL import Image
from starlette.datastructures import Headers, UploadFile

from backend import main
from backend.services.detector import FaceDetectionError
from backend.services.video_inference import FullImageInferenceError
from backend.services.video_processor import VideoDurationError


def build_synthetic_avi_bytes(frame_count=8, fps=10, size=(64, 48)):
    with tempfile.TemporaryDirectory() as temp_dir:
        video_path = Path(temp_dir) / "sample.avi"
        writer = cv2.VideoWriter(
            str(video_path),
            cv2.VideoWriter_fourcc(*"MJPG"),
            fps,
            size,
        )
        if not writer.isOpened():
            raise unittest.SkipTest("MJPG video encoder unavailable")
        try:
            width, height = size
            for index in range(frame_count):
                frame = np.full(
                    (height, width, 3),
                    (index * 20) % 255,
                    dtype=np.uint8,
                )
                writer.write(frame)
        finally:
            writer.release()
        return video_path.read_bytes()


class FakeVideoDetector:
    model_name = "experiment9"
    device = "cpu"

    def __init__(self, per_frame_results=None, face_detected=True, face_fake=0.2):
        self.per_frame_results = list(per_frame_results) if per_frame_results is not None else None
        self.face_detected = face_detected
        self.face_fake = face_fake
        self.calls = 0
        self.images = []

    def predict_image_views(self, image: Image.Image):
        self.images.append(image.copy())
        if self.per_frame_results is not None:
            result = self.per_frame_results[min(self.calls, len(self.per_frame_results) - 1)]
            self.calls += 1
            return result

        self.calls += 1
        face_detected = self.face_detected
        face_status = "detected" if face_detected else "no_face"
        face_pred = ("fake" if self.face_fake >= 0.5 else "real") if face_detected else None
        return {
            "status": "success",
            "model": self.model_name,
            "device": self.device,
            "prediction": "real",
            "full_image": {
                "prediction": "real",
                "fake_probability": 0.2,
                "real_probability": 0.8,
            },
            "face_detection": {
                "status": face_status,
                "face_detected": face_detected,
            },
            "face_analysis": {
                "status": face_status,
                "face_detected": face_detected,
                "prediction": face_pred,
                "fake_probability": self.face_fake if face_detected else None,
                "real_probability": (1.0 - self.face_fake) if face_detected else None,
            },
            "warning_codes": [] if face_detected else ["no_face_detected"],
        }


class VideoApiTests(unittest.TestCase):
    def setUp(self):
        self.temp_root = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_root.cleanup)
        self.real_named_temp_file = main.tempfile.NamedTemporaryFile

        def tracked_temp_file(*args, **kwargs):
            kwargs["dir"] = self.temp_root.name
            return self.real_named_temp_file(*args, **kwargs)

        self.temp_patch = mock.patch.object(
            main.tempfile,
            "NamedTemporaryFile",
            side_effect=tracked_temp_file,
        )
        self.temp_patch.start()
        self.addCleanup(self.temp_patch.stop)

    def assert_no_temp_files_left(self):
        leftover = list(Path(self.temp_root.name).iterdir())
        self.assertEqual(leftover, [], f"Temporary files were not cleaned up: {leftover}")

    @staticmethod
    def make_upload(content, content_type="video/x-msvideo", filename="sample.avi"):
        return UploadFile(
            filename=filename,
            file=BytesIO(content),
            headers=Headers({"content-type": content_type}),
        )

    @staticmethod
    def invoke(upload):
        return asyncio.run(main.predict_video(upload))

    def invoke_with_detector(self, upload, detector):
        with mock.patch.object(main, "detector", detector):
            return self.invoke(upload)

    def assert_http_error(self, upload, expected_status, expected_code):
        with self.assertRaises(HTTPException) as raised:
            self.invoke(upload)
        self.assertEqual(raised.exception.status_code, expected_status)
        self.assertIsInstance(raised.exception.detail, dict)
        self.assertEqual(raised.exception.detail["code"], expected_code)
        self.assertTrue(upload.file.closed)
        self.assert_no_temp_files_left()
        return raised.exception.detail

    def test_video_endpoint_returns_structured_authentic_response_and_cleans_up(self):
        content = build_synthetic_avi_bytes(frame_count=8, fps=10)
        detector = FakeVideoDetector(face_detected=True, face_fake=0.2)
        upload = self.make_upload(content)

        result = self.invoke_with_detector(upload, detector)
        validated = main.VideoPredictionResponse(**result)

        self.assertEqual(validated.status, "success")
        self.assertEqual(validated.filename, "sample.avi")
        self.assertEqual(validated.model, "experiment9")
        self.assertEqual(validated.probability_type, "uncalibrated_softmax")
        self.assertIn("uncalibrated softmax", validated.probability_note.lower())
        self.assertEqual(validated.verdict, "LIKELY_AUTHENTIC")
        self.assertEqual(validated.scores.mean_full_image_fake_score, 0.2)
        self.assertEqual(validated.scores.mean_face_fake_score, 0.2)
        self.assertEqual(validated.frame_statistics.frames_analyzed, 8)
        self.assertEqual(validated.frame_statistics.faces_detected, 8)
        self.assertEqual(validated.frame_statistics.usable_face_predictions, 8)
        self.assertEqual(validated.frame_statistics.face_coverage, 1.0)
        self.assertEqual(validated.metadata.frame_count, 8)
        self.assertEqual(validated.metadata.fps, 10.0)
        self.assertEqual(validated.metadata.width, 64)
        self.assertEqual(validated.metadata.height, 48)
        self.assertTrue(validated.metadata.timestamps_available)
        self.assertEqual(validated.frames[0].timestamp_seconds, 0.0)
        self.assertEqual(validated.limitations, [
            "largest_face_only",
            "uncalibrated_softmax_scores",
            "no_temporal_modeling",
        ])
        self.assertTrue(upload.file.closed)
        self.assert_no_temp_files_left()

    def test_video_endpoint_accepts_extensionless_upload_and_checks_decodability(self):
        content = build_synthetic_avi_bytes(frame_count=4, fps=10)
        detector = FakeVideoDetector(face_detected=True, face_fake=0.8)
        upload = self.make_upload(content, "video/avi", "clip_without_extension")

        result = self.invoke_with_detector(upload, detector)
        self.assertEqual(result["verdict"], "POTENTIALLY_MANIPULATED")
        self.assertEqual(result["filename"], "clip_without_extension")
        self.assert_no_temp_files_left()

    def test_video_endpoint_handles_no_face_and_insufficient_coverage_as_inconclusive(self):
        content = build_synthetic_avi_bytes(frame_count=8, fps=10)

        no_face_detector = FakeVideoDetector(face_detected=False)
        no_face = self.invoke_with_detector(self.make_upload(content), no_face_detector)
        self.assertEqual(no_face["verdict"], "INCONCLUSIVE")
        self.assertIn("no_faces_detected", no_face["warning_codes"])
        self.assertIsNone(no_face["scores"]["mean_face_fake_score"])
        self.assertEqual(no_face["scores"]["mean_full_image_fake_score"], 0.2)

        low_cov_frames = [
            FakeVideoDetector(face_detected=True, face_fake=0.9).predict_image_views(Image.new("RGB", (8, 8)))
        ] + [
            FakeVideoDetector(face_detected=False).predict_image_views(Image.new("RGB", (8, 8)))
            for _ in range(7)
        ]
        low_cov_detector = FakeVideoDetector(per_frame_results=low_cov_frames)
        low_cov = self.invoke_with_detector(self.make_upload(content), low_cov_detector)
        self.assertEqual(low_cov["verdict"], "INCONCLUSIVE")
        self.assertEqual(low_cov["frame_statistics"]["face_coverage"], 0.125)
        self.assertIn("insufficient_face_coverage", low_cov["warning_codes"])
        self.assert_no_temp_files_left()

    def test_video_endpoint_preserves_partial_status_for_unavailable_detection_and_failed_face_inference(self):
        content = build_synthetic_avi_bytes(frame_count=4, fps=10)
        unavailable_payload = {
            "status": "partial",
            "model": "experiment9",
            "device": "cpu",
            "prediction": "real",
            "full_image": {"prediction": "real", "fake_probability": 0.25, "real_probability": 0.75},
            "face_detection": {"status": "unavailable", "face_detected": None},
            "face_analysis": {
                "status": "unavailable",
                "face_detected": None,
                "prediction": None,
                "fake_probability": None,
                "real_probability": None,
            },
            "warning_codes": ["face_detection_unavailable"],
        }
        failed_face_payload = {
            "status": "success",
            "model": "experiment9",
            "device": "cpu",
            "prediction": "real",
            "full_image": {"prediction": "real", "fake_probability": 0.25, "real_probability": 0.75},
            "face_detection": {"status": "detected", "face_detected": True},
            "face_analysis": {
                "status": "detected",
                "face_detected": True,
                "prediction": None,
                "fake_probability": None,
                "real_probability": None,
            },
            "warning_codes": [],
        }

        detector = FakeVideoDetector(
            per_frame_results=[
                unavailable_payload,
                unavailable_payload,
                failed_face_payload,
                failed_face_payload,
            ]
        )
        result = self.invoke_with_detector(self.make_upload(content), detector)
        validated = main.VideoPredictionResponse(**result)

        self.assertEqual(validated.status, "partial")
        self.assertEqual(validated.verdict, "INCONCLUSIVE")
        self.assertEqual(validated.frame_statistics.frames_without_face, 0)
        self.assertEqual(validated.frame_statistics.frames_face_detection_unavailable, 2)
        self.assertEqual(validated.frame_statistics.frames_face_inference_failed, 2)
        self.assertEqual(validated.frame_statistics.usable_face_predictions, 0)
        self.assertEqual(validated.frame_statistics.face_coverage, 0.0)
        self.assertIn("face_detection_unavailable", validated.warning_codes)
        self.assertIn("face_inference_failed", validated.warning_codes)
        self.assertNotIn("no_faces_detected", validated.warning_codes)
        self.assert_no_temp_files_left()

    def test_video_endpoint_rejects_unsupported_mime_and_extension_mismatch(self):
        self.assert_http_error(
            self.make_upload(b"data", "text/plain", "sample.txt"),
            415,
            "unsupported_media_type",
        )
        self.assert_http_error(
            self.make_upload(b"data", "video/mp4", "sample.txt"),
            415,
            "unsupported_media_type",
        )
        self.assert_http_error(
            self.make_upload(b"data", "video/mp4", "sample.avi"),
            415,
            "media_type_mismatch",
        )

    def test_video_endpoint_rejects_empty_and_non_decodable_files(self):
        detector = FakeVideoDetector()
        with mock.patch.object(main, "detector", detector):
            self.assert_http_error(
                self.make_upload(b"", "video/mp4", "empty.mp4"),
                400,
                "invalid_video",
            )
            self.assert_http_error(
                self.make_upload(b"not actually an mp4 stream", "video/mp4", "fake.mp4"),
                400,
                "invalid_video",
            )

    def test_video_endpoint_enforces_chunked_100_mib_limit_constant(self):
        self.assertEqual(main.MAX_VIDEO_FILE_SIZE, 104_857_600)
        content = b"0123456789" * 3
        upload = self.make_upload(content, "video/mp4", "big.mp4")

        with mock.patch.object(main, "detector", FakeVideoDetector()), mock.patch.object(
            main, "MAX_VIDEO_FILE_SIZE", 20
        ), mock.patch.object(main, "VIDEO_UPLOAD_CHUNK_SIZE", 8):
            self.assert_http_error(upload, 413, "upload_too_large")

    def test_video_endpoint_maps_duration_limit_to_422_and_cleans_up(self):
        content = build_synthetic_avi_bytes(frame_count=4, fps=10)
        detector = FakeVideoDetector()

        with mock.patch.object(main, "detector", detector), mock.patch(
            "backend.main.analyze_video",
            side_effect=VideoDurationError("Video exceeds the 60-second limit."),
        ):
            self.assert_http_error(
                self.make_upload(content),
                422,
                "video_duration_exceeded",
            )

    def test_video_endpoint_requires_loaded_model_before_streaming_or_decoding(self):
        content = build_synthetic_avi_bytes(frame_count=4, fps=10)
        with mock.patch.object(main, "detector", None), mock.patch.object(
            main, "_stream_upload_to_temp_file"
        ) as stream_mock, mock.patch.object(main, "analyze_video") as analyze_mock:
            self.assert_http_error(
                self.make_upload(content),
                503,
                "model_unavailable",
            )
        stream_mock.assert_not_called()
        analyze_mock.assert_not_called()

    def test_video_endpoint_rejects_excess_concurrent_requests_and_releases_slots(self):
        content = build_synthetic_avi_bytes(frame_count=4, fps=10)
        detector = FakeVideoDetector()

        with mock.patch.object(main, "detector", detector), mock.patch.object(
            main, "MAX_CONCURRENT_VIDEO_REQUESTS", 1
        ), mock.patch.object(main, "_active_video_requests", 1), mock.patch.object(
            main, "_stream_upload_to_temp_file"
        ) as stream_mock:
            self.assert_http_error(
                self.make_upload(content),
                503,
                "service_busy",
            )
        stream_mock.assert_not_called()
        self.assertEqual(main._active_video_requests, 0)

    def test_video_endpoint_maps_face_detector_outage_to_503(self):
        content = build_synthetic_avi_bytes(frame_count=4, fps=10)
        detector = mock.Mock()
        detector.predict_image_views.side_effect = FaceDetectionError("YuNet missing")

        with self.assertLogs("backend.main", level="ERROR"):
            with mock.patch.object(main, "detector", detector):
                self.assert_http_error(
                    self.make_upload(content),
                    503,
                    "face_detection_unavailable",
                )

    def test_video_endpoint_returns_sanitized_500_on_inference_failures(self):
        content = build_synthetic_avi_bytes(frame_count=4, fps=10)
        secret_detail = "secret internal tensor shape cuda:0 details"

        for exc in (
            FullImageInferenceError(secret_detail),
            RuntimeError(secret_detail),
            ZeroDivisionError(secret_detail),
        ):
            with self.subTest(exc=type(exc).__name__):
                detector = mock.Mock()
                detector.predict_image_views.side_effect = exc
                with self.assertLogs("backend.main", level="ERROR"):
                    with mock.patch.object(main, "detector", detector):
                        detail = self.assert_http_error(
                            self.make_upload(content),
                            500,
                            "inference_failed",
                        )
                self.assertEqual(detail["message"], "Video inference failed.")
                self.assertNotIn(secret_detail, detail["message"])


if __name__ == "__main__":
    unittest.main()
