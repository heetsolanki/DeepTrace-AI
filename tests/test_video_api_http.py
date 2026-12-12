from io import BytesIO
import json
from pathlib import Path
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
import uuid
from unittest import mock

import cv2
import numpy as np
import uvicorn
from PIL import Image

from backend import main
from backend.services.detector import FaceDetection, FaceDetectionError
from backend.services.inference import DeepfakeDetector


class VideoApiHttpTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp_root = tempfile.TemporaryDirectory()
        cls.real_named_temp_file = main.tempfile.NamedTemporaryFile

        def tracked_temp_file(*args, **kwargs):
            kwargs["dir"] = cls.temp_root.name
            return cls.real_named_temp_file(*args, **kwargs)

        cls.temp_patch = mock.patch.object(
            main.tempfile,
            "NamedTemporaryFile",
            side_effect=tracked_temp_file,
        )
        cls.temp_patch.start()

        cls.detector_factory_patch = mock.patch.object(
            main,
            "DeepfakeDetector",
            wraps=DeepfakeDetector,
        )
        cls.detector_factory = cls.detector_factory_patch.start()
        cls.server = uvicorn.Server(
            uvicorn.Config(
                main.app,
                host="127.0.0.1",
                port=0,
                log_level="critical",
            )
        )
        cls.server_thread = threading.Thread(
            target=cls.server.run,
            daemon=True,
        )
        cls.server_thread.start()

        deadline = time.monotonic() + 90
        while (
            not cls.server.started
            and cls.server_thread.is_alive()
            and time.monotonic() < deadline
        ):
            time.sleep(0.1)

        if not cls.server.started:
            cls.server.should_exit = True
            cls.server_thread.join(timeout=10)
            cls.detector_factory_patch.stop()
            cls.temp_patch.stop()
            cls.temp_root.cleanup()
            raise RuntimeError("FastAPI video test server did not start.")

        cls.port = cls.server.servers[0].sockets[0].getsockname()[1]
        cls.base_url = f"http://127.0.0.1:{cls.port}"

    @classmethod
    def tearDownClass(cls):
        cls.server.should_exit = True
        cls.server_thread.join(timeout=30)
        cls.detector_factory_patch.stop()
        cls.temp_patch.stop()
        cls.temp_root.cleanup()
        if cls.server_thread.is_alive():
            raise RuntimeError("FastAPI video test server did not stop.")

    def assert_no_temp_files_left(self):
        leftover = list(Path(self.temp_root.name).iterdir())
        self.assertEqual(leftover, [], f"Temporary files were not cleaned up: {leftover}")

    @staticmethod
    def encode_synthetic_video(
        *,
        suffix=".avi",
        fourcc="MJPG",
        frame_count=8,
        fps=10,
        size=(80, 60),
    ):
        with tempfile.TemporaryDirectory() as temp_dir:
            video_path = Path(temp_dir) / f"sample{suffix}"
            writer = cv2.VideoWriter(
                str(video_path),
                cv2.VideoWriter_fourcc(*fourcc),
                fps,
                size,
            )
            if not writer.isOpened():
                raise unittest.SkipTest(f"{fourcc} video encoder unavailable")
            try:
                width, height = size
                for index in range(frame_count):
                    frame = np.full(
                        (height, width, 3),
                        (30 + index * 15) % 255,
                        dtype=np.uint8,
                    )
                    writer.write(frame)
            finally:
                writer.release()
            return video_path.read_bytes()

    @classmethod
    def post_file(
        cls,
        content,
        media_type="video/x-msvideo",
        filename="sample.avi",
        endpoint="/predict/video",
    ):
        boundary = f"DeepTrace-{uuid.uuid4().hex}"
        body = (
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="file"; filename="{filename}"\r\n'
            f"Content-Type: {media_type}\r\n\r\n"
        ).encode("ascii") + content + f"\r\n--{boundary}--\r\n".encode("ascii")
        request = urllib.request.Request(
            f"{cls.base_url}{endpoint}",
            data=body,
            headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=90) as response:
                return response.status, json.loads(response.read())
        except urllib.error.HTTPError as error:
            return error.code, json.loads(error.read())

    def test_http_accepts_supported_videos_and_reuses_loaded_detector(self):
        avi_bytes = self.encode_synthetic_video(suffix=".avi", fourcc="MJPG", frame_count=8, fps=10)
        mp4_bytes = self.encode_synthetic_video(suffix=".mp4", fourcc="mp4v", frame_count=8, fps=10)

        for content, media_type, filename in (
            (avi_bytes, "video/x-msvideo", "sample.avi"),
            (mp4_bytes, "video/mp4", "sample.mp4"),
        ):
            with self.subTest(filename=filename):
                status, result = self.post_file(content, media_type, filename)
                self.assertEqual(status, 200)
                validated = main.VideoPredictionResponse(**result)
                self.assertEqual(validated.filename, filename)
                self.assertEqual(validated.model, "experiment9")
                self.assertIn(validated.device, {"cpu", "cuda"})
                self.assertEqual(validated.probability_type, "uncalibrated_softmax")
                self.assertIn("uncalibrated softmax", validated.probability_note.lower())
                self.assertEqual(validated.verdict, "INCONCLUSIVE")
                self.assertEqual(validated.frame_statistics.frames_analyzed, 8)
                self.assertEqual(validated.frame_statistics.faces_detected, 0)
                self.assertEqual(validated.frame_statistics.frames_without_face, 8)
                self.assertIn("no_faces_detected", validated.warning_codes)
                self.assertEqual(validated.metadata.width, 80)
                self.assertEqual(validated.metadata.height, 60)
                self.assertEqual(validated.limitations, [
                    "largest_face_only",
                    "uncalibrated_softmax_scores",
                    "no_temporal_modeling",
                ])

        face_crop = Image.new("RGB", (48, 48), (110, 90, 80))
        with mock.patch(
            "backend.services.inference.detect_largest_face",
            return_value=FaceDetection(face_crop, 1, (10, 10, 48, 48), 0),
        ):
            repeated = [
                self.post_file(avi_bytes, "video/x-msvideo", "face_clip.avi")
                for _ in range(3)
            ]

        for status, payload in repeated:
            self.assertEqual(status, 200)
            self.assertIn(payload["verdict"], {"LIKELY_AUTHENTIC", "POTENTIALLY_MANIPULATED"})
            self.assertEqual(payload["frame_statistics"]["faces_detected"], 8)
            self.assertEqual(payload["frame_statistics"]["usable_face_predictions"], 8)
            self.assertEqual(payload["frame_statistics"]["face_coverage"], 1.0)
            self.assertTrue(0.0 <= payload["scores"]["mean_face_fake_score"] <= 1.0)
            self.assertEqual(payload["verdict"], repeated[0][1]["verdict"])
            self.assertEqual(payload["scores"], repeated[0][1]["scores"])

        self.assertEqual(self.detector_factory.call_count, 1)
        self.assert_no_temp_files_left()

    def test_http_rejects_invalid_formats_sizes_duration_and_cleans_up(self):
        status, response = self.post_file(b"plain text", "text/plain", "note.txt")
        self.assertEqual(status, 415)
        self.assertEqual(response["detail"]["code"], "unsupported_media_type")

        status, response = self.post_file(b"data", "video/mp4", "clip.txt")
        self.assertEqual(status, 415)
        self.assertEqual(response["detail"]["code"], "unsupported_media_type")

        status, response = self.post_file(b"data", "video/mp4", "clip.avi")
        self.assertEqual(status, 415)
        self.assertEqual(response["detail"]["code"], "media_type_mismatch")

        status, response = self.post_file(b"", "video/mp4", "empty.mp4")
        self.assertEqual(status, 400)
        self.assertEqual(response["detail"]["code"], "invalid_video")

        status, response = self.post_file(b"not a valid video stream", "video/mp4", "corrupt.mp4")
        self.assertEqual(status, 400)
        self.assertEqual(response["detail"]["code"], "invalid_video")

        with mock.patch.object(main, "MAX_VIDEO_FILE_SIZE", 1024), mock.patch.object(
            main, "VIDEO_UPLOAD_CHUNK_SIZE", 256
        ):
            status, response = self.post_file(b"x" * 2048, "video/mp4", "oversized.mp4")
        self.assertEqual(status, 413)
        self.assertEqual(response["detail"]["code"], "upload_too_large")

        long_video = self.encode_synthetic_video(
            suffix=".avi",
            fourcc="MJPG",
            frame_count=61,
            fps=1,
            size=(32, 32),
        )
        status, response = self.post_file(long_video, "video/x-msvideo", "too_long.avi")
        self.assertEqual(status, 422)
        self.assertEqual(response["detail"]["code"], "video_duration_exceeded")

        self.assert_no_temp_files_left()

    def test_http_handles_unavailable_model_busy_slots_and_sanitized_500(self):
        avi_bytes = self.encode_synthetic_video(frame_count=4, fps=10)

        with mock.patch.object(main, "detector", None):
            status, response = self.post_file(avi_bytes)
        self.assertEqual(status, 503)
        self.assertEqual(response["detail"]["code"], "model_unavailable")

        with mock.patch.object(main, "MAX_CONCURRENT_VIDEO_REQUESTS", 1), mock.patch.object(
            main, "_active_video_requests", 1
        ):
            status, response = self.post_file(avi_bytes)
        self.assertEqual(status, 503)
        self.assertEqual(response["detail"]["code"], "service_busy")

        secret_error = "sensitive internal cuda stack details"
        with mock.patch.object(
            main.detector,
            "_predict_probabilities",
            side_effect=RuntimeError(secret_error),
        ):
            status, response = self.post_file(avi_bytes)
        self.assertEqual(status, 500)
        self.assertEqual(response["detail"]["code"], "inference_failed")
        self.assertEqual(response["detail"]["message"], "Video inference failed.")
        self.assertNotIn(secret_error, json.dumps(response))

        self.assert_no_temp_files_left()

    def test_http_partial_face_detection_and_face_inference_failures(self):
        avi_bytes = self.encode_synthetic_video(frame_count=4, fps=10)

        with mock.patch(
            "backend.services.inference.detect_largest_face",
            side_effect=[
                FaceDetectionError("yunet failure 1"),
                FaceDetectionError("yunet failure 2"),
                FaceDetection(None, 0, None, None),
                FaceDetection(None, 0, None, None),
            ],
        ):
            status, unavailable_res = self.post_file(avi_bytes)

        self.assertEqual(status, 200)
        self.assertEqual(unavailable_res["status"], "partial")
        self.assertEqual(unavailable_res["verdict"], "INCONCLUSIVE")
        self.assertEqual(unavailable_res["frame_statistics"]["frames_analyzed"], 4)
        self.assertEqual(unavailable_res["frame_statistics"]["faces_detected"], 0)
        self.assertEqual(unavailable_res["frame_statistics"]["usable_face_predictions"], 0)
        self.assertEqual(unavailable_res["frame_statistics"]["frames_without_face"], 2)
        self.assertEqual(unavailable_res["frame_statistics"]["frames_face_detection_unavailable"], 2)
        self.assertEqual(unavailable_res["frame_statistics"]["face_coverage"], 0.0)
        self.assertTrue(0.0 <= unavailable_res["scores"]["mean_full_image_fake_score"] <= 1.0)
        self.assertIsNone(unavailable_res["scores"]["mean_face_fake_score"])
        self.assertIn("face_detection_unavailable", unavailable_res["warning_codes"])
        self.assertNotIn("no_faces_detected", unavailable_res["warning_codes"])

        face_crop_fail = Image.new("RGB", (36, 36), (120, 60, 40))
        face_crop_ok = Image.new("RGB", (48, 48), (60, 120, 90))
        original_predict_probs = main.detector._predict_probabilities

        def selective_face_failure(image):
            if image.size == (36, 36):
                raise RuntimeError("synthetic face crop failure")
            return original_predict_probs(image)

        with mock.patch(
            "backend.services.inference.detect_largest_face",
            side_effect=[
                FaceDetection(face_crop_fail, 1, (0, 0, 36, 36), 0),
                FaceDetection(face_crop_fail, 1, (0, 0, 36, 36), 0),
                FaceDetection(face_crop_ok, 1, (0, 0, 48, 48), 0),
                FaceDetection(face_crop_ok, 1, (0, 0, 48, 48), 0),
            ],
        ), mock.patch.object(
            main.detector,
            "_predict_probabilities",
            side_effect=selective_face_failure,
        ):
            status, face_fail_res = self.post_file(avi_bytes)

        self.assertEqual(status, 200)
        self.assertEqual(face_fail_res["status"], "partial")
        self.assertIn(face_fail_res["verdict"], {"LIKELY_AUTHENTIC", "POTENTIALLY_MANIPULATED"})
        self.assertEqual(face_fail_res["frame_statistics"]["faces_detected"], 4)
        self.assertEqual(face_fail_res["frame_statistics"]["usable_face_predictions"], 2)
        self.assertEqual(face_fail_res["frame_statistics"]["frames_face_inference_failed"], 2)
        self.assertEqual(face_fail_res["frame_statistics"]["face_coverage"], 0.5)
        self.assertTrue(0.0 <= face_fail_res["scores"]["mean_face_fake_score"] <= 1.0)
        self.assertIn("face_inference_failed", face_fail_res["warning_codes"])
        self.assert_no_temp_files_left()

    def test_http_image_endpoint_and_status_remain_operational(self):
        with urllib.request.urlopen(f"{self.base_url}/status", timeout=30) as response:
            self.assertEqual(response.status, 200)
            status_payload = json.loads(response.read())
        self.assertTrue(status_payload["model_loaded"])
        self.assertEqual(status_payload["model"], "experiment9")

        image = Image.new("RGB", (64, 64), (70, 100, 130))
        output = BytesIO()
        image.save(output, format="PNG")
        status, image_payload = self.post_file(
            output.getvalue(),
            media_type="image/png",
            filename="sample.png",
            endpoint="/predict/image",
        )
        self.assertEqual(status, 200)
        self.assertEqual(image_payload["model"], "experiment9")
        self.assertIn(image_payload["prediction"], {"fake", "real"})
        self.assertEqual(self.detector_factory.call_count, 1)


if __name__ == "__main__":
    unittest.main()
