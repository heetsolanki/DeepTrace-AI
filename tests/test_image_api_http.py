import json
from io import BytesIO
import threading
import time
import unittest
import urllib.error
import urllib.request
import uuid
from unittest import mock

import numpy as np
import uvicorn
from PIL import Image

from backend import main
from backend.services.detector import FaceDetection, FaceDetectionError
from backend.services.inference import DeepfakeDetector


class ImageApiHttpTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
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
            raise RuntimeError("FastAPI image test server did not start.")

        cls.port = cls.server.servers[0].sockets[0].getsockname()[1]
        cls.base_url = f"http://127.0.0.1:{cls.port}"

    @classmethod
    def tearDownClass(cls):
        cls.server.should_exit = True
        cls.server_thread.join(timeout=30)
        cls.detector_factory_patch.stop()
        if cls.server_thread.is_alive():
            raise RuntimeError("FastAPI image test server did not stop.")

    @staticmethod
    def encode_image(image_format):
        image = Image.new("RGB", (80, 60), (70, 100, 130))
        output = BytesIO()
        image.save(output, format=image_format)
        return output.getvalue()

    @classmethod
    def post_file(cls, content, media_type="image/png", filename="sample.png"):
        boundary = f"DeepTrace-{uuid.uuid4().hex}"
        body = (
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="file"; filename="{filename}"\r\n'
            f"Content-Type: {media_type}\r\n\r\n"
        ).encode("ascii") + content + f"\r\n--{boundary}--\r\n".encode("ascii")
        request = urllib.request.Request(
            f"{cls.base_url}/predict/image",
            data=body,
            headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=90) as response:
                return response.status, json.loads(response.read())
        except urllib.error.HTTPError as error:
            return error.code, json.loads(error.read())

    def test_http_accepts_supported_formats_and_repeated_requests(self):
        for image_format, media_type, filename in (
            ("PNG", "image/png", "sample.png"),
            ("JPEG", "image/jpeg", "sample.jpg"),
            ("WEBP", "image/webp", "sample.webp"),
        ):
            with self.subTest(format=image_format):
                status, result = self.post_file(
                    self.encode_image(image_format),
                    media_type,
                    filename,
                )
                self.assertEqual(status, 200)
                self.assertEqual(result["status"], "success")
                self.assertEqual(result["filename"], filename)
                self.assertEqual(result["model"], "experiment9")
                self.assertIn(result["device"], {"cpu", "cuda"})
                self.assertEqual(result["prediction"], result["full_image"]["prediction"])
                self.assertAlmostEqual(
                    result["full_image_boundary_distance"],
                    abs(result["full_image"]["fake_probability"] - 0.5),
                )
                self.assertEqual(
                    set(result["class_probabilities"]),
                    {"fake", "real"},
                )
                self.assertTrue(
                    all(0.0 <= value <= 100.0
                        for value in result["class_probabilities"].values())
                )
                self.assertAlmostEqual(
                    sum(result["class_probabilities"].values()),
                    100.0,
                    places=2,
                )
                self.assertTrue(
                    0.0 <= result["full_image"]["fake_probability"] <= 1.0
                )
                self.assertTrue(
                    0.0 <= result["full_image"]["real_probability"] <= 1.0
                )
                self.assertAlmostEqual(
                    result["full_image"]["fake_probability"]
                    + result["full_image"]["real_probability"],
                    1.0,
                    places=6,
                )

        repeated_content = self.encode_image("PNG")
        repeated = [
            self.post_file(repeated_content)[1]
            for _ in range(3)
        ]
        self.assertTrue(
            all(item["prediction"] == repeated[0]["prediction"] for item in repeated)
        )
        self.assertTrue(
            all(
                item["class_probabilities"] == repeated[0]["class_probabilities"]
                for item in repeated
            )
        )
        self.assertEqual(self.detector_factory.call_count, 1)

    def test_http_rejects_empty_invalid_unsupported_and_oversized_uploads(self):
        status, response = self.post_file(b"")
        self.assertEqual(status, 400)
        self.assertEqual(response["detail"]["code"], "invalid_image")

        status, response = self.post_file(b"data", "text/plain", "data.txt")
        self.assertEqual(status, 415)
        self.assertEqual(response["detail"]["code"], "unsupported_media_type")

        status, response = self.post_file(
            self.encode_image("JPEG"),
            "image/png",
        )
        self.assertEqual(status, 415)
        self.assertEqual(response["detail"]["code"], "media_type_mismatch")

        status, response = self.post_file(
            b"GIF89a",
            "image/gif",
            "sample.gif",
        )
        self.assertEqual(status, 415)
        self.assertEqual(response["detail"]["code"], "unsupported_media_type")

        status, response = self.post_file(
            b"x" * (main.MAX_FILE_SIZE + 1),
        )
        self.assertEqual(status, 413)
        self.assertEqual(response["detail"]["code"], "upload_too_large")

        with mock.patch.object(main, "MAX_DECODED_PIXELS", 4):
            status, response = self.post_file(self.encode_image("PNG"))
        self.assertEqual(status, 413)
        self.assertEqual(response["detail"]["code"], "image_dimensions_exceeded")

    def test_http_keeps_full_prediction_for_no_face_and_yunet_failure(self):
        content = self.encode_image("PNG")
        with mock.patch(
            "backend.services.inference.detect_largest_face",
            return_value=FaceDetection(None, 0, None, None),
        ):
            status, no_face = self.post_file(content)
        self.assertEqual(status, 200)
        self.assertEqual(no_face["face_analysis"]["status"], "no_face")
        self.assertFalse(no_face["face_analysis"]["face_detected"])
        self.assertEqual(no_face["warning_codes"], ["no_face_detected"])
        self.assertIn(no_face["prediction"], {"fake", "real"})

        with mock.patch(
            "backend.services.inference.detect_largest_face",
            side_effect=FaceDetectionError("synthetic detector failure"),
        ):
            status, unavailable = self.post_file(content)
        self.assertEqual(status, 200)
        self.assertEqual(unavailable["status"], "partial")
        self.assertEqual(unavailable["face_analysis"]["status"], "unavailable")
        self.assertIsNone(unavailable["face_analysis"]["face_detected"])
        self.assertEqual(
            unavailable["warning_codes"],
            ["face_detection_unavailable"],
        )
        self.assertIn(unavailable["prediction"], {"fake", "real"})

    def test_http_selects_largest_face_from_multiple_detections(self):
        detections = np.zeros((2, 15), dtype=np.float32)
        detections[0, :4] = (5, 5, 20, 20)
        detections[1, :4] = (30, 20, 40, 35)
        face_detector = mock.Mock()
        face_detector.detect.return_value = (None, detections)

        with mock.patch(
            "backend.services.detector.cv2.FaceDetectorYN.create",
            return_value=face_detector,
        ):
            status, result = self.post_file(self.encode_image("PNG"))

        self.assertEqual(status, 200)
        self.assertEqual(result["face_detection"]["status"], "detected")
        self.assertEqual(result["face_detection"]["face_count"], 2)
        self.assertEqual(result["face_detection"]["face_index"], 1)
        self.assertEqual(result["face_detection"]["face_box"], [30, 20, 40, 35])
        self.assertIn(result["face_analysis"]["prediction"], {"fake", "real"})


if __name__ == "__main__":
    unittest.main()
