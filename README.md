# DeepTrace-AI

DeepTrace AI is a college project for deepfake image detection.

## Image inference API

The FastAPI application exposes `POST /predict/image` with a multipart
`file` field. It accepts JPEG, PNG, and WebP images up to 10 MiB and 20 million
decoded pixels. The endpoint applies EXIF orientation, converts to RGB, and
composites transparent pixels onto white.

By default, inference uses
`models/efficientnet_b0_experiment9_best.pth`. Set `DEEPTRACE_MODEL_PATH` before
starting the application to select another compatible checkpoint. The response
includes separate full-image and largest-valid-YuNet-face predictions; a
missing face leaves the full-image prediction available and is reported in
`warning_codes`. The top-level label and confidence refer to the full-image
view; the face result is reported separately. Softmax values are uncalibrated
probabilities, not calibrated confidence estimates. Face-analysis failures
are returned as explicit partial results with warning codes.
