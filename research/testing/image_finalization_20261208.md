# Image inference finalization · 8 December 2026

**CONDITIONALLY READY for a video prototype.** Experiment 9's full-image scores barely distinguish FF-C23 originals from manipulations on the development sample (ROC-AUC 0.5075). The runtime delivered the same full-image tensors as E9 validation on all 160 FF-C23 frames. A separate file-decoding defect affected transparent inputs and is now covered by a regression test.

## Where the FF-C23 errors occur

Each row below contains 40 frames from 40 source/video groups. An error on an original is a false positive for fake. An error on a manipulated frame is a false negative. The last two columns count individual frames that changed correctness when switching from the full image to the crop. [Archived predictions](image_validation_20261206/predictions.csv)

| FF-C23 source | Full errors | Crop errors | Full wrong, crop correct | Full correct, crop wrong |
|---|---:|---:|---:|---:|
| Originals | 29 | 15 | 19 | 5 |
| Deepfakes | 11 | 4 | 8 | 1 |
| FaceShifter | 13 | 6 | 10 | 3 |
| FaceSwap | 9 | 8 | 5 | 4 |

E9 called 29/40 originals and 87/120 manipulations fake, exactly 72.5% in each class. The three-to-one sample mix gives 61.25% ordinary accuracy, while averaging the two class recalls gives 50%. Each video contributes one frame, so averaging probabilities within a video gives the same answer. The 160 groups span only 20 components. Original frames alone account for 29 of the 50 full-image false positives across the entire sample. Wiki contributes 7 false positives in 130 real images (94.6% real recall). [Baseline summary](image_validation_20261206/summary.json)

The crops retain more FF-C23 class information (ROC-AUC 0.7700). Both views had access to a detected face in all 160 frames and disagreed on 55. Multiple faces were detected on 14 frames. Even among the 37 originals with exactly one detected face, the full view recognized only 10 as real and the crop recognized 24. Choosing among multiple faces cannot explain that gap. Cropping also has a cost on other sources. On Wiki it corrected one full-image error and introduced 16. This evidence supports exposing both scores and their disagreement. [Archived predictions](image_validation_20261206/predictions.csv)

## What the input and checkpoint checks establish

- E9 validation used Pillow RGB, a direct 224×224 bilinear resize, conversion to tensor and ImageNet normalization. Random flips and color jitter apply only during training. On all 160 selected FF-C23 JPEGs, the runtime and E9 validation tensors matched element for element. The API also orients EXIF images and composites transparency onto white. In the earlier 60-image synthetic stress test, 16:9 letterboxing changed 15 full-image labels. Adding letterboxing would change the trained input geometry. [E9 transforms and loader](../train_experiment9.py) · [Robustness measurements](image_validation_20261206/robustness.csv)
- E9 built lossless crop caches using YuNet on the original frames. Runtime selects the largest valid clipped box by area, breaking ties by detector order, with no added margin (score 0.7, NMS 0.3). The API and OpenCV file decoder produced identical crop dimensions and RGB bytes on 160/160 frames. All 141 available E9 cache entries also matched byte for byte. For the other 19 frames, only the current decoder comparison was possible. E9's training loader filtered FF records using prior one-face and minimum 96-pixel crop metadata. The replay preserves the original development sample. [Training crop preparation](../train_experiment9.py) · [Runtime detector](../../backend/services/detector.py)
- The checkpoint and training code agree on fake = 0 and real = 1. The service validates the mapping, loads weights strictly, runs in evaluation mode and applies softmax over the two logits. The top-level API prediction uses the full view. Each view reports uncalibrated probabilities on a 0–1 scale. The historical grouping rule uses fake probability ≥ 0.5. Near-chance full-image ROC-AUC on FF-C23 also shows weak ordering across thresholds. [Inference service](../../backend/services/inference.py) · [Validation metrics](validate_image_backend.py)
- The FF weakness already appeared during E9 checkpoint selection. Across six epochs, FF full-image balanced accuracy ranged from 49.65% to 50.60%. Selected epoch 3 recorded 50.60% full and 70.71% crop, with 88.87% full on the older domain. Selection maximized the weaker FF view subject to an 85% older-domain full-image floor. The bounded replay reuses development data from the checkpoint-selection pool. It supplies no independent basis to replace E9, tune a threshold or combine views. [E9 history](../experiment9_history.csv) · [Selection rule](../train_experiment9.py)

The evidence localizes the weakness to the model's source- and view-dependent discrimination. Shared frame context, compression and face scale are plausible contributors. This sample cannot isolate their individual effects or establish identity- or source-independent accuracy.

## Files changed

| File | Purpose |
|---|---|
| [backend/services/inference.py](../../backend/services/inference.py) | Both path-based prediction methods now use the same Pillow orientation and white alpha compositing as uploads. Dual-view prediction uses one decoded image for both views. The previous OpenCV path could expose hidden colors beneath transparent pixels to YuNet. |
| [tests/test_inference_service.py](../../tests/test_inference_service.py) | Checks the pixels delivered to YuNet by the upload service and both file methods on the same transparent PNG. Updated existing path tests to mock detection at the in-memory boundary. |
| [research/testing/verify_image_finalization.py](verify_image_finalization.py) | Read-only replay of the saved sample, including FF tensor and crop comparisons, per-record label and score differences, and warmed latency measurements. |
| [research/testing/image_finalization_20261208.md](image_finalization_20261208.md) | Records the diagnosis, verification and video handoff. |

## Verification

The new regression failed against the original path decoder and passed with the fix. All **49/49** image validation, API, inference and live HTTP tests passed, including CPU and CUDA inference. The HTTP suite started the FastAPI app with its real model and posted JPEG, PNG and WebP files to `/predict/image`.

The replay verified the baseline manifest and checkpoint SHA-256 hashes and reproduced the same 600 record IDs in order. It used the original eligibility rules, seed 42, source quotas and 300/300 class balance. Every paired full-image and face fake probability matched exactly. There were six no-face results and zero inference failures. [Original run](image_validation_20261206/report.md) · [Replay code](verify_image_finalization.py)

| Measurement | Dec 6 baseline | Dec 8 replay |
|---|---:|---:|
| Overall full balanced accuracy | 82.50% | 82.50% |
| Overall full fake / real recall | 81.67% / 83.33% | 81.67% / 83.33% |
| Detected-crop balanced accuracy | 80.13% | 80.13% |
| Detected-crop fake / real recall | 80.47% / 79.80% | 80.47% / 79.80% |
| FF-C23 video-grouped balanced accuracy, full / crop | 50.00% / 73.75% | 50.00% / 73.75% |
| FF-C23 original real recall, full / crop | 27.50% / 62.50% | 27.50% / 62.50% |
| Face coverage | 594/600 | 594/600 |
| Disagreements on detected faces | 134/594 | 134/594 |
| CPU full + face mean | 124.96 ms | 105.52 ms |
| CUDA full + face mean | 49.00 ms | 47.20 ms |
| Local HTTP mean / p95 | 65.23 / 76.54 ms | 69.39 / 83.05 ms |

Timing used four Torch CPU threads, three warm-ups and ten timed calls per measurement. In-process measurements used the first ten saved frames. HTTP reused the first frame, with ten HTTP 200 responses and stable predictions. The code change affects file callers. The timing differences on the API path measure run-to-run variation and provide no evidence of a speedup.

Run from the repository root with the existing environment.

```powershell
.\venv\Scripts\python.exe -m unittest tests.test_image_validation_harness tests.test_image_api tests.test_inference_service tests.test_image_api_http
.\venv\Scripts\python.exe -m research.testing.verify_image_finalization
```

## Video handoff

Start with one bounded frame sampler per clip. Decode timestamped frames, convert decoder BGR to RGB as needed, and reuse one loaded detector's `predict_image_views` method. Return timestamped full and optional crop probabilities, detection status, coverage and disagreement. If a clip summary is needed, average each view separately over its available frames and include its denominator. Treat that summary as descriptive until video-level evaluation on independent material supports a decision rule. The current one-frame-per-video replay measures neither temporal consistency nor clip-level detection performance.
