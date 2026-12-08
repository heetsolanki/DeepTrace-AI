# DeepTrace AI image detection validation

Generated: 2026-12-06T12:05:16.558126+00:00

## Assessment

**CONDITIONALLY READY** for an engineering video prototype only. 
This evaluation uses development-validation data previously used for 
Experiment 9 checkpoint selection; it is not independent test evidence.
Do not present these metrics as generalization performance.

## Scope and sample

- Dataset: `data/dataset_v4_draft/manifest.csv` (development-validation only).
- Manifest SHA256: `f58bfbbf47c34dc754417f019851865c40315db34264b73a52ef8749807bba90`.
- Source pool rows: 2407.
- Exclusions: {'manifest_exclusion': 1, 'previous_e9_training_overlap': 7, 'unsupported_image_format:GIF': 1, 'unsupported_image_format:MPO': 1}.
- Evaluation sample: 600 balanced images; seed 42.
- Label counts: {'fake': 300, 'real': 300}.
- Per-source quotas: {'ff_c23_deepfakes': 40, 'ff_c23_faceshifter': 40, 'ff_c23_faceswap': 40, 'ff_c23_original': 40, 'ffhq': 130, 'sd15_dff': 50, 'sd21_kaggle': 40, 'sdxl_hf': 40, 'stylegan': 50, 'wiki': 130}.
- FF-C23 sample: 160 video IDs, 20 components; at most one frame per video was selected.
- No dataset images were copied or saved by this evaluation.

## Model and threshold

- Checkpoint: `models/efficientnet_b0_experiment9_best.pth`.
- Checkpoint SHA256: `ad7a3d5644c591b0627c386f6110749db8e9c7f8288796247cc8698307039106`.
- Class mapping: `{'fake': 0, 'real': 1}`.
- Decision threshold: fake probability >= 0.5.
- Softmax probabilities are uncalibrated.

## Preprocessing comparison

- E9 validation used RGB full images and current YuNet face crops, resized directly to 224x224 with ImageNet normalization.
- Runtime uses the same resize/normalization and full-image plus largest-face views for ordinary opaque images.
- Runtime additionally applies EXIF orientation and composites transparent pixels on white; E9's dataset loader used `convert('RGB')` without those operations. This is a limited edge-format mismatch.
- Training-only random horizontal flips and mild color jitter were absent from validation and are not applied at inference.

## Functional/API tests

- Result: 48/48 passed; 0 failed.
- Command: `.\venv\Scripts\python.exe -m unittest tests.test_image_validation_harness tests.test_image_api tests.test_inference_service tests.test_image_api_http`.
- Coverage includes real HTTP uploads for JPEG, PNG, WebP; response probabilities/schema; repeated requests; invalid, empty, unsupported, mismatched and oversized uploads; pixel limits; no/multiple faces; YuNet failure; EXIF orientation; transparency; and model initialization errors.

## Detection metrics

| View | N | Accuracy | Balanced accuracy | Fake precision | Fake recall | Real recall | Fake ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|
| Full image | 600 | 0.825 | 0.825 | 0.831 | 0.817 | 0.833 | 0.922 |
| Detected face crops only | 594 | 0.801 | 0.801 | 0.799 | 0.805 | 0.798 | 0.879 |

Full-image confusion matrix (actual/predicted, labels fake then real): `[[245, 55], [50, 250]]`.
Face-crop confusion matrix: `[[239, 58], [60, 237]]`.
Face detections: 594/600 (99.0%); face crop metric denominator 594.
Full/face disagreements: 134/594 comparable images.

Per-source full-image accuracy and the supported class recall (each source contains only one label; balanced accuracy is therefore not defined):

| Source | N | Accuracy | Supported class recall | Balanced accuracy |
|---|---:|---:|---:|---:|
| ff_c23_deepfakes | 40 | 0.725 | fake recall 0.725 | n/a |
| ff_c23_faceshifter | 40 | 0.675 | fake recall 0.675 | n/a |
| ff_c23_faceswap | 40 | 0.775 | fake recall 0.775 | n/a |
| ff_c23_original | 40 | 0.275 | real recall 0.275 | n/a |
| ffhq | 130 | 0.892 | real recall 0.892 | n/a |
| sd15_dff | 50 | 0.840 | fake recall 0.840 | n/a |
| sd21_kaggle | 40 | 0.975 | fake recall 0.975 | n/a |
| sdxl_hf | 40 | 0.925 | fake recall 0.925 | n/a |
| stylegan | 50 | 0.800 | fake recall 0.800 | n/a |
| wiki | 130 | 0.946 | real recall 0.946 | n/a |

FF-C23 full-image video-grouped balanced accuracy: 0.500 across 160 source/video groups; at most one frame per video was sampled.
FF-C23 component grouping is by `(source, component_id)`: 80 groups; this does not establish source or identity independence.

## Performance and robustness

- Active device: `cuda`.
- Total local API latency: mean 65.232 ms, p95 76.542 ms (10 measured requests after warm-up).
- CPU full-image mean 26.922 ms; CPU full+face mean 124.964 ms.
- CUDA full-image mean 14.367 ms; CUDA full+face mean 48.996 ms.
- YuNet mean 21.050 ms; preprocessing mean 2.548 ms.
- GPU peak allocated memory: 34.187 MiB.
- Across six synthetic transformations of 60 images, full-image prediction stability ranged from 75.0% to 96.7%. Aspect-ratio letterboxing caused the largest measured changes; synthetic variants are not natural-distribution evidence.
- Transformation results are in `robustness.csv`; these are synthetic stress tests, not samples from the natural data distribution.

## Limitations and recommendation

- The selected records are from development validation and were used for E9 checkpoint/model selection; this cannot establish independent generalization.
- Seven development-validation paths overlapping Experiment 9's training manifest were excluded. Cross-path exact-content overlap against every legacy training output was not independently rehashed.
- Dataset v4 is a draft. Perceptual-review dispositions are unresolved; identity-disjoint and source-disjoint evaluation are not established.
- FF-C23 has correlated frame/component structure. Results are reported by video and component as well as by image; no temporal alignment is claimed.
- Face-crop metrics are conditional on successful detection; the coverage denominator remains the full sample.
- Proceed to video only as a bounded engineering prototype, keeping classification claims gated on a separately authorized, untouched final evaluation.
