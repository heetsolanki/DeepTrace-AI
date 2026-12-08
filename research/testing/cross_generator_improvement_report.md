# Cross-generator evaluation and model recommendation

**Keep Experiment 9 as the default.** E9 missed both owner-confirmed Gemini exports on the full image. Cropping recovered both but reversed the correct prediction on the fully generated ChatGPT portrait. Three generated examples establish these failure cases. They are insufficient to estimate either generator's accuracy or select a different model. The image service is conditionally ready for an engineering video prototype.

Work started on clean `main` at `a1aca1a943dad33a065fbc3dadfb44ab6db5a7f3`. The verified working branch is `feature/cross-generator-improvement`. Changes are uncommitted.

## What E9 learned from

The multigenerator training manifest contains 3,000 FFHQ and 3,000 Wiki real examples, plus 1,500 each from StyleGAN, SD1.5 (DeepFakeFace), SD2.1 (Kaggle) and SDXL. Preparation sampled with seed 42, preserved prior DeepFakeFace partitions, selected one 768-pixel SD2.1 resolution variant per filename group, and shuffled the SDXL pool. E9 added eligible FF-C23 training frames from originals (873), Deepfakes (870), FaceShifter (873) and FaceSwap (874). It sampled by class and source and trained on full images and available tight face crops. Neither ChatGPT nor Gemini appears as a source in E9's supervised training manifests. [Data preparation](../prepare_multigenerator_data) · [E9 training](../train_experiment9.py)

Photographic collection, generator, resolution and framing vary together in these face-heavy sources. The view reversals support sensitivity to image context. They cannot identify which cue caused a particular error. Prior checks established runtime/E9 preprocessing parity on FF-C23. This investigation found no new evidence of an inference defect. [Preprocessing verification](image_finalization_20261208.md)

## Previously inspected manual diagnostics

Fresh CUDA inference used the pinned E9 checkpoint, the production dual-view service and the existing class decision. All 12 file hashes matched the historical diagnostic label records. The owner confirmed both Gemini exports, the fully generated ChatGPT portrait, the ChatGPT expression edit and its original. The generated PNGs contain corresponding Google or ChatGPT creation metadata. File-level owner confirmation establishes the workflow attribution here. Embedded metadata was inspected without independent certificate-chain verification. Seven other real labels come from the archived class-label audit and lack camera provenance. [Reviewed manifest](cross_generator/manual_manifest.csv) · [Historical labels](../experiment9_diagnostics/diagnostic_labels.csv)

| Diagnostic image | Ground truth | Full fake score | Crop fake score |
|---|---|---:|---:|
| Gemini export 4mhle… | Generated | 1.19% | 55.62% |
| Gemini export g1irr… | Generated | 10.21% | 94.95% |
| Realistic Portrait with Soft Indoor Bokeh | ChatGPT generated | 64.58% | 26.67% |
| test_face.jpg | Original photograph | 48.97% | 68.83% |
| Somber Portrait Against Red and White | ChatGPT expression edit of test_face.jpg | 52.69% | 65.25% |

Full-image fake recall was **0/2 for Gemini** and **1/1 for fully generated ChatGPT**. Crop recall was **2/2** and **0/1** respectively. For the original/edit pair, the full score crossed the boundary by a small margin. The crop labeled both fake and assigned the higher fake score to the original. The pair shares one evaluation group.

## Generated versus authentic

The manual comparison includes three fully generated images and eight real-labeled photographs. The expression edit is reported separately above. The development comparison reuses archived E9 predictions for 180 synthetic portraits and 260 real images from known sources. FF-C23 manipulations are outside this comparison.

| Pool and view | N | Accuracy | Balanced accuracy | Fake precision | Fake recall | Real recall | Fake F1 | ROC-AUC | False positives / negatives |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Manual full | 11 | 63.64% | 54.17% | 33.33% | 1/3 | 6/8 | 0.333 | 0.417 | 2 / 2 |
| Manual detected crops | 10 | 50.00% | 54.76% | 33.33% | 2/3 | 3/7 | 0.444 | 0.619 | 4 / 1 |
| Development full | 440 | 90.23% | 89.85% | 88.27% | 158/180 | 239/260 | 0.880 | 0.970 | 21 / 22 |
| Development detected crops | 434 | 80.41% | 79.95% | 75.27% | 137/177 | 212/257 | 0.763 | 0.895 | 45 / 40 |

Manual generated-versus-authentic face coverage was 10/11 with 6/10 view disagreements. Including the edit gives 11/12 coverage. Development coverage was 434/440 with 79/434 disagreements. Median full-image fake scores for generated and real examples were respectively 10.2% (n=3) and 43.7% (n=8) on the manual examples, and 92.3% (n=180) and 6.5% (n=260) on development. Per-view score distributions and confusion matrices include their denominators in the machine-readable results. [E9 results](cross_generator/e9_results.json)

| Known development source | Full correct / eligible | Crop correct / detected |
|---|---:|---:|
| SD1.5 | 42/50 | 25/48 |
| SD2.1 | 39/40 | 39/39 |
| SDXL | 37/40 | 36/40 |
| StyleGAN | 40/50 | 37/50 |
| FFHQ real | 116/130 | 107/130 |
| Wiki real | 123/130 | 105/127 |

The historical 600-image development sample, including FF-C23, had 82.50% full-image balanced accuracy. FF-C23 alone had 50.00% full and 73.75% crop video-grouped balanced accuracy across 160 groups. Development data contributed to checkpoint selection. All 12 manual examples had already been inspected. New diagnostic, training, validation and authorized untouched final-test intake each contains zero records.

## Improvement and decision

The API now returns `full_image_boundary_distance`, the absolute difference between the unrounded full-image fake softmax score and 0.5. A fake score of 0.5269 gives a distance of 0.0269 on a 0–0.5 scale. Existing fields report the predicted class, both raw per-view scores, face availability and agreement. The distance describes the model's score separation. The confidently wrong Gemini examples show why it cannot estimate reliability. Calibration and an abstention threshold require separate representative calibration data.

No target-source training pool or disjoint validation pool was available. **No model was trained and no superiority over E9 was established.** Collect owner-verified generated originals and matched authentic photographs across different subjects, prompts, scenes and export formats. Keep edits paired with their source photographs. If distinct training and validation groups become available, the smallest proposed experiment is one frozen-backbone E9 classifier-head fine-tune with class/source-balanced batches that retain legacy examples. Select on grouped validation across generators and real photos, track false positives and legacy/FF-C23 regressions, then compare once against E9 on separately authorized unseen groups. The manual set remains diagnostic.

The service can supply frame-level full and crop results to a video prototype. Source-independent authentication and clip-level decisions still require independent evaluations.

## Files and verification

- [backend/main.py](../../backend/main.py) adds the response field. [tests/test_image_api.py](../../tests/test_image_api.py) checks exact ties and small margins. [tests/test_image_api_http.py](../../tests/test_image_api_http.py) checks the serialized field on live uploads.
- [Evaluator](evaluate_cross_generator.py), [manifest template](cross_generator/manifest_template.csv), [manual manifest](cross_generator/manual_manifest.csv), [intake guide](cross_generator/README.md), [E9 results](cross_generator/e9_results.json) and this report provide the workflow and evidence. The ignored local `data/cross_generator/` directory contains the split folders and empty intake manifest.
- [Evaluator tests](../../tests/test_cross_generator.py) cover leakage, eligibility, file replacement, missing files, sealed partitions, source denominators and edit handling. The full suite passed **135/135**, including live JPEG/PNG/WebP, invalid uploads, CPU/CUDA inference, no-face behavior and probability consistency. An intermediate boundary test omitted an endpoint-populated field in its fixture. The corrected test uses the endpoint response.

Reproduce from the repository root with the existing environment.

```powershell
.\venv\Scripts\python.exe -m research.testing.evaluate_cross_generator --intake
.\venv\Scripts\python.exe -m unittest discover -s tests
```
