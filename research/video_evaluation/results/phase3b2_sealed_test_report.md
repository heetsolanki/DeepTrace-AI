# Phase 3B-2 One-Time Frozen FF-C23 Test Evaluation (video_eval_e9_sealed_test_v1_20261213T140718Z_f18aba91)

Generated: 2026-12-13T14:17:36.075451+00:00

> **Governance Notice:** The Phase 1B development set (160 videos) overlaps Experiment 9 checkpoint selection (145/160 videos contributed 702 frames), whereas the Phase 3B-2 test subset (240 videos across 30 components) uses held-out FF-C23 components disjoint from train/val. Component-disjointness does NOT establish subject-disjoint generalization because FF-C23 metadata lacks actor identity IDs.

## 1. Frozen Checksums & Run Metadata

- **Run ID:** `video_eval_e9_sealed_test_v1_20261213T140718Z_f18aba91`
- **Protocol (`video_eval_e9_sealed_test_v1`):** `4d3a77b548bf2971461df7b07c4b690a2adfba58a4c69b5afae96c5a8acd5a02`
- **Manifest (`240` videos, `30` components):** `64715a6be78f6ac13a2eb13964be41c9accd0e2cb722af2828d4315194b12651`
- **Experiment 9 Checkpoint:** `ad7a3d5644c591b0627c386f6110749db8e9c7f8288796247cc8698307039106`
- **YuNet ONNX:** `8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4`
- **Acquisition Inventory:** `3d84df6d51ebd1fc8f075c4a6311bdf581b7f42092a23f14050b31ed911a861c`

## 2. Primary Sealed Test Metrics

- Attempted / Completed / Failed: 240 / 240 / 0
- Decided / Inconclusive: 239 / 1 (Decision coverage: 99.58%, Inconclusive rate: 0.42%)
- **Decided Accuracy (`n = 239 / 240`):** 64.44% (95% CI: 57.98%–70.59%)
- **Decided Balanced Accuracy:** 67.39% (95% CI: 62.78%–72.14%)
- **Macro-F1:** 0.6150 (95% CI: 0.5626–0.6682)
- Fake (`0`) Precision / Recall / F1: 0.8730 / 0.6145 / 0.7213
- Real (`1`) Precision / Recall / F1: 0.3894 / 0.7333 / 0.5087
- **ROC-AUC (Decided face score, `n=239`):** 0.7270 (95% CI: 0.6878–0.7750)
- **ROC-AUC (All usable face scores, `n=240`):** 0.7261
- **ROC-AUC (Diagnostic full-image, `n=240`):** 0.5165
- **End-to-end correct-decision rate:** 154/240 (64.17%)

Confusion Matrix (`rows = true [fake, real]`, `cols = pred [fake, real]`):

- True Fake: `[110, 69]`
- True Real: `[16, 44]`

## 3. Per-Method Recall

| Method | Label | Completed | Decided | Inconclusive | Decided Recall (denom) | End-to-End Recall | Mean Face Score | Mean Full Score | Mean Face Coverage |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Deepfakes | fake | 60 | 60 | 0 | 65.00% (60) | 65.00% | 0.5678 | 0.4811 | 99.17% |
| FaceShifter | fake | 60 | 59 | 1 | 69.49% (59) | 68.33% | 0.5469 | 0.4724 | 98.65% |
| FaceSwap | fake | 60 | 60 | 0 | 50.00% (60) | 50.00% | 0.5055 | 0.4710 | 99.79% |
| original | real | 60 | 60 | 0 | 73.33% (60) | 73.33% | 0.4219 | 0.4671 | 99.90% |

## 4. Development Baseline (Phase 1B) vs Sealed Test (Phase 3B-2)

| Metric | Dev Baseline (n=160, overlapping) | Sealed Test (n=240, held-out components) | Delta (Test - Dev) |
|---|---:|---:|---:|
| decided_balanced_accuracy | 0.7208 | 0.6739 | -0.0469 |
| decided_fake_recall | 0.7667 | 0.6145 | -0.1521 |
| decided_real_recall | 0.6750 | 0.7333 | +0.0583 |
| roc_auc_decided | 0.7562 | 0.7270 | -0.0292 |
| decided_accuracy | 0.7438 | 0.6444 | -0.0994 |
| macro_f1 | 0.6931 | 0.6150 | -0.0781 |

## 5. Pre-Registered Acceptance Criteria

- **Mandatory Functional Passed:** `True`
- **Aspirational Classification (Min) Passed:** `False`

| Category | Criterion | Target | Actual | Result |
|---|---|---|---|---|
| Mandatory | completion_rate | >= 1.00 | 1.0 | PASS |
| Mandatory | leakage_violations | <= 0 | 0 | PASS |
| Mandatory | decision_coverage | >= 0.90 | 0.9958333333333333 | PASS |
| Mandatory | mean_latency_ms | <= 3000.0 ms | 2513.564 | PASS |
| Mandatory | p95_latency_ms | <= 6500.0 ms | 5367.689 | PASS |
| Mandatory | probability_type | uncalibrated_softmax | uncalibrated_softmax | PASS |
| Aspirational | decided_balanced_accuracy_min | >= 0.68 | 0.6739292364990689 | FAIL |
| Aspirational | decided_balanced_accuracy_strong | >= 0.72 | 0.6739292364990689 | FAIL |
| Aspirational | decided_fake_recall | >= 0.70 | 0.6145251396648045 | FAIL |
| Aspirational | decided_real_recall | >= 0.65 | 0.7333333333333333 | PASS |
| Aspirational | roc_auc_decided | >= 0.72 | 0.7270018621973929 | PASS |
| Aspirational | per_method_recall_floor | >= 0.50 (all methods) | 0.5 | PASS |

## 6. Latency & Reliability

- Mean / Median / p95 Latency (ms): 2513.564 / 2110.162 / 5367.689 (total 603.255 s)
- Partial decode videos: 0/240
- Face detection unavailable / inference failed videos: 0 / 0
