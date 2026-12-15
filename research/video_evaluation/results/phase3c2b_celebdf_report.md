# Phase 3C-2B One-Time Celeb-DF v2 Cross-Domain Evaluation (video_eval_e9_celebdf_v2_v1_20261213T161911Z_8024083c)

Generated: 2026-12-13T16:26:11.773385+00:00

> **Grouping & Independence Note:** Target-subject clustering ('celeb:idX' for Celeb-real + Celeb-synthesis, 'yt:<stem>' for YouTube-real) accounts for same-target-celebrity swap dependency, but does NOT guarantee full statistical independence from shared swapped source identities (source_subject_id) or from potential celebrity overlap with IMDb-Wiki still portraits in Experiment 9 training.

## 1. Frozen Checksums & Provenance

- **Run ID:** `video_eval_e9_celebdf_v2_v1_20261213T161911Z_8024083c`
- **Protocol (`video_eval_e9_celebdf_v2_v1`):** `8225686cdd500648c4cd6cd0ab8730e1bd4d8b350de4e5d94d3fb8987312c8ec`
- **Manifest (`518` videos, `124` target clusters):** `d8f6298b530e4c614ebd01768a6d6a476d7c3808b4709af908e3188a32e4c0bb`
- **Experiment 9 Checkpoint:** `ad7a3d5644c591b0627c386f6110749db8e9c7f8288796247cc8698307039106`
- **YuNet ONNX:** `8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4`
- **Acquisition Inventory:** `d13595260e3d4321041535164fe7810c69ec0535c4360724c6b3bd16a5e3e1e1`
- **FF-C23 Sealed Results Immutable:** `True`

## 2. Classification Metrics

- Attempted / Completed / Failed: 518 / 518 / 0
- Decided / Inconclusive: 518 / 0 (Decision coverage: 100.00%, Inconclusive rate: 0.00%)
- **Decided Accuracy (`n = 518 / 518`):** 64.67% (95% CI: 59.22%–69.15%)
- **Decided Balanced Accuracy:** 55.56% (95% CI: 52.26%–59.05%)
- **Macro-F1:** 0.5491 (95% CI: 0.5056–0.5880)
- Fake (`0`) Precision / Recall / F1: 0.6874 / 0.8471 / 0.7589
- Real (`1`) Precision / Recall / F1: 0.4747 / 0.2640 / 0.3394
- **ROC-AUC (Decided face score, `n=518`):** 0.5811 (95% CI: 0.5263–0.6402)
- **ROC-AUC (All usable face scores, `n=518`):** 0.5811
- **ROC-AUC (Diagnostic full-image, `n=518`):** 0.4570
- **End-to-end correct-decision rate (`n=518`):** 335/518 (64.67%)

Confusion Matrix (`rows = true [fake, real]`, `cols = pred [fake, real, inconclusive]`):

- Decided 2x2: Fake `[288, 52]`, Real `[131, 47]`
- Complete 2x3 (including Inconclusive): Fake `[288, 52, 0]`, Real `[131, 47, 0]`

## 3. Per-Subset Performance

| Subset | Label | Completed | Decided | Inconclusive | Decided Recall (denom) | End-to-End Recall | Mean Face Score | Mean Full Score | Mean Face Coverage |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Celeb-real | real | 108 | 108 | 0 | 28.70% (108) | 28.70% | 0.5654 | 0.4277 | 99.83% |
| Celeb-synthesis | fake | 340 | 340 | 0 | 84.71% (340) | 84.71% | 0.6074 | 0.4192 | 100.00% |
| YouTube-real | real | 70 | 70 | 0 | 22.86% (70) | 22.86% | 0.5718 | 0.4946 | 100.00% |

## 4. FF-C23 Sealed Test vs Celeb-DF v2

| Metric | FF-C23 Sealed Test (n=240) | Celeb-DF v2 (n=518) | Delta (Celeb-DF - FF-C23) |
|---|---:|---:|---:|
| decision_coverage | 0.9958 | 1.0000 | +0.0042 |
| decided_balanced_accuracy | 0.6739 | 0.5556 | -0.1184 |
| decided_accuracy | 0.6444 | 0.6467 | +0.0024 |
| decided_fake_recall | 0.6145 | 0.8471 | +0.2325 |
| decided_real_recall | 0.7333 | 0.2640 | -0.4693 |
| macro_f1 | 0.6150 | 0.5491 | -0.0659 |
| roc_auc_decided | 0.7270 | 0.5811 | -0.1459 |
| roc_auc_full_image | 0.5165 | 0.4570 | -0.0595 |
| end_to_end_correct_rate | 0.6417 | 0.6467 | +0.0051 |

## 5. Pre-Registered Acceptance Criteria

- **Mandatory Functional Passed:** `True`
- **Cross-Domain Transfer Viable Passed:** `False`

| Category | Criterion | Target | Actual | Result |
|---|---|---|---|---|
| Mandatory | completion_rate | >= 1.00 | 1.0 | PASS |
| Mandatory | leakage_violations | <= 0 | 0 | PASS |
| Mandatory | decision_coverage | >= 0.90 | 1.0 | PASS |
| Mandatory | mean_latency_ms | <= 3000.0 ms | 781.745 | PASS |
| Mandatory | p95_latency_ms | <= 6500.0 ms | 1111.616 | PASS |
| Mandatory | probability_type | uncalibrated_softmax | uncalibrated_softmax | PASS |
| Mandatory | ff_c23_sealed_results_immutable | True | True | PASS |
| Transfer | roc_auc_decided_viable | >= 0.65 | 0.5811054196959683 | FAIL |
| Transfer | roc_auc_decided_strong | >= 0.70 | 0.5811054196959683 | FAIL |
| Transfer | decided_balanced_accuracy_viable | >= 0.60 | 0.5555518836748182 | FAIL |
| Transfer | decided_balanced_accuracy_strong | >= 0.65 | 0.5555518836748182 | FAIL |
| Transfer | decided_fake_recall | >= 0.55 | 0.8470588235294118 | PASS |
| Transfer | decided_real_recall | >= 0.55 | 0.2640449438202247 | FAIL |
| Transfer | per_subset_recall_floor | >= 0.45 (all subsets) | 0.22857142857142856 | FAIL |

## 6. Latency & Reliability

- Mean / Median / p95 Latency (ms): 781.745 / 679.144 / 1111.616 (total 404.944 s)
- Partial decode videos: 0/518
- Face detection unavailable / inference failed videos: 0 / 0
