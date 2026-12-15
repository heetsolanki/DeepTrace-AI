# Phase 1B Baseline Video Evaluation (video_eval_e9_baseline)

Generated: 2026-12-13T04:39:18.302448+00:00

> **Scope Warning:** 145 of the 160 FF-C23 validation videos contributed frames to Experiment 9 checkpoint selection. This is an **overlapping development evaluation set**, not an independent generalization benchmark.

## Summary Counts

- Attempted / Completed / Failed: 160 / 160 / 0
- Decided / Inconclusive: 160 / 0 (Decision coverage: 100.00%, Inconclusive rate: 0.00%)
- End-to-end correct decisions (inconclusive counted as incorrect): 119/160 (74.38%)
- End-to-end effective recall (Fake / Real / Balanced): 76.67% / 67.50% / 72.08%

## Decided-Only Classification Metrics (n = 160 / 160)

- Accuracy: 74.38%
- Balanced Accuracy: 72.08%
- Macro-F1: 0.6931
- Fake (0) Precision / Recall / F1: 0.8762 / 0.7667 / 0.8178
- Real (1) Precision / Recall / F1: 0.4909 / 0.6750 / 0.5684
- ROC-AUC (Decided face score, n=160): 0.7562
- ROC-AUC (All usable face scores, n=160): 0.7562
- ROC-AUC (All full-image scores, n=160): 0.5155

Confusion Matrix (`rows = true [fake, real]`, `cols = pred [fake, real]`):

- True Fake: `[92, 28]`
- True Real: `[13, 27]`

## Per-Method Breakdown

| Method | Label | Completed | Decided | Inconclusive | Decided Recall (denom) | End-to-End Recall | Mean Face Score | Mean Full Score | Mean Face Coverage |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Deepfakes | fake | 40 | 40 | 0 | 90.00% (40) | 90.00% | 0.6149 | 0.5991 | 100.00% |
| FaceShifter | fake | 40 | 40 | 0 | 75.00% (40) | 75.00% | 0.5733 | 0.5952 | 100.00% |
| FaceSwap | fake | 40 | 40 | 0 | 65.00% (40) | 65.00% | 0.5511 | 0.5950 | 100.00% |
| original | real | 40 | 40 | 0 | 67.50% (40) | 67.50% | 0.4455 | 0.5884 | 100.00% |

## Coverage, Failures & Latency

- Mean frames requested / analyzed: 16.00 / 16.00
- Mean / Median face coverage: 100.00% / 100.00% (range 100.00%–100.00%)
- Partial decode rate: 0/160 (0.00%)
- Face detection unavailable videos: 0/160 (0.00%)
- Face inference failed videos: 0/160 (0.00%)
- Latency (ms/video, n=160): mean 1910.815, median 1418.365, p95 4632.316 (total 305.73 s)
