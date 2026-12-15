# Phase 2A Offline Aggregation & Threshold Experiment Report

Generated: 2026-12-13T04:52:13.822177+00:00

> **Disclaimer:** Evaluated on 160 FF-C23 development validation videos (145 overlapped E9 checkpoint selection). Multiple-comparison risk applies across all exploratory threshold and aggregation configurations; do not treat dev-optimized thresholds as generalization. Total configurations evaluated: **178**.

## 1. Aggregation Methods at Fixed `0.50` Threshold (`n = 160`)

| Method | BAcc (95% Comp Bootstrap CI) | Delta BAcc CI | Acc | Fake Recall | Real Recall | Macro-F1 | ROC-AUC | Flips (Imp/Reg) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| mean_logit | 72.08% (65.83%–78.33%) | +0.0000 (+0.0000..+0.0000) | 74.38% | 76.67% | 67.50% | 0.6931 | 0.7567 | 0 (+0/-0) |
| mean | 72.08% (65.83%–78.33%) | +0.0000 (+0.0000..+0.0000) | 74.38% | 76.67% | 67.50% | 0.6931 | 0.7562 | 0 (+0/-0) |
| trimmed_mean | 70.83% (64.17%–77.08%) | -0.0125 (-0.0458..+0.0167) | 73.75% | 76.67% | 65.00% | 0.6837 | 0.7569 | 5 (+2/-3) |
| median | 69.58% (62.08%–76.25%) | -0.0250 (-0.0667..+0.0083) | 73.12% | 76.67% | 62.50% | 0.6741 | 0.7565 | 6 (+2/-4) |
| top_50pct_mean | 68.33% (60.00%–76.68%) | -0.0375 (-0.1043..+0.0292) | 78.75% | 89.17% | 47.50% | 0.6953 | 0.7592 | 23 (+15/-8) |
| top_4_mean | 60.42% (54.17%–67.08%) | -0.1167 (-0.1875..-0.0458) | 75.62% | 90.83% | 30.00% | 0.6146 | 0.7617 | 32 (+17/-15) |
| top_25pct_mean | 60.42% (54.17%–67.08%) | -0.1167 (-0.1875..-0.0458) | 75.62% | 90.83% | 30.00% | 0.6146 | 0.7617 | 32 (+17/-15) |
| top_2_mean | 58.33% (52.50%–65.00%) | -0.1375 (-0.2167..-0.0583) | 75.00% | 91.67% | 25.00% | 0.5897 | 0.7638 | 35 (+18/-17) |
| top_3_mean | 57.92% (52.49%–64.58%) | -0.1417 (-0.2208..-0.0625) | 74.38% | 90.83% | 25.00% | 0.5848 | 0.7658 | 34 (+17/-17) |
| max | 56.25% (51.67%–62.08%) | -0.1583 (-0.2333..-0.0875) | 74.38% | 92.50% | 20.00% | 0.5624 | 0.7542 | 38 (+19/-19) |

## 2. Top Exploratory Threshold Configurations (High Multiple-Comparison Risk)

| Method | Threshold | BAcc | Acc | Fake Recall | Real Recall | Macro-F1 | Flips (+ / -) |
|---|---:|---:|---:|---:|---:|---:|---:|
| top_4_mean | 0.600 | 72.92% | 76.88% | 80.83% | 65.00% | 0.7120 | 18 (+11/-7) |
| top_25pct_mean | 0.600 | 72.92% | 76.88% | 80.83% | 65.00% | 0.7120 | 18 (+11/-7) |
| top_3_mean | 0.625 | 72.50% | 75.00% | 77.50% | 67.50% | 0.6987 | 15 (+8/-7) |
| top_4_mean | 0.625 | 72.50% | 73.75% | 75.00% | 70.00% | 0.6911 | 13 (+6/-7) |
| top_25pct_mean | 0.625 | 72.50% | 73.75% | 75.00% | 70.00% | 0.6911 | 13 (+6/-7) |

## 3. Face Coverage Sensitivity

All 160 FF-C23 validation videos achieved 100% face coverage (16/16 frames); coverage thresholds 0.125, 0.25, 0.375, and 0.50 produce identical outcomes.

## 4. Exploratory Face + Full-Frame Fusion (`threshold = 0.50`)

| Face Weight | Full Weight | BAcc | Fake Recall | Real Recall | Improves Both? | Flips |
|---:|---:|---:|---:|---:|---|---:|
| 0.9 | 0.1 | 69.58% | 79.17% | 60.00% | False | 6 |
| 0.8 | 0.2 | 70.00% | 82.50% | 57.50% | False | 13 |
| 0.7 | 0.3 | 70.42% | 85.83% | 55.00% | False | 18 |
| 0.5 | 0.5 | 64.17% | 85.83% | 42.50% | False | 33 |
