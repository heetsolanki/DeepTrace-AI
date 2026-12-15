# Phase 2A Video Error Analysis (FF-C23 Development Validation)

Generated: 2026-12-13T04:52:13.822177+00:00

> **Scope Warning:** Results reflect 160 overlapping FF-C23 development videos, not unseen generalization.

## 1. Baseline Misclassifications (`mean @ 0.50`)

- **False positives (real `original` flagged as fake):** 13 / 40 (`32.50%`)
- **False negatives (fake flagged as real):** 28 / 120 (`23.33%`): {'Deepfakes': 4, 'FaceShifter': 10, 'FaceSwap': 14}
- **FaceSwap false negatives:** 14 / 40 (`35.00%`)
- **Borderline videos (`mean_face_score` in `[0.45, 0.55]`):** 38 ({0: 27, 1: 11})
- **Borderline videos (`mean_face_score` in `[0.40, 0.60]`):** 67 ({0: 47, 1: 20})
- **Videos whose verdict flips across the 10 aggregators at `0.50`:** 41 / 160

## 2. Separability vs Thresholding Diagnosis

- **Face-crop score ROC-AUC:** 0.7562 (fake mean `0.5798`, median `0.5987`; real mean `0.4455`, median `0.4488`)
- **Full-image score summary:** fake mean `0.5964`, real mean `0.5884` (overlapping distributions near `0.59`)

### Per-Method Face Score Distribution

| Method | N | Mean | Std | Q1 | Median | Q3 |
|---|---:|---:|---:|---:|---:|---:|
| Deepfakes | 40 | 0.6149 | 0.1384 | 0.5355 | 0.6343 | 0.7006 |
| FaceShifter | 40 | 0.5733 | 0.1235 | 0.5045 | 0.6008 | 0.6450 |
| FaceSwap | 40 | 0.5511 | 0.1401 | 0.4732 | 0.5727 | 0.6248 |
| original | 40 | 0.4455 | 0.1442 | 0.3392 | 0.4488 | 0.5402 |

## 3. False Positive Originals (`n = 13`)

| Video ID | Component | Mean Face | Median Face | Max Face | Face Std | Frac >= 0.50 | Mean Full |
|---|---|---:|---:|---:|---:|---:|---:|
| original/337.mp4 | 337_522 | 0.7365 | 0.7523 | 0.8122 | 0.0747 | 1.00 | 0.3383 |
| original/131.mp4 | 131_518 | 0.6918 | 0.7023 | 0.7590 | 0.0453 | 1.00 | 0.6260 |
| original/627.mp4 | 627_658 | 0.6589 | 0.6572 | 0.8048 | 0.0983 | 0.94 | 0.5430 |
| original/630.mp4 | 623_630 | 0.6514 | 0.6471 | 0.7578 | 0.0502 | 1.00 | 0.5716 |
| original/215.mp4 | 208_215 | 0.6427 | 0.6497 | 0.7471 | 0.0711 | 0.94 | 0.7260 |
| original/208.mp4 | 208_215 | 0.6262 | 0.6247 | 0.7509 | 0.0768 | 1.00 | 0.6922 |
| original/518.mp4 | 131_518 | 0.5990 | 0.6011 | 0.7206 | 0.0790 | 0.88 | 0.4724 |
| original/658.mp4 | 627_658 | 0.5720 | 0.5811 | 0.6348 | 0.0562 | 0.94 | 0.3394 |
| original/881.mp4 | 856_881 | 0.5561 | 0.5581 | 0.6732 | 0.0718 | 0.88 | 0.5600 |
| original/061.mp4 | 061_080 | 0.5479 | 0.5381 | 0.6583 | 0.0553 | 0.94 | 0.7352 |
| original/597.mp4 | 595_597 | 0.5376 | 0.5365 | 0.7497 | 0.0950 | 0.62 | 0.6600 |
| original/595.mp4 | 595_597 | 0.5306 | 0.5239 | 0.7483 | 0.1252 | 0.56 | 0.5117 |
| original/681.mp4 | 681_711 | 0.5039 | 0.5085 | 0.6178 | 0.0561 | 0.56 | 0.4718 |

## 4. Lowest-Scoring Fake False Negatives (`FaceSwap` & Others)

| Video ID | Method | Mean Face | Median Face | Max Face | Face Std | Frac >= 0.50 | Mean Full |
|---|---|---:|---:|---:|---:|---:|---:|
| FaceSwap/592_500.mp4 | FaceSwap | 0.1827 | 0.1609 | 0.3289 | 0.0633 | 0.00 | 0.1733 |
| Deepfakes/592_500.mp4 | Deepfakes | 0.1835 | 0.1842 | 0.3075 | 0.0650 | 0.00 | 0.1637 |
| FaceShifter/592_500.mp4 | FaceShifter | 0.2147 | 0.2186 | 0.3626 | 0.0706 | 0.00 | 0.2162 |
| FaceSwap/339_392.mp4 | FaceSwap | 0.2524 | 0.2426 | 0.4302 | 0.0751 | 0.00 | 0.4374 |
| Deepfakes/339_392.mp4 | Deepfakes | 0.2542 | 0.2500 | 0.3526 | 0.0451 | 0.00 | 0.4563 |
| FaceSwap/928_160.mp4 | FaceSwap | 0.2941 | 0.3163 | 0.5143 | 0.1290 | 0.06 | 0.4904 |
| FaceShifter/160_928.mp4 | FaceShifter | 0.3122 | 0.3086 | 0.4058 | 0.0546 | 0.00 | 0.6986 |
| FaceShifter/303_309.mp4 | FaceShifter | 0.3479 | 0.3252 | 0.5113 | 0.0814 | 0.12 | 0.5304 |
| FaceSwap/466_428.mp4 | FaceSwap | 0.3721 | 0.3837 | 0.4861 | 0.0889 | 0.00 | 0.8034 |
| FaceShifter/500_592.mp4 | FaceShifter | 0.3746 | 0.3828 | 0.4884 | 0.0813 | 0.00 | 0.5543 |
| FaceSwap/500_592.mp4 | FaceSwap | 0.3782 | 0.4089 | 0.5805 | 0.1190 | 0.06 | 0.5859 |
| FaceSwap/190_176.mp4 | FaceSwap | 0.3785 | 0.3786 | 0.6310 | 0.1267 | 0.12 | 0.6710 |
| FaceShifter/176_190.mp4 | FaceShifter | 0.3843 | 0.3928 | 0.4952 | 0.0551 | 0.00 | 0.4075 |
| Deepfakes/633_529.mp4 | Deepfakes | 0.4104 | 0.4344 | 0.6085 | 0.1454 | 0.25 | 0.4785 |
| FaceSwap/428_466.mp4 | FaceSwap | 0.4222 | 0.4118 | 0.7846 | 0.1477 | 0.31 | 0.8916 |
| FaceShifter/339_392.mp4 | FaceShifter | 0.4460 | 0.4359 | 0.6073 | 0.0752 | 0.25 | 0.6442 |
| FaceSwap/633_529.mp4 | FaceSwap | 0.4521 | 0.4382 | 0.7188 | 0.1142 | 0.31 | 0.5935 |
| Deepfakes/500_592.mp4 | Deepfakes | 0.4552 | 0.4527 | 0.6943 | 0.1220 | 0.31 | 0.6026 |
| FaceSwap/043_110.mp4 | FaceSwap | 0.4632 | 0.4579 | 0.6914 | 0.1180 | 0.25 | 0.7421 |
| FaceShifter/828_830.mp4 | FaceShifter | 0.4646 | 0.4338 | 0.5982 | 0.0769 | 0.31 | 0.6740 |
| FaceSwap/160_928.mp4 | FaceSwap | 0.4666 | 0.4937 | 0.5562 | 0.0739 | 0.44 | 0.6295 |
| FaceSwap/176_190.mp4 | FaceSwap | 0.4754 | 0.4385 | 0.7525 | 0.1193 | 0.31 | 0.5035 |
| FaceShifter/633_529.mp4 | FaceShifter | 0.4763 | 0.4691 | 0.7649 | 0.1561 | 0.38 | 0.5747 |
| FaceSwap/746_571.mp4 | FaceSwap | 0.4934 | 0.4990 | 0.6681 | 0.1020 | 0.50 | 0.5446 |
| FaceShifter/110_043.mp4 | FaceShifter | 0.4942 | 0.4999 | 0.7139 | 0.1223 | 0.50 | 0.7455 |
| FaceShifter/571_746.mp4 | FaceShifter | 0.4957 | 0.5110 | 0.6532 | 0.1140 | 0.50 | 0.4515 |
| FaceSwap/623_630.mp4 | FaceSwap | 0.4961 | 0.5172 | 0.6823 | 0.0889 | 0.56 | 0.7567 |
| FaceSwap/303_309.mp4 | FaceSwap | 0.4989 | 0.4840 | 0.6514 | 0.0728 | 0.38 | 0.5416 |
