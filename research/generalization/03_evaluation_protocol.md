# Leave-one-generator-out evaluation protocol, v1

**Question:** can the detector recognise images from a generator it has never seen?

Each fold hides one generator from training and from checkpoint selection, then measures the detector on it. Settings are in `configs/logo_protocol_v1.json`.

## Folds

| Fold | Hidden generator | Generators used for training |
|---|---|---|
| A | StyleGAN | SD1.5, SD2.1, SDXL |
| B | SD1.5 | StyleGAN, SD2.1, SDXL |
| C | SD2.1 | StyleGAN, SD1.5, SDXL |
| D | SDXL | StyleGAN, SD1.5, SD2.1 |

Every model starts from ImageNet weights. Experiment 9 and its relatives cannot be used as a starting point, because they have already seen all four generators.

## Frozen data

`manifests/logo_manifest_v1.csv` lists 11,600 images with hashes.

| Source | Train | Validation | Evaluation | Diagnostic |
|---|---:|---:|---:|---:|
| StyleGAN, SD1.5, SD2.1, SDXL (each) | 1,100 | 100 | 300 | |
| FFHQ, Wiki (each) | 1,650 | 150 | 600 | |
| Kaggle SD1.5, Kaggle SDXL (each) | | | | 300 |
| FaceForensics++ authentic frames | | | | 200 |

- **Training per fold:** 3,300 fakes from three generators and the same 3,300 real images.
- **Validation per fold:** 300 fakes from the three known generators and 300 real images. The hidden generator never appears.
- **Evaluation:** the same 2,400 images in every fold. Each generator is therefore measured once as hidden and three times as known, on identical images.

## Two views of each image

| View | Processing | Use |
|---|---|---|
| Raw | Current production preprocessing | Shows how the model behaves on unprocessed files |
| Equalised (primary) | Centre square, 224 pixels, JPEG quality 90 for every image | Training, selection and the main result; removes size, shape and file-format cues |

A stricter third view shrinks images to 160 pixels before the same steps. It is reported as a robustness check.

## Metrics

**Primary:** ROC-AUC on the hidden generator, against all 1,200 real evaluation images, in the equalised view. Average it over the four folds, then over three seeds.

**Secondary, reported for every fold and seed:**

- Hidden-generator recall and real-photo specificity, at a threshold set for 5% false positives on validation data
- Accuracy, balanced accuracy, precision, recall, F1-score, PR-AUC and the confusion matrix
- Known-generator ROC-AUC, and the gap between known and hidden
- Calibration error and Brier score
- Results by source, and in the raw and strict views

**Diagnostic:**

- **Same generator, new source:** Kaggle SD1.5 and SDXL images, scored by folds that trained on the other source of that generator. This separates "new generator" from "new dataset".
- **New real source:** specificity on the 200 FaceForensics++ authentic frames.

PR-AUC and precision depend on the mix of real and fake images, so compare them only within the same evaluation set.

## Uncertainty

- Compare experiments on the same images. Resample images within each source 10,000 times, keep each Wiki person and their SD1.5 counterpart together, and resample seeds.
- Expected standard error is about 0.016 per generator at an AUC of 0.80, and about 0.008 for the four-fold average. These estimates cover image sampling only.
- **The interval applies to these four generators.** Four is too few to support a statistical claim about all future generators. Always show the four results separately.

## Leakage checks

`tools/verify_manifests.py` ran all ten checks and passed them:

- Manifest and opened-list hashes match, and all 11,600 image files are unchanged
- No image repeats by path or content
- No image matches any of the 25,304 previously opened test images
- No near-duplicates: the closest pair differs by 6 of 64 hash bits, and 5 or fewer counts as a duplicate
- Each Wiki person and their SD1.5 counterpart stay in one partition
- Counts and class labels are correct

The training script must repeat these checks, and must also confirm that no hidden-generator image reaches training, validation, threshold setting or calibration.

Two exclusions apply. Images that look monochrome were removed; they occurred in Wiki, SD1.5, SD2.1 and Kaggle SDXL. Wiki photos under 224 pixels on the short side were removed too. Results therefore do not cover black-and-white photos.

## Shortcut checks

Results are in `results/shortcut_diagnostics_v1.json`. No model was trained for them.

**File header alone.** A lookup of format, size and JPEG table gets 100% on every known source except StyleGAN, where it gets 0%. For hidden generators it gets 0%. A detector relying on these cues would look excellent on known sources and fail on new ones.

**Single image statistics.** The table shows the strongest one after equalisation. An AUC of 0.50 means no cue.

| Hidden generator | Strongest single statistic | AUC to beat |
|---|---|---:|
| StyleGAN | Less fine detail | 0.63 |
| SD1.5 | Higher contrast | 0.61 |
| SD2.1 | Smaller JPEG file (smoother image) | 0.89 |
| SDXL | Smaller JPEG file (smoother image) | 0.74 |

Equalising removes size and shape cues completely, but not smoothness. Smoothness may be a true trace of generation, or an effect of plain backgrounds and retouching. A fold counts as evidence of learned detection only if the model beats the value in this table.

**Required after training:** repeat the shape, crop, greyscale and compression tests from the 31 December audit. A gain that appears only in the raw view counts as shortcut learning.

## Rules

1. The hidden generator is never used for epoch choice, thresholds, calibration or early stopping.
2. All folds and seeds are reported, including failures. No run is dropped or repeated because of its score.
3. Images opened as test data stay closed. The 25,304 paths are in `manifests/opened_test_images_v1.csv`.
4. The evaluation images become development data once Experiments 13 and 14 are scored. Only the sealed cohort can support a final claim.
5. **Do not compare Experiment 9 on these images.** It trained on or was selected with many of them, including all 300 SDXL evaluation images. Compare it on the sealed cohort.
6. A change to this protocol needs a new version number and a written reason before results are seen.
