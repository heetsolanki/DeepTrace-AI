# Evaluation protocol, version 2

**Status: approved on 2 January 2027.** The images are listed in `manifests/eval_manifest_v2.csv`. Version 1 stays valid for Experiments 13 and 14.

## Why a new version

- Experiment 15 trains on real photos and altered copies of them. It uses no generator dataset, so the four folds are not needed. One model can be tested on every generator.
- The version 1 evaluation images have been seen in Experiments 13 and 14. New images are needed.
- Kaggle images turned out to be easy for every model, so they can no longer support a claim.

## New evaluation images

None of these images has been scored before, by any model in this project.

| Source | Images | Where they come from |
|---|---:|---|
| FFHQ (real) | 600 | 9,250 unused validation photos |
| Wiki (real) | 600 | 25,119 people never used in any run |
| SD1.5, DeepFakeFace | 1,100 | Unused people, different from the 600 above |
| StyleGAN | 1,100 | Unused validation images |
| SDXL, 8clabs | 1,100 | Version 1 training images |

The SDXL images trained some of the Experiment 13 and 14 models, but not the fold that hid SDXL. Only that fold is used as the control. The same duplicate, size and monochrome checks apply as in version 1.

## How unseen each source is

| Source | Status for Experiment 15 |
|---|---|
| SD1.5 | **Related.** Its decoder is close to the one used to make the training copies |
| SDXL | **Partly related.** Similar design, separately trained decoder |
| StyleGAN | **Unrelated.** It has no such decoder |
| Gemini, ChatGPT, FLUX | **Unrelated or unknown** |

A good SD1.5 result alone must not be called "detects unseen generators".

## Main measure

Average ROC-AUC on SD1.5 (DeepFakeFace) and SDXL (8clabs), against the 1,200 new real photos, averaged over three seeds.

**Control:** the Experiment 13 models that hid the same generator, scored on the same new images.

## Also reported

- StyleGAN ROC-AUC, which is expected to stay low
- Specificity on the 200 FaceForensics++ authentic frames
- All version 1 metrics, for each source and each real-photo source
- Scores after JPEG compression at quality 75 and after shrinking by half
- Kaggle images, labelled "easy source, not evidence"

## New: modern image diagnostic

This set tests the problem seen in the application, where images from current AI tools are called real.

- 60 AI images: 20 each from Gemini, ChatGPT and FLUX
- 60 original photos from your own phone or camera, with similar subjects
- Each AI image keeps its original download, tool name, version and date

It is **development data**. It may guide later experiments, so it must share no image, prompt or photo with the sealed 400. With 20 images per tool, it can show a clear failure but not a precise rate.

**A new model cannot enter the application unless it also improves on this set**, whatever it scores elsewhere. The sealed comparison with Experiment 9 is still required after that.

## Rules carried over

Thresholds and epoch choice use validation images only. All seeds are reported. Opened test data stays closed. Limits are fixed before training.
