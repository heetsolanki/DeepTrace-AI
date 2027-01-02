# Experiment 15: analysis

**2 January 2027.** Matched pairs gave the first large improvement on unseen generators. Experiment 15 still failed its limits, because it wrongly flags too many authentic video frames. It must not replace Experiment 9.

All 6 runs are complete and every hash matches. The pair check passed: no single image statistic separated photos from their copies by more than 0.08 from chance.

## Locked limits (15B, full-resolution crops)

| Limit | Required | Result | |
|---|---|---|---|
| Average gain on SD1.5 and SDXL over Experiment 13 | At least +0.10, interval above zero | +0.238 (+0.218 to +0.259) | Pass |
| Each generator beats its control and best statistic | Both | 0.926 and 0.923 | Pass |
| Specificity on authentic video frames | At least 85% | 67.8% | **Fail** |
| Drop after JPEG quality 75 | No more than 0.10 | 0.027 | Pass |

## ROC-AUC on the new images

| Source | To beat | Experiment 13 | 15A, whole image | 15B, crops |
|---|---:|---:|---:|---:|
| SD1.5 | 0.602 | 0.636 | 0.676 | **0.926** |
| SDXL | 0.733 | 0.736 | 0.879 | **0.923** |
| StyleGAN | 0.627 | 0.405 | 0.334 | 0.211 |

15B trained on no image from any generator. It saw only real photos and their autoencoder copies.

**Shrinking images was part of the problem.** On SD1.5, 15A and 15B differ by 0.25, and only the input differs. The application shrinks every image to 224 pixels, so it discards this detail too.

**The dataset cue is much weaker.** For SD1.5 against Wiki photos, which share a packager, 15B scores 0.88. Against FFHQ it scores 0.98, where Experiment 13 was below chance on hidden SD1.5.

## At a working threshold

Thresholds allow about 5% false positives on validation photos.

| | Experiment 13 | 15B |
|---|---:|---:|
| SD1.5 images caught | 18% | 40% |
| SDXL images caught | 22% | 73% |
| Real FFHQ and Wiki photos kept | 95% | 96% |
| Authentic video frames kept | Not measured on this set | 68% |

A high ROC-AUC does not mean most fakes are caught. At this threshold, 15B still misses 6 in 10 SD1.5 images.

## Three remaining problems

This section is exploratory.

1. **Compressed real images look fake.** Authentic video frames score about the same as SD1.5 fakes (median 0.7 against 1.0), and the model barely separates them (ROC-AUC 0.57). Video compression smooths fine detail, and so does the autoencoder. The model seems to rely partly on that smoothing. Real photos that are heavily processed or recompressed may be flagged too.
2. **Resizing hides SD1.5.** When images are shrunk by half, SD1.5 falls from 0.926 to 0.487, which is guessing. SDXL holds at 0.916. Images shared online are often resized.
3. **StyleGAN is missed completely,** as expected. It has no such decoder. At 0.211, its images look *more* real to the model than real photos do.

## Recommended next step

**First, test current AI tools.** The modern image diagnostic has not been run, because `data/modern_diagnostic/` does not exist yet. It decides what to build next:

| Result on Gemini, ChatGPT and FLUX | Next experiment |
|---|---|
| 15B catches clearly more than Experiment 9 | Experiment 16, below |
| 15B also misses them | Experiment 16, then add autoencoders from newer model families |

**Experiment 16 (proposed): the same pairs, processed together.** After copying, both images in a pair get the same random shrinking, blur and strong compression. A smooth or resized image is then equally likely to be real or fake, so the model must find something else. This targets problems 1 and 2 with one change and needs no download. The authentic video frames must stay out of training, so that they remain a fair check.

The version 2 images have now been used, so a fresh evaluation list is needed. Unused SDXL images remain only in the Kaggle set.

## For the project report

- Experiments 13 and 14: adding capacity did not help, because the data rewarded the wrong cue.
- Experiment 15: changing the data raised ROC-AUC on two unseen sources from about 0.69 to 0.92, with the same network.
- The limit on authentic video frames, set in advance, caught a weakness that the headline score hides.

Scores: `results/exp15/summary.json` and `scores.csv`.
