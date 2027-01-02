# Experiments 13 and 14: analysis

**1 January 2027.** Experiment 14 failed. Training the whole network did not improve detection of unseen generators. Neither model detects them reliably, and the training data is the likely cause.

All 24 runs are complete. Every checkpoint and score file matches its recorded hash.

## Locked comparison

| Limit | Required | Result | |
|---|---|---|---|
| Gain in average hidden-generator ROC-AUC | At least +0.05, interval above zero | -0.009 (-0.024 to +0.004) | Fail |
| Largest fall on one hidden generator | No more than 0.03 | 0.057 (StyleGAN) | Fail |
| Change on known generators | No more than -0.02 | +0.018 | Pass |
| Gain in the strict view | Above zero | -0.022 | Fail |
| Specificity on authentic video frames | Fall of no more than 3 points | Fell 8.1 points | Fail |

## Results by hidden generator

ROC-AUC in the equalised view, averaged over three seeds. 0.50 is guessing. "To beat" is the best single image statistic from Step 0.

| Hidden generator | To beat | Experiment 13 | Experiment 14 | Recall, 13 | Recall, 14 |
|---|---:|---:|---:|---:|---:|
| StyleGAN | 0.632 | 0.352 | 0.295 | 0.8% | 0.7% |
| SD1.5 | 0.614 | 0.603 | 0.596 | 15.2% | 10.4% |
| SD2.1 | 0.892 | 0.984 | 0.991 | 91.9% | 95.7% |
| SDXL | 0.740 | 0.723 | 0.742 | 21.6% | 22.7% |
| **Average** | | **0.666** | **0.656** | | |
| Known generators | | 0.974 | 0.992 | | |

Recall uses a threshold set for 5% false positives on validation photos. Seeds agree closely, so these are stable results and not bad luck.

Only SD2.1 clearly beats its simple statistic. Without it, the average is 0.559 for Experiment 13 and 0.544 for Experiment 14, which is close to guessing.

## Why: the dataset matters more than the generator

This section is exploratory. It was done after seeing the results.

**The same unseen generator gives opposite results from different datasets.** In each row, the model had never seen any image from that generator.

| Unseen generator | Dataset | Experiment 13 | Experiment 14 |
|---|---|---:|---:|
| SD1.5 | DeepFakeFace | 0.603 | 0.596 |
| SD1.5 | Kaggle | 0.984 | 0.993 |
| SDXL | 8clabs | 0.723 | 0.742 |
| SDXL | Kaggle | 0.985 | 0.981 |

If the models had learned what SD1.5 or SDXL leaves behind, both datasets would score alike.

**The Kaggle images are simply easy.** Every fold detects them at 0.97 or above, including the fold that trained on no Kaggle images. They are smoother than the photos, and their author retouched many of them. The 0.98 on hidden SD2.1, which comes only from Kaggle, is therefore not evidence of generalisation.

**The hidden fakes that fail look like the real photos.** StyleGAN was built to imitate FFHQ, and both come from the same packager at the same size. With StyleGAN hidden, Experiment 13 rated its images as slightly *more* real than FFHQ photos (median score -15.9 against -14.1; lower means more real). Hidden SD1.5 cannot be told from FFHQ either (0.412), though it can partly be told from Wiki (0.794).

**The most likely reading:** the models learned what each dataset looks like, and treat anything resembling FFHQ or Wiki as real. Extra capacity let Experiment 14 learn that more thoroughly. It improved on known sources, got worse on StyleGAN and raised more false alarms on authentic video frames.

This is a well-supported explanation, not a proof. Proof needs training data in which real and fake images come from the same source. That is the next experiment.

## What this means

- **Keep Experiment 9 in production.** Nothing here replaces it.
- **Experiment 9 probably has the same weakness.** It trained on the same sources. It was not tested here, because it has already seen these images.
- **Do not claim that the application detects unseen AI generators.** State that it covers known sources and is unreliable on others.
- **Larger architectures should wait.** More capacity made the problem slightly worse.
- **The StyleGAN and DeepFakeFace folds are now the most useful tests.** Kaggle-based results should not count as evidence of generalisation.

## Recommended next step

Change the data. Two approaches have published support.

**Experiment 15 (recommended): matched pairs.** Take the real training photos and pass each one through the autoencoder of a Stable Diffusion model. The copy has the same person, framing and background, but carries the decoder's traces. Real and fake then differ only in those traces, so the dataset cannot give the label away. This follows [Rajan et al., ICLR 2025](https://arxiv.org/abs/2410.11835); [B-Free, CVPR 2025](https://arxiv.org/abs/2412.17671) uses a related method.

- **Cost:** one model download of roughly 330 MB, and creation of a few thousand images on the RTX 4060.
- **Main limitation:** it targets latent diffusion models. StyleGAN has no such decoder, so that fold may not improve.
- **Side effect:** a Stable Diffusion autoencoder is related to the SD1.5 and SD2.1 generators, so those folds would no longer count as fully unseen. The protocol needs a version 2 before training.

**Experiment 16 (next): frozen CLIP features.** Keep a large pretrained model fixed and train only a linear classifier on top. [Ojha et al., CVPR 2023](https://arxiv.org/abs/2302.10174) report better transfer to unseen generators. It would make inference heavier and is a bigger change to the application.

The earlier plan for Experiment 15, random compression and resizing alone, is not recommended. The strict view already removes much fine detail, and hidden StyleGAN still scored below 0.50 in it.

**Also needed:** start collecting the sealed 400-image cohort. It remains the only fair way to compare Experiment 9 with a new model.

## For the project report

This is a valid result. The hypothesis was stated in advance, tested with 24 controlled runs and rejected. The work shows why 97% to 99% on known sources can hide near-chance performance on new ones.

Scores and breakdowns: `results/comparison_13_14.json` (locked) and `results/analysis_13_14.json` (exploratory, from `tools/analyse_13_14.py`).
